import Accelerate
import AudioToolbox
import AVFoundation
import Foundation
import Observation
import os.lock

// MARK: - Helpers & DSP Constants

private let djSectionColors: [String: String] = [
    "intro": "#38bdf8",
    "verse": "#818cf8",
    "buildup": "#fbbf24",
    "drop": "#fb7185",
    "breakdown": "#a78bfa",
    "outro": "#34d399",
    "highlight": "#22d3ee",
    "loop": "#06b6d4",
]

private let djHotCuePalette: [String] = [
    "#fb7185", "#22d3ee", "#fbbf24", "#34d399",
    "#a78bfa", "#38bdf8", "#f97316", "#818cf8",
]

private func djEqToDb(_ val: Double, killed: Bool) -> Float {
    if killed { return -42 }
    if val >= 0 { return Float(val * 6.0) }
    return Float(-28.0 * pow(abs(val), 1.35))
}

private enum DJConsoleEngineError: Error {
    case emptyAudioFile
    case converterCreationFailed
    case bufferAllocationFailed
}

// MARK: - Decoded Audio Storage

/// Buffer PCM estéreo Float32 decodificado e retido de forma segura para acesso lock-free na thread de áudio.
private final class DecodedDeckAudio: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
    let left: UnsafePointer<Float>
    let right: UnsafePointer<Float>
    let frameCount: Int
    let sampleRate: Double

    var duration: Double {
        Double(frameCount) / max(1.0, sampleRate)
    }

    init?(buffer: AVAudioPCMBuffer) {
        guard let channelData = buffer.floatChannelData else { return nil }
        let count = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard count > 0, channels >= 1 else { return nil }
        self.buffer = buffer
        self.left = UnsafePointer(channelData[0])
        self.right = UnsafePointer(channels > 1 ? channelData[1] : channelData[0])
        self.frameCount = count
        self.sampleRate = buffer.format.sampleRate > 0 ? buffer.format.sampleRate : 44100
    }
}

private enum RenderTrickMode: Int {
    case none = 0
    case backspin = 1
    case brake = 2
}

private struct DeckRenderState {
    var leftPtr: UnsafePointer<Float>?
    var rightPtr: UnsafePointer<Float>?
    var frameCount: Int = 0
    var audioSampleRate: Double = 44100
    var outputSampleRate: Double = 44100

    var playing: Bool = false
    var playhead: Double = 0
    var playbackRate: Double = 1.0

    var loopEnabled: Bool = false
    var loopStartFrame: Double = 0
    var loopEndFrame: Double = 0

    var trickMode: RenderTrickMode = .none
    var trickElapsedSamples: Int = 0
    var trickDurationSamples: Int = 1
    var trickStartRate: Double = 1.0

    var commandGeneration: UInt64 = 0
    var renderTickCount: UInt64 = 0
    var reachedEndFlag: Bool = false
    var trickFinishedFlag: Bool = false
}

/// Núcleo de renderização em tempo real por deck para AVAudioSourceNode.
/// Usa `os_unfair_lock` exclusivamente em torno de cópias POD curtas (nanossegundos),
/// sem alocações nem Obj-C/ARC na thread de renderização do CoreAudio.
private final class DeckRenderCore: @unchecked Sendable {
    private let lockPtr: UnsafeMutablePointer<os_unfair_lock_s>
    private var state: DeckRenderState

    init(outputSampleRate: Double) {
        self.lockPtr = UnsafeMutablePointer<os_unfair_lock_s>.allocate(capacity: 1)
        self.lockPtr.initialize(to: os_unfair_lock_s())
        var initial = DeckRenderState()
        initial.outputSampleRate = outputSampleRate
        self.state = initial
    }

    deinit {
        lockPtr.deinitialize(count: 1)
        lockPtr.deallocate()
    }

    func setAudio(_ audio: DecodedDeckAudio?, playheadSec: Double) {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        state.leftPtr = audio?.left
        state.rightPtr = audio?.right
        state.frameCount = audio?.frameCount ?? 0
        state.audioSampleRate = audio?.sampleRate ?? 44100
        state.playing = false
        state.trickMode = .none
        state.loopEnabled = false
        state.reachedEndFlag = false
        state.trickFinishedFlag = false
        let frame = max(0, min(Double(max(0, state.frameCount - 1)), playheadSec * state.audioSampleRate))
        state.playhead = frame
        os_unfair_lock_unlock(lockPtr)
    }

    func startPlayback(atSec sec: Double, rate: Double, loop: DeckLoopState?) {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        let maxFrame = Double(max(0, state.frameCount - 1))
        state.playhead = max(0, min(maxFrame, sec * state.audioSampleRate))
        state.playbackRate = rate
        state.trickMode = .none
        state.reachedEndFlag = false
        state.trickFinishedFlag = false
        if let loop {
            state.loopEnabled = true
            state.loopStartFrame = max(0, min(maxFrame, loop.startSec * state.audioSampleRate))
            state.loopEndFrame = max(state.loopStartFrame + 1, min(Double(state.frameCount), loop.endSec * state.audioSampleRate))
        } else {
            state.loopEnabled = false
        }
        state.playing = state.frameCount > 0 && state.leftPtr != nil
        os_unfair_lock_unlock(lockPtr)
    }

    func pause() {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        state.playing = false
        state.trickMode = .none
        state.reachedEndFlag = false
        state.trickFinishedFlag = false
        os_unfair_lock_unlock(lockPtr)
    }

    func seek(toSec sec: Double, loop: DeckLoopState?) {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        let maxFrame = Double(max(0, state.frameCount - 1))
        state.playhead = max(0, min(maxFrame, sec * state.audioSampleRate))
        state.reachedEndFlag = false
        if let loop {
            state.loopEnabled = true
            state.loopStartFrame = max(0, min(maxFrame, loop.startSec * state.audioSampleRate))
            state.loopEndFrame = max(state.loopStartFrame + 1, min(Double(state.frameCount), loop.endSec * state.audioSampleRate))
        } else {
            state.loopEnabled = false
        }
        os_unfair_lock_unlock(lockPtr)
    }

    func updateLoop(_ loop: DeckLoopState?, jumpToStartIfOutside: Bool) {
        os_unfair_lock_lock(lockPtr)
        if let loop {
            let maxFrame = Double(max(0, state.frameCount - 1))
            let lStart = max(0, min(maxFrame, loop.startSec * state.audioSampleRate))
            let lEnd = max(lStart + 1, min(Double(state.frameCount), loop.endSec * state.audioSampleRate))
            state.loopEnabled = true
            state.loopStartFrame = lStart
            state.loopEndFrame = lEnd
            if jumpToStartIfOutside, state.playhead < lStart || state.playhead >= lEnd {
                state.commandGeneration &+= 1
                state.playhead = lStart
            }
        } else {
            state.loopEnabled = false
        }
        os_unfair_lock_unlock(lockPtr)
    }

    func setPlaybackRate(_ rate: Double) {
        os_unfair_lock_lock(lockPtr)
        state.playbackRate = rate
        os_unfair_lock_unlock(lockPtr)
    }

    func triggerBackspin(fromSec sec: Double, durationSec: Double) {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        let maxFrame = Double(max(0, state.frameCount - 1))
        state.playhead = max(0, min(maxFrame, sec * state.audioSampleRate))
        state.loopEnabled = false
        state.trickMode = .backspin
        state.trickElapsedSamples = 0
        state.trickDurationSamples = max(1, Int(durationSec * state.outputSampleRate))
        state.trickStartRate = 0.85
        state.reachedEndFlag = false
        state.trickFinishedFlag = false
        state.playing = state.frameCount > 0 && state.leftPtr != nil
        os_unfair_lock_unlock(lockPtr)
    }

    func triggerBrake(fromSec sec: Double, startRate: Double, durationSec: Double) {
        os_unfair_lock_lock(lockPtr)
        state.commandGeneration &+= 1
        let maxFrame = Double(max(0, state.frameCount - 1))
        state.playhead = max(0, min(maxFrame, sec * state.audioSampleRate))
        state.loopEnabled = false
        state.trickMode = .brake
        state.trickElapsedSamples = 0
        state.trickDurationSamples = max(1, Int(durationSec * state.outputSampleRate))
        state.trickStartRate = max(0.25, startRate)
        state.reachedEndFlag = false
        state.trickFinishedFlag = false
        state.playing = state.frameCount > 0 && state.leftPtr != nil
        os_unfair_lock_unlock(lockPtr)
    }

    struct StatusSnapshot {
        let positionSec: Double
        let playing: Bool
        let renderTickCount: UInt64
        let reachedEnd: Bool
        let trickFinished: Bool
    }

    func snapshotStatus(consumeFlags: Bool = false) -> StatusSnapshot {
        os_unfair_lock_lock(lockPtr)
        let sr = max(1.0, state.audioSampleRate)
        let pos = max(0.0, state.playhead / sr)
        let snap = StatusSnapshot(
            positionSec: pos,
            playing: state.playing,
            renderTickCount: state.renderTickCount,
            reachedEnd: state.reachedEndFlag,
            trickFinished: state.trickFinishedFlag
        )
        if consumeFlags {
            state.reachedEndFlag = false
            state.trickFinishedFlag = false
        }
        os_unfair_lock_unlock(lockPtr)
        return snap
    }

    /// Função de renderização chamada diretamente na thread real-time do CoreAudio.
    func render(
        frameCount: Int,
        leftOut: UnsafeMutablePointer<Float>,
        rightOut: UnsafeMutablePointer<Float>?
    ) -> Bool {
        os_unfair_lock_lock(lockPtr)
        let st = state
        os_unfair_lock_unlock(lockPtr)

        guard st.playing,
              let leftSrc = st.leftPtr,
              let rightSrc = st.rightPtr,
              st.frameCount > 0 else {
            memset(leftOut, 0, frameCount * MemoryLayout<Float>.size)
            if let rightOut {
                memset(rightOut, 0, frameCount * MemoryLayout<Float>.size)
            }
            os_unfair_lock_lock(lockPtr)
            state.renderTickCount &+= 1
            os_unfair_lock_unlock(lockPtr)
            return true
        }

        let startGen = st.commandGeneration
        let totalFrames = st.frameCount
        let maxIdx = totalFrames - 1
        let srRatio = st.audioSampleRate / max(1.0, st.outputSampleRate)

        var pos = st.playhead
        var isPlaying = st.playing
        var trickElapsed = st.trickElapsedSamples
        var reachedEnd = false
        var trickFinished = false

        switch st.trickMode {
        case .none:
            let step = st.playbackRate * srRatio
            let loopOn = st.loopEnabled && (st.loopEndFrame > st.loopStartFrame + 1.0)
            let loopStart = st.loopStartFrame
            let loopEnd = st.loopEndFrame
            let loopSpan = max(1.0, loopEnd - loopStart)

            for i in 0..<frameCount {
                if loopOn {
                    if pos >= loopEnd {
                        pos = loopStart + (pos - loopStart).truncatingRemainder(dividingBy: loopSpan)
                    } else if pos < 0 {
                        pos = loopStart
                    }
                } else if pos >= Double(maxIdx) {
                    isPlaying = false
                    reachedEnd = true
                    for z in i..<frameCount {
                        leftOut[z] = 0
                        rightOut?[z] = 0
                    }
                    break
                }

                let idx0 = max(0, min(maxIdx, Int(pos)))
                let idx1 = min(maxIdx, idx0 + 1)
                let frac = Float(pos - Double(idx0))

                let l0 = leftSrc[idx0]
                let l1 = leftSrc[idx1]
                let r0 = rightSrc[idx0]
                let r1 = rightSrc[idx1]

                leftOut[i] = l0 + (l1 - l0) * frac
                rightOut?[i] = r0 + (r1 - r0) * frac
                pos += step
            }

        case .backspin:
            let totalTrick = max(1, st.trickDurationSamples)
            for i in 0..<frameCount {
                if trickElapsed >= totalTrick {
                    isPlaying = false
                    trickFinished = true
                    for z in i..<frameCount {
                        leftOut[z] = 0
                        rightOut?[z] = 0
                    }
                    break
                }
                let u = Double(trickElapsed) / Double(totalTrick)
                let revRate = 0.85 * pow(4.8 / 0.85, u)
                let env: Float = u < 0.72 ? 1.0 : Float(pow(0.001, (u - 0.72) / 0.28))

                pos -= revRate * srRatio
                if pos <= 0 {
                    pos = 0
                    leftOut[i] = 0
                    rightOut?[i] = 0
                } else {
                    let idx0 = max(0, min(maxIdx, Int(pos)))
                    let idx1 = min(maxIdx, idx0 + 1)
                    let frac = Float(pos - Double(idx0))
                    let l = leftSrc[idx0] + (leftSrc[idx1] - leftSrc[idx0]) * frac
                    let r = rightSrc[idx0] + (rightSrc[idx1] - rightSrc[idx0]) * frac
                    leftOut[i] = l * env
                    rightOut?[i] = r * env
                }
                trickElapsed += 1
            }

        case .brake:
            let totalTrick = max(1, st.trickDurationSamples)
            let startRate = st.trickStartRate
            let ratioTarget = 0.015 / max(0.1, startRate)
            for i in 0..<frameCount {
                if trickElapsed >= totalTrick {
                    isPlaying = false
                    trickFinished = true
                    for z in i..<frameCount {
                        leftOut[z] = 0
                        rightOut?[z] = 0
                    }
                    break
                }
                let u = Double(trickElapsed) / Double(totalTrick)
                let brakeRate = startRate * pow(ratioTarget, u)
                let tailFade: Float = u > 0.88 ? Float(max(0.0, (1.0 - u) / 0.12)) : 1.0

                let idx0 = max(0, min(maxIdx, Int(pos)))
                let idx1 = min(maxIdx, idx0 + 1)
                let frac = Float(pos - Double(idx0))
                let l = leftSrc[idx0] + (leftSrc[idx1] - leftSrc[idx0]) * frac
                let r = rightSrc[idx0] + (rightSrc[idx1] - rightSrc[idx0]) * frac
                leftOut[i] = l * tailFade
                rightOut?[i] = r * tailFade

                pos = min(Double(maxIdx), pos + brakeRate * srRatio)
                trickElapsed += 1
            }
        }

        os_unfair_lock_lock(lockPtr)
        state.renderTickCount &+= 1
        if state.commandGeneration == startGen {
            state.playhead = pos
            state.playing = isPlaying
            state.trickElapsedSamples = trickElapsed
            if reachedEnd { state.reachedEndFlag = true }
            if trickFinished { state.trickFinishedFlag = true }
        }
        os_unfair_lock_unlock(lockPtr)
        return false
    }
}

// MARK: - Stereo VU Collector

private final class ConsoleMeterCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var vuA: (Float, Float) = (0, 0)
    private var vuB: (Float, Float) = (0, 0)
    private var vuMaster: (Float, Float) = (0, 0)
    private var lastEmit: [Int: CFAbsoluteTime] = [0: 0, 1: 0, 2: 0]
    private var lastMasterDispatch: CFAbsoluteTime = 0

    static func measureStereoRMS(buffer: AVAudioPCMBuffer) -> (Float, Float) {
        guard let data = buffer.floatChannelData else { return (0, 0) }
        let n = Int(buffer.frameLength)
        let ch = Int(buffer.format.channelCount)
        guard n > 0, ch > 0 else { return (0, 0) }
        var rmsL: Float = 0
        var rmsR: Float = 0
        vDSP_rmsqv(data[0], 1, &rmsL, vDSP_Length(n))
        vDSP_rmsqv(ch > 1 ? data[1] : data[0], 1, &rmsR, vDSP_Length(n))
        return (min(1.0, rmsL * 3.1), min(1.0, rmsR * 3.1))
    }

    func update(
        slot: Int,
        buffer: AVAudioPCMBuffer,
        onDispatch: @escaping @Sendable ((Float, Float), (Float, Float), (Float, Float)) -> Void
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        let prev = lastEmit[slot] ?? 0
        if now - prev < (1.0 / 33.0) {
            lock.unlock()
            return
        }
        lastEmit[slot] = now
        lock.unlock()

        let levels = Self.measureStereoRMS(buffer: buffer)

        lock.lock()
        switch slot {
        case 0: vuA = levels
        case 1: vuB = levels
        default: vuMaster = levels
        }
        let shouldDispatch = (now - lastMasterDispatch) >= (1.0 / 30.0)
        if shouldDispatch {
            lastMasterDispatch = now
        }
        let a = vuA
        let b = vuB
        let m = vuMaster
        lock.unlock()

        if shouldDispatch {
            onDispatch(a, b, m)
        }
    }

    func zeroDeck(_ slot: Int) {
        lock.lock()
        if slot == 0 { vuA = (0, 0) }
        if slot == 1 { vuB = (0, 0) }
        lock.unlock()
    }
}

// MARK: - Deck Channel Nodes

private final class ConsoleLoudnessThrottle: @unchecked Sendable {
    private let lock = NSLock()
    private var last: CFAbsoluteTime = 0

    func shouldEmit(minInterval: CFAbsoluteTime = 0.1) -> Bool {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        defer { lock.unlock() }
        guard now - last >= minInterval else { return false }
        last = now
        return true
    }
}

private final class ConsoleWeakBox<T: AnyObject>: @unchecked Sendable {
    weak var value: T?
    init(_ value: T) { self.value = value }
}

private final class ConsoleCleanupResources: @unchecked Sendable {
    private let lock = NSLock()
    var timer: Timer?
    var autoFadeTask: Task<Void, Never>?
    var trickTasks: [DeckId: Task<Void, Never>] = [:]
    var tapMixers: [AVAudioNode] = []
    var stopNodes: [AVAudioPlayerNode] = []

    func setTimer(_ newTimer: Timer?) {
        lock.lock()
        let old = timer
        timer = newTimer
        lock.unlock()
        old?.invalidate()
    }

    func hasTimer() -> Bool {
        lock.lock()
        let active = timer != nil
        lock.unlock()
        return active
    }

    func setAutoFadeTask(_ task: Task<Void, Never>?) {
        lock.lock()
        let old = autoFadeTask
        autoFadeTask = task
        lock.unlock()
        old?.cancel()
    }

    func setTrickTask(_ task: Task<Void, Never>?, for id: DeckId) {
        lock.lock()
        let old = trickTasks[id]
        trickTasks[id] = task
        lock.unlock()
        old?.cancel()
    }

    func registerCleanupNodes(tapMixers: [AVAudioNode], stopNodes: [AVAudioPlayerNode]) {
        lock.lock()
        self.tapMixers = tapMixers
        self.stopNodes = stopNodes
        lock.unlock()
    }

    func cleanupAll(engine: AVAudioEngine) {
        lock.lock()
        let t = timer
        timer = nil
        let af = autoFadeTask
        autoFadeTask = nil
        let tts = Array(trickTasks.values)
        trickTasks.removeAll()
        let taps = tapMixers
        let players = stopNodes
        lock.unlock()

        t?.invalidate()
        af?.cancel()
        tts.forEach { $0.cancel() }
        taps.forEach { $0.removeTap(onBus: 0) }
        players.forEach { $0.stop() }
        engine.stop()
    }
}

private struct DeckAudioGraph {
    let sourceNode: AVAudioSourceNode
    let eqNode: AVAudioUnitEQ
    let crushNode: AVAudioUnitDistortion
    let jetDelayNode: AVAudioUnitDelay
    let colorMixer: AVAudioMixerNode
    let noisePlayer: AVAudioPlayerNode
    let noiseFilter: AVAudioUnitEQ
    let noiseGainMixer: AVAudioMixerNode
    let channelFaderMixer: AVAudioMixerNode
    let xfadeMixer: AVAudioMixerNode
    let dryBusMixer: AVAudioMixerNode
    let fxSendMixer: AVAudioMixerNode
}

// MARK: - DJConsoleEngine

/// Motor de Console DJ Dual-Deck em tempo real (estilo CDJ-3000 + DJM-A9) sobre AVAudioEngine:
/// - 2 Decks independentes com buffers PCM decodificados para seek/loop/hot-cue sample-accurate,
///   Slip Roll com clock em background, Backspin reverso e Vinyl Brake.
/// - Mixer 2 canais: Crossfader (Smooth / Club / Scratch), faders, EQ Isolador 3 bandas + Kill,
///   Sound Color FX (Filter / Crush / Jet / Noise), Beat FX roteável (Echo / Reverb / Trans Gate /
///   Phaser / Flanger / Spiral), Limiter Master e Sampler DJ (Noise Riser 4b + Sub Drop 808).
@MainActor
@Observable
public final class DJConsoleEngine {
    private static let maxCachedBuffers = 12

    // MARK: Observable State

    public private(set) var state: ConsoleState
    public private(set) var vuA: (Float, Float) = (0, 0)
    public private(set) var vuB: (Float, Float) = (0, 0)
    public private(set) var vuMaster: (Float, Float) = (0, 0)
    /// Volume percebido do master (LUFS momentâneo/3 s) medido pelo Apple MusicUnderstanding.
    /// Fica `.empty` fora do macOS 27 ou sem SDK com o framework.
    public private(set) var masterLoudness: LiveLoudnessSnapshot = .empty

    /// True quando dá para medir LUFS ao vivo neste Mac (macOS 27+).
    public var supportsLoudnessMetering: Bool { LiveLoudnessMonitor.isSupported }

    public var deckA: DeckState { state.decks[.A] ?? DeckState(id: .A) }
    public var deckB: DeckState { state.decks[.B] ?? DeckState(id: .B) }

    /// Callback disparado ao iniciar reprodução em qualquer deck (ex.: para pausar o `StudioAudioEngine`).
    public var onPlaybackStarted: (() -> Void)?

    // MARK: Audio Engine & DSP Graph

    private let fileCache: AudioFileCache
    private let engine = AVAudioEngine()
    private let canonicalFormat: AVAudioFormat
    private let meterCollector = ConsoleMeterCollector()
    private let cleanupResources = ConsoleCleanupResources()
    private let loudnessMonitor = LiveLoudnessMonitor()
    private let loudnessThrottle = ConsoleLoudnessThrottle()

    private let masterDryMixer = AVAudioMixerNode()
    private let fxInputMixer = AVAudioMixerNode()
    private let fxReturnMixer = AVAudioMixerNode()
    private let samplerMixer = AVAudioMixerNode()
    private let masterSumMixer = AVAudioMixerNode()
    private let masterLimiter: AVAudioUnitEffect

    // Beat FX Units
    private let fxEchoBandpass = AVAudioUnitEQ(numberOfBands: 1)
    private let fxEchoDelay = AVAudioUnitDelay()
    private let fxEchoOut = AVAudioMixerNode()

    private let fxReverbHPF = AVAudioUnitEQ(numberOfBands: 1)
    private let fxReverb = AVAudioUnitReverb()
    private let fxReverbOut = AVAudioMixerNode()

    private let fxPhaserEQ = AVAudioUnitEQ(numberOfBands: 4)
    private let fxPhaserOut = AVAudioMixerNode()

    private let fxFlangerDelay = AVAudioUnitDelay()
    private let fxFlangerOut = AVAudioMixerNode()

    private let fxGateGain = AVAudioMixerNode()
    private let fxGateOut = AVAudioMixerNode()

    // Sampler Players
    private let samplerRiserPlayer = AVAudioPlayerNode()
    private let samplerSubPlayer = AVAudioPlayerNode()

    // Per-deck Graph & Render Cores
    private var deckGraphs: [DeckId: DeckAudioGraph] = [:]
    private var renderCores: [DeckId: DeckRenderCore] = [:]
    private var activeAudio: [DeckId: DecodedDeckAudio] = [:]
    private var retiredAudio: [DecodedDeckAudio] = []

    // LRU Decoded Buffer Cache
    private var bufferCache: [String: DecodedDeckAudio] = [:]
    private var bufferCacheOrder: [String] = []
    private var noiseBuffer: AVAudioPCMBuffer?

    // Runtime & Timers
    private var loadGeneration: [DeckId: UInt64] = [.A: 0, .B: 0]
    private var trickGeneration: [DeckId: UInt64] = [.A: 0, .B: 0]
    private var cueHoldActive: [DeckId: Bool] = [.A: false, .B: false]
    private var slipOriginSec: [DeckId: Double] = [.A: 0, .B: 0]
    private var slipStartWallTime: [DeckId: CFAbsoluteTime] = [.A: 0, .B: 0]
    private var lastRenderTicks: [DeckId: UInt64] = [.A: 0, .B: 0]
    private var wallAnchorSec: [DeckId: Double] = [.A: 0, .B: 0]
    private var wallAnchorTime: [DeckId: CFAbsoluteTime] = [.A: 0, .B: 0]

    private var noisePlayersStarted = false

    // MARK: Lifecycle

    public init(fileCache: AudioFileCache = .shared) {
        self.fileCache = fileCache
        self.state = ConsoleState()

        let hwRate = engine.outputNode.outputFormat(forBus: 0).sampleRate
        let safeRate = hwRate > 0 ? hwRate : 44100
        self.canonicalFormat = AVAudioFormat(standardFormatWithSampleRate: safeRate, channels: 2)
            ?? AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 2)!

        let limiterDesc = AudioComponentDescription(
            componentType: kAudioUnitType_Effect,
            componentSubType: kAudioUnitSubType_PeakLimiter,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
        self.masterLimiter = AVAudioUnitEffect(audioComponentDescription: limiterDesc)

        self.noiseBuffer = Self.generatePinkNoiseBuffer(format: canonicalFormat, seconds: 4.0)
        setupAudioGraph()
        syncMixerDSP()
    }

    deinit {
        loudnessMonitor.stop()
        cleanupResources.cleanupAll(engine: engine)
    }

    private func setupAudioGraph() {
        let fmt = canonicalFormat

        // Attach master & bus mixers
        engine.attach(masterDryMixer)
        engine.attach(fxInputMixer)
        engine.attach(fxReturnMixer)
        engine.attach(samplerMixer)
        engine.attach(masterSumMixer)
        engine.attach(masterLimiter)

        // Attach Beat FX units
        engine.attach(fxEchoBandpass)
        engine.attach(fxEchoDelay)
        engine.attach(fxEchoOut)
        engine.attach(fxReverbHPF)
        engine.attach(fxReverb)
        engine.attach(fxReverbOut)
        engine.attach(fxPhaserEQ)
        engine.attach(fxPhaserOut)
        engine.attach(fxFlangerDelay)
        engine.attach(fxFlangerOut)
        engine.attach(fxGateGain)
        engine.attach(fxGateOut)

        // Attach sampler players
        engine.attach(samplerRiserPlayer)
        engine.attach(samplerSubPlayer)

        // Configure Beat FX defaults
        fxEchoBandpass.bands[0].filterType = .bandPass
        fxEchoBandpass.bands[0].frequency = 1400
        fxEchoBandpass.bands[0].bandwidth = 1.2
        fxEchoBandpass.bands[0].bypass = false
        fxEchoDelay.delayTime = 0.375
        fxEchoDelay.feedback = 52
        fxEchoDelay.lowPassCutoff = 2200
        fxEchoDelay.wetDryMix = 100
        fxEchoOut.outputVolume = 0

        fxReverbHPF.bands[0].filterType = .highPass
        fxReverbHPF.bands[0].frequency = 220
        fxReverbHPF.bands[0].bypass = false
        fxReverb.loadFactoryPreset(.largeHall2)
        fxReverb.wetDryMix = 100
        fxReverbOut.outputVolume = 0

        let phaserFreqs: [Float] = [420, 920, 1650, 2600]
        for (idx, band) in fxPhaserEQ.bands.enumerated() {
            band.filterType = .bandStop
            band.frequency = phaserFreqs[idx]
            band.bandwidth = 0.75
            band.bypass = false
        }
        fxPhaserOut.outputVolume = 0

        fxFlangerDelay.delayTime = 0.003
        fxFlangerDelay.feedback = 55
        fxFlangerDelay.lowPassCutoff = 12000
        fxFlangerDelay.wetDryMix = 100
        fxFlangerOut.outputVolume = 0

        fxGateGain.outputVolume = 1.0
        fxGateOut.outputVolume = 0

        // Configure Limiter
        if let tree = masterLimiter.auAudioUnit.parameterTree {
            tree.parameter(withAddress: AUParameterAddress(kLimiterParam_AttackTime))?.value = 0.002
            tree.parameter(withAddress: AUParameterAddress(kLimiterParam_DecayTime))?.value = 0.06
            tree.parameter(withAddress: AUParameterAddress(kLimiterParam_PreGain))?.value = 0
        }

        // Connect Beat FX parallel branches from fxInputMixer -> fxReturnMixer
        engine.connect(
            fxInputMixer,
            to: [
                AVAudioConnectionPoint(node: fxEchoBandpass, bus: 0),
                AVAudioConnectionPoint(node: fxReverbHPF, bus: 0),
                AVAudioConnectionPoint(node: fxPhaserEQ, bus: 0),
                AVAudioConnectionPoint(node: fxFlangerDelay, bus: 0),
                AVAudioConnectionPoint(node: fxGateGain, bus: 0),
            ],
            fromBus: 0,
            format: fmt
        )
        engine.connect(fxEchoBandpass, to: fxEchoDelay, format: fmt)
        engine.connect(fxEchoDelay, to: fxEchoOut, format: fmt)
        engine.connect(fxEchoOut, to: fxReturnMixer, fromBus: 0, toBus: 0, format: fmt)

        engine.connect(fxReverbHPF, to: fxReverb, format: fmt)
        engine.connect(fxReverb, to: fxReverbOut, format: fmt)
        engine.connect(fxReverbOut, to: fxReturnMixer, fromBus: 0, toBus: 1, format: fmt)

        engine.connect(fxPhaserEQ, to: fxPhaserOut, format: fmt)
        engine.connect(fxPhaserOut, to: fxReturnMixer, fromBus: 0, toBus: 2, format: fmt)

        engine.connect(fxFlangerDelay, to: fxFlangerOut, format: fmt)
        engine.connect(fxFlangerOut, to: fxReturnMixer, fromBus: 0, toBus: 3, format: fmt)

        engine.connect(fxGateGain, to: fxGateOut, format: fmt)
        engine.connect(fxGateOut, to: fxReturnMixer, fromBus: 0, toBus: 4, format: fmt)

        // Connect Sampler -> samplerMixer
        engine.connect(samplerRiserPlayer, to: samplerMixer, fromBus: 0, toBus: 0, format: fmt)
        engine.connect(samplerSubPlayer, to: samplerMixer, fromBus: 0, toBus: 1, format: fmt)

        // Connect Master Sum -> Limiter -> MainMixer
        engine.connect(masterDryMixer, to: masterSumMixer, fromBus: 0, toBus: 0, format: fmt)
        engine.connect(fxReturnMixer, to: masterSumMixer, fromBus: 0, toBus: 1, format: fmt)
        engine.connect(samplerMixer, to: masterSumMixer, fromBus: 0, toBus: 2, format: fmt)
        engine.connect(masterSumMixer, to: masterLimiter, format: fmt)
        engine.connect(masterLimiter, to: engine.mainMixerNode, format: fmt)

        // Create & Connect Deck A + Deck B
        for (busIdx, id) in [(0, DeckId.A), (1, DeckId.B)] {
            let core = DeckRenderCore(outputSampleRate: fmt.sampleRate)
            renderCores[id] = core
            let graph = buildDeckGraph(id: id, core: core, busIndex: AVAudioNodeBus(busIdx), format: fmt)
            deckGraphs[id] = graph
        }

        installMeterTaps(format: fmt)
    }

    private func buildDeckGraph(
        id: DeckId,
        core: DeckRenderCore,
        busIndex: AVAudioNodeBus,
        format: AVAudioFormat
    ) -> DeckAudioGraph {
        let sourceNode = AVAudioSourceNode(format: format) { isSilence, _, frameCount, outputData -> OSStatus in
            let abl = UnsafeMutableAudioBufferListPointer(outputData)
            guard abl.count >= 1, let leftBuf = abl[0].mData?.assumingMemoryBound(to: Float.self) else {
                isSilence.pointee = true
                return noErr
            }
            let rightBuf = abl.count > 1 ? abl[1].mData?.assumingMemoryBound(to: Float.self) : nil
            let silent = core.render(frameCount: Int(frameCount), leftOut: leftBuf, rightOut: rightBuf)
            isSilence.pointee = ObjCBool(silent)
            return noErr
        }

        let eqNode = AVAudioUnitEQ(numberOfBands: 4)
        eqNode.bands[0].filterType = .lowShelf
        eqNode.bands[0].frequency = 250
        eqNode.bands[0].bypass = false
        eqNode.bands[1].filterType = .parametric
        eqNode.bands[1].frequency = 1200
        eqNode.bands[1].bandwidth = 1.56
        eqNode.bands[1].bypass = false
        eqNode.bands[2].filterType = .highShelf
        eqNode.bands[2].frequency = 3800
        eqNode.bands[2].bypass = false
        eqNode.bands[3].filterType = .resonantLowPass
        eqNode.bands[3].frequency = 18000
        eqNode.bands[3].bandwidth = 1.0
        eqNode.bands[3].bypass = true

        let crushNode = AVAudioUnitDistortion()
        crushNode.loadFactoryPreset(.multiDecimated1)
        crushNode.wetDryMix = 0
        crushNode.bypass = true

        let jetDelayNode = AVAudioUnitDelay()
        jetDelayNode.delayTime = 0.004
        jetDelayNode.feedback = 55
        jetDelayNode.lowPassCutoff = 12000
        jetDelayNode.wetDryMix = 0
        jetDelayNode.bypass = true

        let colorMixer = AVAudioMixerNode()
        let noisePlayer = AVAudioPlayerNode()
        let noiseFilter = AVAudioUnitEQ(numberOfBands: 1)
        noiseFilter.bands[0].filterType = .bandPass
        noiseFilter.bands[0].frequency = 1200
        noiseFilter.bands[0].bandwidth = 0.55
        noiseFilter.bands[0].bypass = false
        let noiseGainMixer = AVAudioMixerNode()
        noiseGainMixer.outputVolume = 0

        let channelFaderMixer = AVAudioMixerNode()
        let xfadeMixer = AVAudioMixerNode()
        let dryBusMixer = AVAudioMixerNode()
        let fxSendMixer = AVAudioMixerNode()
        fxSendMixer.outputVolume = 0

        engine.attach(sourceNode)
        engine.attach(eqNode)
        engine.attach(crushNode)
        engine.attach(jetDelayNode)
        engine.attach(colorMixer)
        engine.attach(noisePlayer)
        engine.attach(noiseFilter)
        engine.attach(noiseGainMixer)
        engine.attach(channelFaderMixer)
        engine.attach(xfadeMixer)
        engine.attach(dryBusMixer)
        engine.attach(fxSendMixer)

        engine.connect(sourceNode, to: eqNode, format: format)
        engine.connect(eqNode, to: crushNode, format: format)
        engine.connect(crushNode, to: jetDelayNode, format: format)
        engine.connect(jetDelayNode, to: colorMixer, fromBus: 0, toBus: 0, format: format)

        engine.connect(noisePlayer, to: noiseFilter, format: format)
        engine.connect(noiseFilter, to: noiseGainMixer, format: format)
        engine.connect(noiseGainMixer, to: colorMixer, fromBus: 0, toBus: 1, format: format)

        engine.connect(colorMixer, to: channelFaderMixer, format: format)
        engine.connect(channelFaderMixer, to: xfadeMixer, format: format)

        engine.connect(
            xfadeMixer,
            to: [
                AVAudioConnectionPoint(node: dryBusMixer, bus: 0),
                AVAudioConnectionPoint(node: fxSendMixer, bus: 0),
            ],
            fromBus: 0,
            format: format
        )
        engine.connect(dryBusMixer, to: masterDryMixer, fromBus: 0, toBus: busIndex, format: format)
        engine.connect(fxSendMixer, to: fxInputMixer, fromBus: 0, toBus: busIndex, format: format)

        return DeckAudioGraph(
            sourceNode: sourceNode,
            eqNode: eqNode,
            crushNode: crushNode,
            jetDelayNode: jetDelayNode,
            colorMixer: colorMixer,
            noisePlayer: noisePlayer,
            noiseFilter: noiseFilter,
            noiseGainMixer: noiseGainMixer,
            channelFaderMixer: channelFaderMixer,
            xfadeMixer: xfadeMixer,
            dryBusMixer: dryBusMixer,
            fxSendMixer: fxSendMixer
        )
    }

    private func installMeterTaps(format: AVAudioFormat) {
        let collector = meterCollector
        let weakSelf = ConsoleWeakBox(self)
        let dispatchBlock: @Sendable ((Float, Float), (Float, Float), (Float, Float)) -> Void = { a, b, m in
            Task { @MainActor in
                weakSelf.value?.applyMeterUpdate(a: a, b: b, master: m)
            }
        }

        var tapNodes: [AVAudioNode] = []
        var stopNodes: [AVAudioPlayerNode] = [samplerRiserPlayer, samplerSubPlayer]

        if let graphA = deckGraphs[.A] {
            graphA.channelFaderMixer.installTap(onBus: 0, bufferSize: 512, format: format) { buffer, _ in
                collector.update(slot: 0, buffer: buffer, onDispatch: dispatchBlock)
            }
            tapNodes.append(graphA.channelFaderMixer)
            stopNodes.append(graphA.noisePlayer)
        }
        if let graphB = deckGraphs[.B] {
            graphB.channelFaderMixer.installTap(onBus: 0, bufferSize: 512, format: format) { buffer, _ in
                collector.update(slot: 1, buffer: buffer, onDispatch: dispatchBlock)
            }
            tapNodes.append(graphB.channelFaderMixer)
            stopNodes.append(graphB.noisePlayer)
        }
        let monitor = loudnessMonitor
        masterLimiter.installTap(onBus: 0, bufferSize: 512, format: format) { buffer, _ in
            collector.update(slot: 2, buffer: buffer, onDispatch: dispatchBlock)
            // LUFS precisa de todo o áudio (sem o descarte de 33 Hz do VU); `feed` copia o buffer
            monitor.feed(buffer)
        }
        tapNodes.append(masterLimiter)

        cleanupResources.registerCleanupNodes(tapMixers: tapNodes, stopNodes: stopNodes)
    }

    private func ensureEngineStarted() {
        if !engine.isRunning {
            engine.prepare()
            try? engine.start()
        }
        startLoudnessMeteringIfNeeded()
        if engine.isRunning && !noisePlayersStarted, let nBuf = noiseBuffer {
            for id in DeckId.allCases {
                if let player = deckGraphs[id]?.noisePlayer {
                    player.scheduleBuffer(nBuf, at: nil, options: .loops)
                    player.play()
                }
            }
            noisePlayersStarted = true
        }
        startDspTickerIfNeeded()
    }

    // MARK: Track Loading & Caching

    public func loadTrack(
        _ id: DeckId,
        track: TrackSummary,
        waveform: TrackWaveformData? = nil,
        startSec: Double = 0,
        cueSec: Double? = nil
    ) async {
        loadGeneration[id, default: 0] &+= 1
        let gen = loadGeneration[id, default: 0]
        stopTrickTask(for: id)
        cueHoldActive[id] = false
        renderCores[id]?.pause()

        let resolvedCueSec = cueSec ?? startSec
        let hotCues = buildHotCues(track: track, waveform: waveform)

        patchDeck(id) { deck in
            deck.trackId = track.trackId
            deck.title = track.name
            deck.bpm = track.bpm
            deck.musicalKey = track.key
            deck.duration = track.duration
            deck.currentTime = startSec
            deck.cuePoint = resolvedCueSec
            deck.playing = false
            deck.loading = true
            deck.loop = nil
            deck.hotCues = hotCues
            deck.waveform = waveform?.waveform
            deck.beats = waveform?.beats ?? []
            deck.sections = track.sections
            deck.drop = track.drop
            deck.trickActive = nil
        }

        let encodedId = track.trackId.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? track.trackId
        let cacheKey = "/api/audio/track/\(encodedId)"
        let resolvedPath = track.path.isEmpty ? nil : track.path

        do {
            let decoded: DecodedDeckAudio
            if let cached = getCachedBuffer(forKey: cacheKey) {
                decoded = cached
            } else {
                let localURL = try await fileCache.localURL(for: cacheKey, resolvedPath: resolvedPath)
                guard loadGeneration[id] == gen else { return }
                let targetFormat = canonicalFormat
                decoded = try await Task.detached(priority: .userInitiated) {
                    try Self.decodeAudio(at: localURL, to: targetFormat)
                }.value
                storeCachedBuffer(decoded, forKey: cacheKey)
            }

            guard loadGeneration[id] == gen, state.decks[id]?.trackId == track.trackId else { return }

            if let previous = activeAudio[id] {
                retireBufferSafely(previous)
            }
            activeAudio[id] = decoded

            let clampedStart = max(0, min(decoded.duration, startSec))
            let clampedCue = max(0, min(decoded.duration, resolvedCueSec))
            renderCores[id]?.setAudio(decoded, playheadSec: clampedStart)
            wallAnchorSec[id] = clampedStart
            wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()

            patchDeck(id) { deck in
                deck.duration = decoded.duration
                deck.currentTime = clampedStart
                deck.cuePoint = clampedCue
                deck.loading = false
            }
        } catch {
            guard loadGeneration[id] == gen else { return }
            patchDeck(id) { deck in
                deck.loading = false
            }
        }
    }

    public func updateDeckWaveform(_ id: DeckId, trackId: String, waveform: TrackWaveformData) {
        guard let current = state.decks[id], current.trackId == trackId else { return }
        patchDeck(id) { deck in
            deck.waveform = waveform.waveform
            deck.beats = waveform.beats
            deck.sections = waveform.sections
            deck.drop = waveform.drop
        }
    }

    public func clearCache() {
        pauseAllDecks()
        bufferCache.removeAll()
        bufferCacheOrder.removeAll()
        for id in DeckId.allCases {
            loadGeneration[id, default: 0] &+= 1
            stopTrickTask(for: id)
            cueHoldActive[id] = false
            renderCores[id]?.setAudio(nil, playheadSec: 0)
            if let prev = activeAudio[id] {
                retireBufferSafely(prev)
                activeAudio[id] = nil
            }
            state.decks[id] = DeckState(id: id)
            meterCollector.zeroDeck(id == .A ? 0 : 1)
        }
        vuA = (0, 0)
        vuB = (0, 0)
    }

    // MARK: Transport & Playback

    public func playDeck(_ id: DeckId) {
        guard let deck = state.decks[id], activeAudio[id] != nil, !deck.loading else { return }
        onPlaybackStarted?()
        ensureEngineStarted()
        stopTrickTask(for: id)

        let startAt = (deck.duration > 0 && deck.currentTime >= deck.duration - 0.05) ? 0 : deck.currentTime
        let rate = playbackRate(for: id)
        renderCores[id]?.startPlayback(atSec: startAt, rate: rate, loop: deck.loop)
        wallAnchorSec[id] = startAt
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()

        patchDeck(id) { d in
            d.playing = true
            d.currentTime = startAt
            d.trickActive = nil
        }
        syncMixerDSP()
    }

    public func pauseDeck(_ id: DeckId) {
        let pos = getLiveDeckPosition(id)
        stopTrickTask(for: id)
        cueHoldActive[id] = false
        renderCores[id]?.pause()
        wallAnchorSec[id] = pos
        meterCollector.zeroDeck(id == .A ? 0 : 1)
        if id == .A { vuA = (0, 0) } else { vuB = (0, 0) }

        patchDeck(id) { d in
            d.playing = false
            d.currentTime = pos
            d.trickActive = nil
        }
        syncMixerDSP()
    }

    public func togglePlayDeck(_ id: DeckId) {
        if state.decks[id]?.playing == true {
            pauseDeck(id)
        } else {
            playDeck(id)
        }
    }

    public func pauseAllDecks() {
        for id in DeckId.allCases {
            if state.decks[id]?.playing == true || state.decks[id]?.trickActive != nil {
                pauseDeck(id)
            }
        }
    }

    public func pauseAll() {
        pauseAllDecks()
    }

    public func seekDeck(_ id: DeckId, to sec: Double) {
        guard let deck = state.decks[id] else { return }
        stopTrickTask(for: id)
        let maxSec = deck.duration > 0 ? deck.duration : max(0, sec)
        let clamped = max(0, min(maxSec, sec))

        let nextLoop: DeckLoopState?
        if let loop = deck.loop, (clamped < loop.startSec || clamped > loop.endSec) {
            nextLoop = nil
        } else {
            nextLoop = deck.loop
        }

        renderCores[id]?.seek(toSec: clamped, loop: nextLoop)
        wallAnchorSec[id] = clamped
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()

        patchDeck(id) { d in
            d.currentTime = clamped
            d.loop = nextLoop
            d.trickActive = nil
        }
    }

    public func getLiveDeckPosition(_ id: DeckId) -> Double {
        guard let deck = state.decks[id] else { return 0 }
        guard deck.playing, let core = renderCores[id] else {
            return deck.currentTime
        }
        let snap = core.snapshotStatus()
        if snap.renderTickCount != lastRenderTicks[id] {
            return max(0, min(deck.duration > 0 ? deck.duration : snap.positionSec, snap.positionSec))
        }
        // Fallback em modo headless (sem hardware de áudio puxando o render block)
        let elapsed = (CFAbsoluteTimeGetCurrent() - (wallAnchorTime[id] ?? CFAbsoluteTimeGetCurrent())) * playbackRate(for: id)
        var pos = (wallAnchorSec[id] ?? deck.currentTime) + elapsed
        if let loop = deck.loop {
            let span = max(0.05, loop.endSec - loop.startSec)
            if pos >= loop.startSec {
                pos = loop.startSec + (pos - loop.startSec).truncatingRemainder(dividingBy: span)
            }
        }
        return max(0, min(deck.duration > 0 ? deck.duration : pos, pos))
    }

    // MARK: CDJ CUE, Hot Cues & Beat Jump

    public func setCuePoint(_ id: DeckId, sec: Double? = nil) {
        guard let deck = state.decks[id] else { return }
        let pos = sec ?? getLiveDeckPosition(id)
        let clamped = max(0, min(deck.duration > 0 ? deck.duration : pos, pos))
        patchDeck(id) { d in
            d.cuePoint = clamped
        }
    }

    public func cuePress(_ id: DeckId) {
        guard let deck = state.decks[id], activeAudio[id] != nil else { return }
        if deck.playing {
            pauseDeck(id)
            renderCores[id]?.seek(toSec: deck.cuePoint, loop: nil)
            wallAnchorSec[id] = deck.cuePoint
            patchDeck(id) { d in
                d.currentTime = d.cuePoint
            }
            return
        }
        let pos = getLiveDeckPosition(id)
        if abs(pos - deck.cuePoint) > 0.15 {
            setCuePoint(id, sec: pos)
            return
        }
        onPlaybackStarted?()
        ensureEngineStarted()
        cueHoldActive[id] = true
        renderCores[id]?.startPlayback(atSec: deck.cuePoint, rate: playbackRate(for: id), loop: nil)
        wallAnchorSec[id] = deck.cuePoint
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()
        patchDeck(id) { d in
            d.playing = true
            d.currentTime = d.cuePoint
            d.loop = nil
        }
    }

    public func cueRelease(_ id: DeckId) {
        guard cueHoldActive[id] == true, let deck = state.decks[id] else { return }
        cueHoldActive[id] = false
        renderCores[id]?.pause()
        renderCores[id]?.seek(toSec: deck.cuePoint, loop: nil)
        wallAnchorSec[id] = deck.cuePoint
        meterCollector.zeroDeck(id == .A ? 0 : 1)
        if id == .A { vuA = (0, 0) } else { vuB = (0, 0) }
        patchDeck(id) { d in
            d.playing = false
            d.currentTime = d.cuePoint
        }
    }

    public func triggerCueDown(_ id: DeckId) { cuePress(id) }
    public func triggerCueUp(_ id: DeckId) { cueRelease(id) }

    public func jumpToHotCue(_ id: DeckId, sec: Double) {
        guard let deck = state.decks[id], activeAudio[id] != nil else { return }
        onPlaybackStarted?()
        ensureEngineStarted()
        stopTrickTask(for: id)
        cueHoldActive[id] = false

        let clamped = max(0, min(max(0, deck.duration - 0.02), sec))
        renderCores[id]?.startPlayback(atSec: clamped, rate: playbackRate(for: id), loop: nil)
        wallAnchorSec[id] = clamped
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()
        patchDeck(id) { d in
            d.playing = true
            d.currentTime = clamped
            d.loop = nil
            d.trickActive = nil
        }
    }

    public func jumpToHotCue(_ id: DeckId, index: Int) {
        guard let deck = state.decks[id] else { return }
        if let hc = deck.hotCues.first(where: { $0.index == index }) {
            jumpToHotCue(id, sec: hc.sec)
        }
    }

    public func setHotCue(_ id: DeckId, index: Int, sec: Double? = nil, label: String? = nil) {
        guard let deck = state.decks[id], (0..<8).contains(index) else { return }
        let targetSec = max(0, min(deck.duration > 0 ? deck.duration : (sec ?? 0), sec ?? getLiveDeckPosition(id)))
        let beatNum: Double
        if !deck.beats.isEmpty {
            var bestIdx = 0
            var minDist = Double.infinity
            for (idx, bSec) in deck.beats.enumerated() {
                let dist = abs(bSec - targetSec)
                if dist < minDist {
                    minDist = dist
                    bestIdx = idx
                }
            }
            beatNum = Double(bestIdx)
        } else {
            beatNum = (targetSec * max(40.0, deck.bpm) / 60.0).rounded()
        }

        let newPoint = HotCuePoint(
            index: index,
            label: label ?? "CUE \(index + 1)",
            sec: targetSec,
            beat: beatNum,
            color: djHotCuePalette[index % djHotCuePalette.count]
        )

        patchDeck(id) { d in
            d.hotCues.removeAll { $0.index == index }
            d.hotCues.append(newPoint)
            d.hotCues.sort { $0.index < $1.index }
        }
    }

    public func clearHotCue(_ id: DeckId, index: Int) {
        patchDeck(id) { d in
            d.hotCues.removeAll { $0.index == index }
        }
    }

    public func beatJump(_ id: DeckId, deltaBeats: Double) {
        guard let deck = state.decks[id] else { return }
        let pos = getLiveDeckPosition(id)
        let deltaSec = deltaBeats * (60.0 / max(40.0, deck.bpm))
        seekDeck(id, to: pos + deltaSec)
    }

    // MARK: Sample-Accurate Loops & Slip Roll

    public func setBeatLoop(_ id: DeckId, beats: Double) {
        guard let deck = state.decks[id], let audio = activeAudio[id], deck.bpm > 0 else { return }
        if let existing = deck.loop, !existing.isSlipRoll, abs(existing.beats - beats) < 0.01 {
            clearLoop(id)
            return
        }

        let pos = getLiveDeckPosition(id)
        var startSec = pos
        if !deck.beats.isEmpty {
            var best = pos
            var minDist = Double.infinity
            for bt in deck.beats {
                let dist = abs(bt - pos)
                if dist < minDist {
                    minDist = dist
                    best = bt
                }
            }
            if minDist < 0.14 {
                startSec = best
            }
        }

        let span = beats * (60.0 / deck.bpm)
        let endSec = min(audio.duration - 0.01, startSec + span)
        guard endSec - startSec >= 0.05 else { return }

        let loop = DeckLoopState(startSec: startSec, endSec: endSec, beats: beats, isSlipRoll: false)
        renderCores[id]?.updateLoop(loop, jumpToStartIfOutside: deck.playing)
        patchDeck(id) { d in
            d.loop = loop
        }
    }

    public func halveLoop(_ id: DeckId) {
        guard let deck = state.decks[id], let lp = deck.loop, lp.beats > 0.125 else { return }
        let nextBeats = lp.beats * 0.5
        let span = nextBeats * (60.0 / max(40.0, deck.bpm))
        let nextLoop = DeckLoopState(
            startSec: lp.startSec,
            endSec: lp.startSec + span,
            beats: nextBeats,
            isSlipRoll: lp.isSlipRoll
        )
        renderCores[id]?.updateLoop(nextLoop, jumpToStartIfOutside: deck.playing)
        patchDeck(id) { d in
            d.loop = nextLoop
        }
    }

    public func doubleLoop(_ id: DeckId) {
        guard let deck = state.decks[id], let lp = deck.loop, lp.beats < 32 else { return }
        let nextBeats = lp.beats * 2.0
        let span = nextBeats * (60.0 / max(40.0, deck.bpm))
        let nextLoop = DeckLoopState(
            startSec: lp.startSec,
            endSec: min(max(0.05, deck.duration - 0.01), lp.startSec + span),
            beats: nextBeats,
            isSlipRoll: lp.isSlipRoll
        )
        renderCores[id]?.updateLoop(nextLoop, jumpToStartIfOutside: false)
        patchDeck(id) { d in
            d.loop = nextLoop
        }
    }

    public func clearLoop(_ id: DeckId) {
        guard let deck = state.decks[id], deck.loop != nil else { return }
        let pos = getLiveDeckPosition(id)
        renderCores[id]?.updateLoop(nil, jumpToStartIfOutside: false)
        wallAnchorSec[id] = pos
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()
        patchDeck(id) { d in
            d.loop = nil
            d.currentTime = pos
        }
    }

    public func startSlipRoll(_ id: DeckId, beats: Double) {
        guard let deck = state.decks[id], let audio = activeAudio[id], deck.playing else { return }
        let pos = getLiveDeckPosition(id)
        slipOriginSec[id] = pos
        slipStartWallTime[id] = CFAbsoluteTimeGetCurrent()

        let span = max(0.05, beats * (60.0 / max(40.0, deck.bpm)))
        let endSec = min(audio.duration - 0.01, pos + span)
        let loop = DeckLoopState(startSec: pos, endSec: endSec, beats: beats, isSlipRoll: true)

        renderCores[id]?.updateLoop(loop, jumpToStartIfOutside: true)
        patchDeck(id) { d in
            d.loop = loop
        }
    }

    public func stopSlipRoll(_ id: DeckId) {
        guard let deck = state.decks[id], deck.loop?.isSlipRoll == true else { return }
        let elapsed = (CFAbsoluteTimeGetCurrent() - (slipStartWallTime[id] ?? CFAbsoluteTimeGetCurrent())) * playbackRate(for: id)
        let targetSec = min(max(0, deck.duration - 0.02), (slipOriginSec[id] ?? deck.currentTime) + elapsed)

        if deck.playing {
            renderCores[id]?.seek(toSec: targetSec, loop: nil)
        } else {
            renderCores[id]?.updateLoop(nil, jumpToStartIfOutside: false)
        }
        wallAnchorSec[id] = targetSec
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()
        patchDeck(id) { d in
            d.loop = nil
            d.currentTime = targetSec
        }
    }

    // MARK: Turntable Tricks (Backspin & Vinyl Brake)

    public func triggerBackspin(_ id: DeckId) {
        guard state.decks[id] != nil, activeAudio[id] != nil else { return }
        onPlaybackStarted?()
        ensureEngineStarted()
        stopTrickTask(for: id)

        let pos = getLiveDeckPosition(id)
        let dur = 0.65
        renderCores[id]?.triggerBackspin(fromSec: pos, durationSec: dur)

        trickGeneration[id, default: 0] &+= 1
        let gen = trickGeneration[id, default: 0]
        patchDeck(id) { d in
            d.playing = true
            d.trickActive = .backspin
            d.loop = nil
        }

        let startWall = CFAbsoluteTimeGetCurrent()
        let trickTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self, self.trickGeneration[id] == gen else { return }
                let elapsed = CFAbsoluteTimeGetCurrent() - startWall
                if elapsed >= dur + 0.025 {
                    break
                }
                // Sweep passa-alta durante o backspin
                let u = min(1.0, elapsed / dur)
                if let colorBand = self.deckGraphs[id]?.eqNode.bands[3] {
                    colorBand.filterType = .resonantHighPass
                    colorBand.frequency = Float(180.0 * pow(3400.0 / 180.0, u))
                    colorBand.bandwidth = 0.9
                    colorBand.bypass = false
                }
                try? await Task.sleep(for: .milliseconds(16))
            }
            guard let self, !Task.isCancelled, self.trickGeneration[id] == gen else { return }
            self.renderCores[id]?.pause()
            let endPos = max(0, pos - 1.4)
            self.renderCores[id]?.seek(toSec: endPos, loop: nil)
            self.wallAnchorSec[id] = endPos
            self.patchDeck(id) { d in
                d.playing = false
                d.trickActive = nil
                d.currentTime = endPos
            }
            self.syncMixerDSP()
        }
        cleanupResources.setTrickTask(trickTask, for: id)
    }

    public func triggerVinylBrake(_ id: DeckId) {
        guard let deck = state.decks[id], activeAudio[id] != nil else { return }
        onPlaybackStarted?()
        ensureEngineStarted()
        stopTrickTask(for: id)

        let pos = getLiveDeckPosition(id)
        let dur = 0.78
        renderCores[id]?.triggerBrake(fromSec: pos, startRate: playbackRate(for: id), durationSec: dur)

        trickGeneration[id, default: 0] &+= 1
        let gen = trickGeneration[id, default: 0]
        patchDeck(id) { d in
            d.playing = true
            d.trickActive = .brake
            d.loop = nil
        }

        let trickTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(800))
            guard let self, !Task.isCancelled, self.trickGeneration[id] == gen else { return }
            self.renderCores[id]?.pause()
            let endPos = min(deck.duration, pos + 0.35)
            self.renderCores[id]?.seek(toSec: endPos, loop: nil)
            self.wallAnchorSec[id] = endPos
            self.patchDeck(id) { d in
                d.playing = false
                d.trickActive = nil
                d.currentTime = endPos
            }
            self.syncMixerDSP()
        }
        cleanupResources.setTrickTask(trickTask, for: id)
    }

    // MARK: Sampler DJ One-Shots (Noise Riser + Sub Drop 808)

    public func triggerNoiseRiser(beats: Double = 4) {
        ensureEngineStarted()
        let bpm = referenceBpm()
        let dur = max(0.8, min(8.0, beats * (60.0 / bpm)))
        guard let buffer = Self.synthesizeNoiseRiserBuffer(format: canonicalFormat, durationSec: dur) else { return }
        samplerRiserPlayer.stop()
        samplerRiserPlayer.scheduleBuffer(buffer, at: nil, options: .interrupts)
        samplerRiserPlayer.play()
    }

    public func triggerSubDrop() {
        ensureEngineStarted()
        guard let buffer = Self.synthesizeSubDropBuffer(format: canonicalFormat, durationSec: 1.45) else { return }
        samplerSubPlayer.stop()
        samplerSubPlayer.scheduleBuffer(buffer, at: nil, options: .interrupts)
        samplerSubPlayer.play()
    }

    // MARK: Pitch, Sync & Mixer Controls

    public func setPitchPct(_ id: DeckId, pct: Double) {
        let clamped = max(-12.0, min(12.0, (pct * 10.0).rounded() / 10.0))
        let pos = getLiveDeckPosition(id)
        let rate = max(0.5, min(1.5, 1.0 + clamped / 100.0))
        renderCores[id]?.setPlaybackRate(rate)
        wallAnchorSec[id] = pos
        wallAnchorTime[id] = CFAbsoluteTimeGetCurrent()
        patchDeck(id) { d in
            d.pitchPct = clamped
            d.currentTime = pos
        }
        syncMixerDSP()
    }

    public func syncDeckToOther(_ id: DeckId) {
        guard let deck = state.decks[id] else { return }
        let targetBpm = effectiveBpm(for: id.other)
        guard deck.bpm > 0, targetBpm > 0 else { return }
        var ratio = targetBpm / deck.bpm
        if ratio > 1.45 { ratio /= 2.0 }
        if ratio < 0.68 { ratio *= 2.0 }
        let pct = (ratio - 1.0) * 100.0
        setPitchPct(id, pct: pct)
    }

    public func setMasterDeck(_ id: DeckId) {
        state.masterDeck = id
        syncMixerDSP()
    }

    public func setDeckFader(_ id: DeckId, value: Double) {
        let clamped = max(0, min(1, value))
        patchDeck(id) { d in
            d.fader = clamped
        }
        syncMixerDSP()
    }

    public func setDeckEQ(_ id: DeckId, band: EQBand, value: Double) {
        let clamped = max(-1, min(1, value))
        patchDeck(id) { d in
            switch band {
            case .low: d.eqLow = clamped
            case .mid: d.eqMid = clamped
            case .high: d.eqHigh = clamped
            }
        }
        syncMixerDSP()
    }

    public func setDeckEQ(_ id: DeckId, low: Double? = nil, mid: Double? = nil, high: Double? = nil) {
        patchDeck(id) { d in
            if let low { d.eqLow = max(-1, min(1, low)) }
            if let mid { d.eqMid = max(-1, min(1, mid)) }
            if let high { d.eqHigh = max(-1, min(1, high)) }
        }
        syncMixerDSP()
    }

    public func toggleDeckKill(_ id: DeckId, band: EQBand) {
        patchDeck(id) { d in
            switch band {
            case .low: d.killLow.toggle()
            case .mid: d.killMid.toggle()
            case .high: d.killHigh.toggle()
            }
        }
        syncMixerDSP()
    }

    public func setDeckColorKnob(_ id: DeckId, value: Double) {
        ensureEngineStarted()
        let clamped = max(-1, min(1, value))
        patchDeck(id) { d in
            d.colorKnob = clamped
        }
        syncMixerDSP()
    }

    public func setColorFxType(_ type: ColorFxType) {
        state.colorFxType = type
        syncMixerDSP()
    }

    public func setCrossfader(_ value: Double) {
        cleanupResources.setAutoFadeTask(nil)
        state.crossfader = max(-1, min(1, value))
        state.autoFading = false
        syncMixerDSP()
    }

    public func setCrossfaderCurve(_ curve: CrossfaderCurve) {
        state.crossfaderCurve = curve
        syncMixerDSP()
    }

    public func autoFadeTo(_ target: Double, durationSec: Double = 4.5) {
        cleanupResources.setAutoFadeTask(nil)
        let clampedTarget = max(-1, min(1, target))
        let startVal = state.crossfader
        let safeDuration = max(0.05, durationSec)
        let startWall = CFAbsoluteTimeGetCurrent()
        state.autoFading = true

        let task = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let u = min(1.0, (CFAbsoluteTimeGetCurrent() - startWall) / safeDuration)
                let eased = 0.5 - 0.5 * cos(Double.pi * u)
                self.state.crossfader = startVal + (clampedTarget - startVal) * eased
                self.state.autoFading = u < 1.0
                self.syncMixerDSP()
                if u >= 1.0 {
                    self.cleanupResources.setAutoFadeTask(nil)
                    break
                }
                try? await Task.sleep(for: .milliseconds(16))
            }
        }
        cleanupResources.setAutoFadeTask(task)
    }

    public func setBeatFxType(_ type: BeatFxType) {
        state.beatFxType = type
        syncMixerDSP()
    }

    public func setBeatFxTarget(_ target: BeatFxTarget) {
        state.beatFxTarget = target
        syncMixerDSP()
    }

    public func setBeatFxBeats(_ beats: Double) {
        state.beatFxBeats = max(0.0625, min(16.0, beats))
        syncMixerDSP()
    }

    public func setBeatFxDepth(_ depth: Double) {
        state.beatFxDepth = max(0, min(1, depth))
        syncMixerDSP()
    }

    public func toggleBeatFx() {
        ensureEngineStarted()
        state.beatFxOn.toggle()
        syncMixerDSP()
    }

    public func setMasterVolume(_ value: Double) {
        state.masterVolume = max(0, min(1, value))
        syncMixerDSP()
    }

    public func resetDeckEQ(_ id: DeckId) {
        patchDeck(id) { d in
            d.eqLow = 0
            d.eqMid = 0
            d.eqHigh = 0
            d.killLow = false
            d.killMid = false
            d.killHigh = false
            d.colorKnob = 0
        }
        syncMixerDSP()
    }

    // MARK: Internal DSP & Modulation

    private func effectiveBpm(for id: DeckId) -> Double {
        guard let d = state.decks[id] else { return 124 }
        return max(40.0, d.bpm * (1.0 + d.pitchPct / 100.0))
    }

    private func playbackRate(for id: DeckId) -> Double {
        guard let d = state.decks[id] else { return 1.0 }
        return max(0.5, min(1.5, 1.0 + d.pitchPct / 100.0))
    }

    private func referenceBpm() -> Double {
        let master = state.decks[state.masterDeck]
        if let master, master.trackId != nil, master.bpm > 0 {
            return effectiveBpm(for: state.masterDeck)
        }
        return effectiveBpm(for: state.masterDeck.other)
    }

    private func computeCrossfaderGains() -> (Float, Float) {
        let x = max(-1.0, min(1.0, state.crossfader))
        let t = (x + 1.0) * 0.5
        switch state.crossfaderCurve {
        case .scratch:
            let gA = t > 0.9 ? (1.0 - t) * 10.0 : 1.0
            let gB = t < 0.1 ? t * 10.0 : 1.0
            return (Float(max(0, min(1, gA))), Float(max(0, min(1, gB))))
        case .club:
            let gA = pow(cos(0.5 * Double.pi * t), 0.7)
            let gB = pow(sin(0.5 * Double.pi * t), 0.7)
            return (Float(gA), Float(gB))
        case .smooth:
            return (Float(cos(0.5 * Double.pi * t)), Float(sin(0.5 * Double.pi * t)))
        }
    }

    private func syncMixerDSP() {
        let (xfA, xfB) = computeCrossfaderGains()
        let cfx = state.colorFxType
        let fxType = state.beatFxType
        let fxOn = state.beatFxOn
        let depth = state.beatFxDepth

        for id in DeckId.allCases {
            guard let d = state.decks[id], let g = deckGraphs[id] else { continue }

            g.eqNode.bands[0].gain = djEqToDb(d.eqLow, killed: d.killLow)
            g.eqNode.bands[1].gain = djEqToDb(d.eqMid, killed: d.killMid)
            g.eqNode.bands[2].gain = djEqToDb(d.eqHigh, killed: d.killHigh)
            g.channelFaderMixer.outputVolume = Float(d.fader)
            g.xfadeMixer.outputVolume = id == .A ? xfA : xfB

            let k = d.colorKnob
            let absK = abs(k)
            let active = absK >= 0.035

            // Color Filter (pula se backspin estiver controlando a banda 3)
            if d.trickActive != .backspin {
                let colorBand = g.eqNode.bands[3]
                if cfx == .filter && active {
                    let amt = (absK - 0.035) / 0.965
                    if k < 0 {
                        colorBand.filterType = .resonantLowPass
                        colorBand.frequency = Float(18000.0 * pow(130.0 / 18000.0, amt))
                    } else {
                        colorBand.filterType = .resonantHighPass
                        colorBand.frequency = Float(34.0 * pow(6400.0 / 34.0, amt))
                    }
                    colorBand.bandwidth = Float(max(0.25, 1.1 - amt * 0.75))
                    colorBand.bypass = false
                } else {
                    colorBand.bypass = true
                }
            }

            // Crush (Decimator / Bitcrush)
            if cfx == .crush && active {
                let amt = (absK - 0.035) / 0.965
                g.crushNode.bypass = false
                g.crushNode.preGain = Float(-6.0 + amt * 10.0)
                g.crushNode.wetDryMix = Float(amt * 90.0)
            } else {
                g.crushNode.wetDryMix = 0
                g.crushNode.bypass = true
            }

            // Jet (Comb / Flanger sweep)
            if cfx == .jet && active {
                let amt = (absK - 0.035) / 0.965
                g.jetDelayNode.bypass = false
                g.jetDelayNode.feedback = Float(45.0 + amt * 30.0)
                g.jetDelayNode.wetDryMix = Float(amt * 75.0)
            } else {
                g.jetDelayNode.wetDryMix = 0
                g.jetDelayNode.bypass = true
            }

            // Noise Color FX
            if cfx == .noise && active {
                let amt = (absK - 0.035) / 0.965
                let hz = k > 0 ? 400.0 * pow(7500.0 / 400.0, amt) : 2200.0 * pow(180.0 / 2200.0, amt)
                g.noiseFilter.bands[0].frequency = Float(hz)
                g.noiseGainMixer.outputVolume = Float(amt * 0.28)
            } else {
                g.noiseGainMixer.outputVolume = 0
            }

            // Beat FX Send + Trans Gate Dry Ducking
            let isTarget = state.beatFxTarget == .MASTER || (state.beatFxTarget.rawValue == id.rawValue)
            g.fxSendMixer.outputVolume = (fxOn && isTarget) ? 1.0 : 0.0
            let isGateInsert = fxOn && isTarget && fxType == .trans_gate
            g.dryBusMixer.outputVolume = isGateInsert ? Float(max(0.05, 1.0 - depth)) : 1.0
        }

        // Master & Beat FX Branches
        masterSumMixer.outputVolume = Float(state.masterVolume)

        let bpm = referenceBpm()
        let beatSec = 60.0 / bpm
        let delayTime = max(0.04, min(2.0, state.beatFxBeats * beatSec))

        let isEchoOrSpiral = fxType == .echo || fxType == .spiral
        let isSpiral = fxType == .spiral
        fxEchoDelay.delayTime = delayTime
        fxEchoDelay.feedback = Float(isSpiral ? min(84.0, 45.0 + depth * 38.0) : min(76.0, 30.0 + depth * 45.0))
        fxEchoDelay.lowPassCutoff = isSpiral ? 3800 : 2200
        fxEchoBandpass.bands[0].frequency = isSpiral ? 2400 : 1400
        fxEchoBandpass.bands[0].bandwidth = isSpiral ? 0.65 : 1.3
        fxEchoOut.outputVolume = (fxOn && isEchoOrSpiral) ? Float(depth * 0.95) : 0

        fxReverbOut.outputVolume = (fxOn && fxType == .reverb) ? Float(depth * 0.95) : 0
        fxPhaserOut.outputVolume = (fxOn && fxType == .phaser) ? Float(depth * 0.9) : 0
        fxFlangerOut.outputVolume = (fxOn && fxType == .flanger) ? Float(depth * 0.85) : 0
        fxGateOut.outputVolume = (fxOn && fxType == .trans_gate) ? Float(depth) : 0
    }

    private func startDspTickerIfNeeded() {
        guard !cleanupResources.hasTimer() else { return }
        let weakSelf = ConsoleWeakBox(self)
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { _ in
            Task { @MainActor in
                weakSelf.value?.tickDSPAndDecks()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        cleanupResources.setTimer(timer)
    }

    private func tickDSPAndDecks() {
        let now = CFAbsoluteTimeGetCurrent()
        let bpm = referenceBpm()
        let beatSec = 60.0 / bpm

        // Modulação em tempo real: Trans Gate, Phaser, Flanger, Spiral & Jet
        if state.beatFxOn {
            switch state.beatFxType {
            case .trans_gate:
                let stepSec = max(0.05, state.beatFxBeats * 0.5 * beatSec)
                let phase = (now / stepSec).truncatingRemainder(dividingBy: 1.0)
                fxGateGain.outputVolume = phase < 0.48 ? 1.0 : 0.04
            case .phaser:
                let rateHz = 1.0 / max(0.5, state.beatFxBeats * 4.0 * beatSec)
                let lfo = 0.5 + 0.5 * sin(2.0 * Double.pi * rateHz * now)
                let centers: [Double] = [320, 740, 1450, 2600]
                for (idx, band) in fxPhaserEQ.bands.enumerated() {
                    band.frequency = Float(centers[idx] * (0.65 + 1.1 * lfo))
                }
            case .flanger:
                let rateHz = 1.0 / max(0.5, state.beatFxBeats * 4.0 * beatSec)
                let lfo = 0.5 + 0.5 * sin(2.0 * Double.pi * rateHz * now)
                fxFlangerDelay.delayTime = 0.0008 + lfo * 0.0044
            case .spiral:
                let baseDelay = max(0.04, min(1.95, state.beatFxBeats * beatSec))
                let lfo = sin(2.0 * Double.pi * (0.25 / max(0.25, beatSec)) * now)
                fxEchoDelay.delayTime = max(0.02, min(2.0, baseDelay * (1.0 + 0.018 * lfo)))
            default:
                break
            }
        }

        if state.colorFxType == .jet {
            for id in DeckId.allCases {
                if let d = state.decks[id], abs(d.colorKnob) >= 0.035, let jet = deckGraphs[id]?.jetDelayNode {
                    let amt = (abs(d.colorKnob) - 0.035) / 0.965
                    let freq = 0.35 + amt * 2.2
                    let lfo = 0.5 + 0.5 * sin(2.0 * Double.pi * freq * now)
                    jet.delayTime = 0.0012 + lfo * 0.0045
                }
            }
        }

        // Atualiza playhead dos decks e detecta fim de faixa
        for id in DeckId.allCases {
            guard let deck = state.decks[id], let core = renderCores[id] else { continue }
            let snap = core.snapshotStatus(consumeFlags: true)
            let renderRan = snap.renderTickCount != lastRenderTicks[id]
            lastRenderTicks[id] = snap.renderTickCount

            if snap.reachedEnd && deck.playing && deck.trickActive == nil {
                pauseDeck(id)
                patchDeck(id) { d in
                    d.currentTime = d.duration
                }
                continue
            }

            if deck.playing && deck.trickActive == nil {
                let pos = renderRan ? max(0, min(deck.duration > 0 ? deck.duration : snap.positionSec, snap.positionSec)) : getLiveDeckPosition(id)
                if abs(pos - deck.currentTime) > 0.016 {
                    patchDeck(id) { d in
                        d.currentTime = pos
                    }
                }
                if deck.loop == nil && deck.duration > 0 && pos >= deck.duration - 0.02 && !engine.isRunning {
                    pauseDeck(id)
                    patchDeck(id) { d in
                        d.currentTime = d.duration
                    }
                }
            }
        }
    }

    private func startLoudnessMeteringIfNeeded() {
        guard engine.isRunning, LiveLoudnessMonitor.isSupported, !loudnessMonitor.isRunning else { return }
        let weakSelf = ConsoleWeakBox(self)
        let throttle = loudnessThrottle
        loudnessMonitor.start { snapshot in
            // A sessão pode emitir a cada buffer; a tela só precisa de ~10 atualizações por segundo
            guard throttle.shouldEmit() else { return }
            Task { @MainActor in
                weakSelf.value?.masterLoudness = snapshot
            }
        }
    }

    private func applyMeterUpdate(a: (Float, Float), b: (Float, Float), master: (Float, Float)) {
        vuA = deckA.playing ? a : (0, 0)
        vuB = deckB.playing ? b : (0, 0)
        vuMaster = master
    }

    // MARK: Helpers

    private func patchDeck(_ id: DeckId, _ mutate: (inout DeckState) -> Void) {
        var deck = state.decks[id] ?? DeckState(id: id)
        mutate(&deck)
        state.decks[id] = deck
    }

    private func stopTrickTask(for id: DeckId) {
        trickGeneration[id, default: 0] &+= 1
        cleanupResources.setTrickTask(nil, for: id)
    }

    private func getCachedBuffer(forKey key: String) -> DecodedDeckAudio? {
        guard let found = bufferCache[key] else { return nil }
        bufferCacheOrder.removeAll { $0 == key }
        bufferCacheOrder.append(key)
        return found
    }

    private func storeCachedBuffer(_ audio: DecodedDeckAudio, forKey key: String) {
        bufferCache[key] = audio
        bufferCacheOrder.removeAll { $0 == key }
        bufferCacheOrder.append(key)
        evictBufferCacheIfNeeded()
    }

    private func evictBufferCacheIfNeeded() {
        guard bufferCache.count > Self.maxCachedBuffers else { return }
        var pinned = Set<String>()
        for id in DeckId.allCases {
            if let tid = state.decks[id]?.trackId {
                let encoded = tid.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? tid
                pinned.insert("/api/audio/track/\(encoded)")
            }
        }
        var idx = 0
        while bufferCache.count > Self.maxCachedBuffers && idx < bufferCacheOrder.count {
            let key = bufferCacheOrder[idx]
            if !pinned.contains(key) {
                if let removed = bufferCache.removeValue(forKey: key) {
                    retireBufferSafely(removed)
                }
                bufferCacheOrder.remove(at: idx)
            } else {
                idx += 1
            }
        }
    }

    private func retireBufferSafely(_ audio: DecodedDeckAudio) {
        retiredAudio.append(audio)
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(1.5))
            self?.retiredAudio.removeAll { $0 === audio }
        }
    }

    private func buildHotCues(track: TrackSummary, waveform: TrackWaveformData?) -> [HotCuePoint] {
        let beats = waveform?.beats ?? []
        func beatToSec(_ b: Int) -> Double {
            if !beats.isEmpty {
                let idx = max(0, min(beats.count - 1, b))
                return beats[idx]
            }
            return (Double(b) * 60.0) / max(1.0, track.bpm)
        }

        var cues: [HotCuePoint] = []
        var usedBeats = Set<Int>()

        if let dropBeat = track.drop {
            usedBeats.insert(dropBeat)
            cues.append(
                HotCuePoint(
                    index: cues.count,
                    label: "DROP",
                    sec: beatToSec(dropBeat),
                    beat: Double(dropBeat),
                    color: djSectionColors["drop"] ?? "#fb7185"
                )
            )
        }

        for hl in track.highlights ?? [] {
            if cues.count >= 8 { break }
            if usedBeats.contains(hl.startBeat) { continue }
            usedBeats.insert(hl.startBeat)
            cues.append(
                HotCuePoint(
                    index: cues.count,
                    label: hl.label == "buildup_to_drop" ? "BUILD→DROP" : "HIGHLIGHT",
                    sec: beatToSec(hl.startBeat),
                    beat: Double(hl.startBeat),
                    color: djSectionColors["highlight"] ?? "#22d3ee"
                )
            )
        }

        for sec in track.sections {
            if cues.count >= 8 { break }
            if usedBeats.contains(sec.startBeat) { continue }
            usedBeats.insert(sec.startBeat)
            cues.append(
                HotCuePoint(
                    index: cues.count,
                    label: sec.label.rawValue.uppercased(),
                    sec: beatToSec(sec.startBeat),
                    beat: Double(sec.startBeat),
                    color: djSectionColors[sec.label.rawValue] ?? "#94a3b8"
                )
            )
        }

        cues.sort { $0.sec < $1.sec }
        return Array(cues.prefix(8)).enumerated().map { idx, item in
            var updated = item
            updated.index = idx
            return updated
        }
    }

    // MARK: Offline Buffer Decoding & Synthesis

    private nonisolated static func decodeAudio(at url: URL, to targetFormat: AVAudioFormat) throws -> DecodedDeckAudio {
        let file = try AVAudioFile(forReading: url)
        let srcFormat = file.processingFormat
        let frameCount = AVAudioFrameCount(max(0, file.length))
        guard frameCount > 0 else {
            throw DJConsoleEngineError.emptyAudioFile
        }
        guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount) else {
            throw DJConsoleEngineError.bufferAllocationFailed
        }
        try file.read(into: srcBuffer)

        if srcFormat.sampleRate == targetFormat.sampleRate,
           srcFormat.channelCount == targetFormat.channelCount,
           srcFormat.commonFormat == .pcmFormatFloat32,
           !srcFormat.isInterleaved,
           let direct = DecodedDeckAudio(buffer: srcBuffer) {
            return direct
        }

        guard let converter = AVAudioConverter(from: srcFormat, to: targetFormat) else {
            throw DJConsoleEngineError.converterCreationFailed
        }
        if srcFormat.channelCount == 1 && targetFormat.channelCount == 2 {
            converter.channelMap = [0, 0]
        }

        let ratio = targetFormat.sampleRate / max(1.0, srcFormat.sampleRate)
        let dstCapacity = AVAudioFrameCount(ceil(Double(srcBuffer.frameLength) * ratio)) + 1024
        guard let dstBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: dstCapacity) else {
            throw DJConsoleEngineError.bufferAllocationFailed
        }

        var fed = false
        var convError: NSError?
        let status = converter.convert(to: dstBuffer, error: &convError) { _, outStatus in
            if fed {
                outStatus.pointee = .endOfStream
                return nil
            }
            fed = true
            outStatus.pointee = .haveData
            return srcBuffer
        }
        if status == .error, let convError {
            throw convError
        }
        guard let decoded = DecodedDeckAudio(buffer: dstBuffer) else {
            throw DJConsoleEngineError.bufferAllocationFailed
        }
        return decoded
    }

    private static func generatePinkNoiseBuffer(format: AVAudioFormat, seconds: Double) -> AVAudioPCMBuffer? {
        let length = AVAudioFrameCount(max(1, Int(format.sampleRate * seconds)))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: length) else { return nil }
        buffer.frameLength = length
        guard let channels = buffer.floatChannelData else { return nil }

        for ch in 0..<Int(format.channelCount) {
            let data = channels[ch]
            var b0: Float = 0
            var b1: Float = 0
            var b2: Float = 0
            for i in 0..<Int(length) {
                let w = Float.random(in: -1...1)
                b0 = 0.997 * b0 + w * 0.029
                b1 = 0.985 * b1 + w * 0.032
                b2 = 0.950 * b2 + w * 0.048
                data[i] = max(-1.0, min(1.0, (b0 + b1 + b2 + w * 0.18) * 1.4))
            }
        }
        return buffer
    }

    private static func synthesizeNoiseRiserBuffer(format: AVAudioFormat, durationSec: Double) -> AVAudioPCMBuffer? {
        let sr = format.sampleRate > 0 ? format.sampleRate : 44100
        let length = AVAudioFrameCount(max(1, Int(sr * durationSec)))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: length) else { return nil }
        buffer.frameLength = length
        guard let channels = buffer.floatChannelData else { return nil }

        let total = Int(length)
        let q = 3.2
        for ch in 0..<Int(format.channelCount) {
            let out = channels[ch]
            var b0: Double = 0
            var b1: Double = 0
            var b2: Double = 0
            var z1: Double = 0
            var z2: Double = 0
            for i in 0..<total {
                let u = Double(i) / Double(max(1, total - 1))
                let w = Double.random(in: -1...1)
                b0 = 0.997 * b0 + w * 0.029
                b1 = 0.985 * b1 + w * 0.032
                b2 = 0.950 * b2 + w * 0.048
                let noise = (b0 + b1 + b2 + w * 0.18) * 1.4

                // Biquad bandpass varrido exponencialmente 260 Hz -> 8400 Hz
                let fc = 260.0 * pow(8400.0 / 260.0, u)
                let omega = 2.0 * Double.pi * min(sr * 0.45, fc) / sr
                let alpha = sin(omega) / (2.0 * q)
                let cosW = cos(omega)
                let a0 = 1.0 + alpha
                let bb0 = alpha / a0
                let bb2 = -alpha / a0
                let aa1 = (-2.0 * cosW) / a0
                let aa2 = (1.0 - alpha) / a0

                // Direct Form II Transposed
                let y = bb0 * noise + z1
                z1 = -aa1 * y + z2
                z2 = bb2 * noise - aa2 * y

                let env: Double
                if u < 0.94 {
                    env = 0.001 * pow(0.36 / 0.001, u / 0.94)
                } else {
                    env = 0.36 * max(0.0, (1.0 - u) / 0.06)
                }
                out[i] = Float(max(-1.0, min(1.0, y * env * 2.5)))
            }
        }
        return buffer
    }

    private static func synthesizeSubDropBuffer(format: AVAudioFormat, durationSec: Double) -> AVAudioPCMBuffer? {
        let sr = format.sampleRate > 0 ? format.sampleRate : 44100
        let length = AVAudioFrameCount(max(1, Int(sr * durationSec)))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: length) else { return nil }
        buffer.frameLength = length
        guard let channels = buffer.floatChannelData else { return nil }

        let total = Int(length)
        var phase: Double = 0
        for i in 0..<total {
            let t = Double(i) / sr
            let freq: Double
            if t < 0.55 {
                freq = 96.0 * pow(34.0 / 96.0, t / 0.55)
            } else {
                freq = 34.0
            }
            phase += 2.0 * Double.pi * freq / sr
            let env: Double
            if t < 0.01 {
                env = 0.001 + (0.55 - 0.001) * (t / 0.01)
            } else {
                env = 0.55 * pow(0.001 / 0.55, (t - 0.01) / max(0.01, durationSec - 0.01))
            }
            let sample = Float(sin(phase) * env)
            for ch in 0..<Int(format.channelCount) {
                channels[ch][i] = sample
            }
        }
        return buffer
    }
}

import Accelerate
import AVFoundation
import Foundation
import Observation

// MARK: - Helpers

private final class StudioWeakBox<T: AnyObject>: @unchecked Sendable {
    weak var value: T?
    init(_ value: T) { self.value = value }
}

private final class StudioTimerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var timer: Timer?

    func replace(with newTimer: Timer?) {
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

    func invalidate() {
        replace(with: nil)
    }

    deinit {
        timer?.invalidate()
    }
}

private func studioEqKnobToDb(_ val: Double, killed: Bool) -> Float {
    if killed { return -42 }
    if val >= 0 { return Float(val * 6.0) }
    return Float(-28.0 * pow(abs(val), 1.35))
}

/// Processador lock-free de tap de áudio para cálculo de VU estéreo L/R e espectro FFT de 64 bandas.
private final class StudioMeterTapProcessor: @unchecked Sendable {
    static let fftSize = 512
    static let halfFFT = 256
    static let log2N: vDSP_Length = 9
    static let binCount = 64

    private let fftSetup: FFTSetup?
    private var hannWindow: [Float]
    private var monoSamples: [Float]
    private var windowed: [Float]
    private var realPart: [Float]
    private var imagPart: [Float]
    private var magnitudes: [Float]
    private var smoothedBins: [Float]
    private let binRanges: [(Int, Int)]

    private var lastEmitTime: CFAbsoluteTime = 0
    private let minEmitInterval: CFAbsoluteTime = 1.0 / 30.0
    private let stateLock = NSLock()
    private var activeFlag: Bool = false

    init() {
        self.fftSetup = vDSP_create_fftsetup(Self.log2N, FFTRadix(kFFTRadix2))
        self.hannWindow = [Float](repeating: 0, count: Self.fftSize)
        vDSP_hann_window(&hannWindow, vDSP_Length(Self.fftSize), Int32(vDSP_HANN_NORM))

        self.monoSamples = [Float](repeating: 0, count: Self.fftSize)
        self.windowed = [Float](repeating: 0, count: Self.fftSize)
        self.realPart = [Float](repeating: 0, count: Self.halfFFT)
        self.imagPart = [Float](repeating: 0, count: Self.halfFFT)
        self.magnitudes = [Float](repeating: 0, count: Self.halfFFT)
        self.smoothedBins = [Float](repeating: 0, count: Self.binCount)

        let maxBin = Self.halfFFT - 1
        var ranges: [(Int, Int)] = []
        ranges.reserveCapacity(Self.binCount)
        for i in 0..<Self.binCount {
            let t0 = pow(Double(i) / Double(Self.binCount), 1.5)
            let t1 = pow(Double(i + 1) / Double(Self.binCount), 1.5)
            let b0 = min(maxBin, Int(floor(t0 * Double(maxBin))))
            let b1 = min(Self.halfFFT, max(b0 + 1, Int(ceil(t1 * Double(maxBin)))))
            ranges.append((b0, b1))
        }
        self.binRanges = ranges
    }

    deinit {
        if let fftSetup {
            vDSP_destroy_fftsetup(fftSetup)
        }
    }

    func setActive(_ active: Bool) {
        stateLock.lock()
        activeFlag = active
        if !active {
            for i in 0..<smoothedBins.count {
                smoothedBins[i] = 0
            }
        }
        stateLock.unlock()
    }

    func process(
        buffer: AVAudioPCMBuffer,
        onUpdate: @escaping @Sendable (Float, Float, [Float], Float) -> Void
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastEmitTime < minEmitInterval {
            return
        }

        stateLock.lock()
        let isActive = activeFlag
        stateLock.unlock()
        guard isActive else { return }

        guard let channelData = buffer.floatChannelData else { return }
        let frameCount = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frameCount > 0, channels > 0 else { return }

        lastEmitTime = now

        let leftPtr = channelData[0]
        let rightPtr = channels > 1 ? channelData[1] : leftPtr

        var rmsL: Float = 0
        var rmsR: Float = 0
        vDSP_rmsqv(leftPtr, 1, &rmsL, vDSP_Length(frameCount))
        vDSP_rmsqv(rightPtr, 1, &rmsR, vDSP_Length(frameCount))

        var peakL: Float = 0
        var peakR: Float = 0
        vDSP_maxmgv(leftPtr, 1, &peakL, vDSP_Length(frameCount))
        vDSP_maxmgv(rightPtr, 1, &peakR, vDSP_Length(frameCount))

        let vuL = min(1.0, max(rmsL * 2.8, peakL * 0.72))
        let vuR = min(1.0, max(rmsR * 2.8, peakR * 0.72))

        // Preenche bloco de 512 amostras em mono para FFT
        let copyCount = min(frameCount, Self.fftSize)
        if channels > 1 {
            var half: Float = 0.5
            vDSP_vadd(leftPtr, 1, rightPtr, 1, &monoSamples, 1, vDSP_Length(copyCount))
            vDSP_vsmul(monoSamples, 1, &half, &monoSamples, 1, vDSP_Length(copyCount))
        } else {
            memcpy(&monoSamples, leftPtr, copyCount * MemoryLayout<Float>.size)
        }
        if copyCount < Self.fftSize {
            for i in copyCount..<Self.fftSize {
                monoSamples[i] = 0
            }
        }

        var binsCopy = [Float](repeating: 0, count: Self.binCount)
        var bassEnergy: Float = 0

        if let fftSetup {
            vDSP_vmul(monoSamples, 1, hannWindow, 1, &windowed, 1, vDSP_Length(Self.fftSize))

            realPart.withUnsafeMutableBufferPointer { realBuf in
                imagPart.withUnsafeMutableBufferPointer { imagBuf in
                    var split = DSPSplitComplex(realp: realBuf.baseAddress!, imagp: imagBuf.baseAddress!)
                    windowed.withUnsafeBufferPointer { winBuf in
                        winBuf.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: Self.halfFFT) { complexPtr in
                            vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(Self.halfFFT))
                        }
                    }
                    vDSP_fft_zrip(fftSetup, &split, 1, Self.log2N, FFTDirection(kFFTDirection_Forward))
                    vDSP_zvabs(&split, 1, &magnitudes, 1, vDSP_Length(Self.halfFFT))
                }
            }

            let normScale = 1.0 / Float(Self.fftSize)
            let smoothPrev: Float = 0.76
            let smoothCurr: Float = 0.24

            for i in 0..<Self.binCount {
                let (b0, b1) = binRanges[i]
                var sum: Float = 0
                for b in b0..<b1 {
                    sum += magnitudes[b] * normScale
                }
                let avgMag = sum / Float(max(1, b1 - b0))
                let db = 20.0 * log10f(max(avgMag, 1e-6))
                // Mapeia [-76 dB ... -6 dB] para [0 ... 1]
                let norm = max(0.0, min(1.0, (db + 76.0) / 70.0))
                let nextVal = smoothPrev * smoothedBins[i] + smoothCurr * norm
                smoothedBins[i] = nextVal
                binsCopy[i] = nextVal
            }

            bassEnergy = (binsCopy[0] + binsCopy[1] + binsCopy[2] + binsCopy[3]) * 0.25
        }

        onUpdate(vuL, vuR, binsCopy, bassEnergy)
    }
}

// MARK: - StudioAudioEngine

/// Motor de áudio nativo em tempo real (AVAudioEngine) com EQ DJ isolador de 3 bandas + Kill,
/// Color Filter bipolar (LPF/HPF), Pitch/Tempo ±12% com Key Lock, CUE CDJ, Loop de região/batidas,
/// medição VU estéreo L/R e espectro FFT de 64 bandas.
@MainActor
@Observable
public final class StudioAudioEngine {
    // MARK: Observable State

    public private(set) var meta: AudioSourceMeta?
    public private(set) var playing: Bool = false
    public private(set) var loading: Bool = false
    public private(set) var currentTime: Double = 0
    public private(set) var duration: Double = 0
    public private(set) var volume: Double = 0.9
    public private(set) var muted: Bool = false
    public private(set) var loop: Bool = false
    public private(set) var cuePoint: Double = 0
    public private(set) var loopRegion: LoopRegion?
    public private(set) var pitchPct: Double = 0
    public private(set) var keyLock: Bool = true
    public private(set) var eqLow: Double = 0
    public private(set) var eqMid: Double = 0
    public private(set) var eqHigh: Double = 0
    public private(set) var killLow: Bool = false
    public private(set) var killMid: Bool = false
    public private(set) var killHigh: Bool = false
    public private(set) var filterKnob: Double = 0

    public private(set) var vuLeft: Float = 0
    public private(set) var vuRight: Float = 0
    public private(set) var spectrumBins: [Float] = Array(repeating: 0, count: 64)
    public private(set) var bassEnergy: Float = 0

    /// Callback disparado ao iniciar reprodução (ex.: para pausar o DJ Console).
    public var onPlaybackStarted: (() -> Void)?

    // MARK: Audio Graph & Runtime

    private let fileCache: AudioFileCache
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let timePitchNode = AVAudioUnitTimePitch()
    private let eqNode = AVAudioUnitEQ(numberOfBands: 4)
    private let channelMixer = AVAudioMixerNode()
    private let meterProcessor = StudioMeterTapProcessor()

    private let canonicalFormat: AVAudioFormat
    private var currentUpstreamFormat: AVAudioFormat?
    private var audioFile: AVAudioFile?
    private var fileSampleRate: Double = 44100
    private var fileTotalFrames: AVAudioFramePosition = 0

    private var scheduledStartFrame: AVAudioFramePosition = 0
    private var isNodeScheduled: Bool = false
    private var playbackGeneration: UInt64 = 0
    private var loadGeneration: UInt64 = 0
    private var cueHoldActive: Bool = false

    private var anchorWallTime: CFAbsoluteTime = 0
    private var anchorSec: Double = 0

    private let timerBox = StudioTimerBox()

    // MARK: Lifecycle

    public init(fileCache: AudioFileCache = .shared) {
        self.fileCache = fileCache

        let hwRate = engine.outputNode.outputFormat(forBus: 0).sampleRate
        let safeRate = hwRate > 0 ? hwRate : 44100
        self.canonicalFormat = AVAudioFormat(standardFormatWithSampleRate: safeRate, channels: 2)
            ?? AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 2)!

        setupAudioGraph()
        syncDspParams()
        applyPitchSettings()
    }

    deinit {
        timerBox.invalidate()
        channelMixer.removeTap(onBus: 0)
        playerNode.stop()
        engine.stop()
    }

    private func setupAudioGraph() {
        engine.attach(playerNode)
        engine.attach(timePitchNode)
        engine.attach(eqNode)
        engine.attach(channelMixer)

        // Configura 3 bandas de EQ Isolador + 1 banda de Color Filter
        let bands = eqNode.bands
        bands[0].filterType = .lowShelf
        bands[0].frequency = 250
        bands[0].gain = 0
        bands[0].bypass = false

        bands[1].filterType = .parametric
        bands[1].frequency = 1200
        bands[1].bandwidth = 1.56
        bands[1].gain = 0
        bands[1].bypass = false

        bands[2].filterType = .highShelf
        bands[2].frequency = 3800
        bands[2].gain = 0
        bands[2].bypass = false

        bands[3].filterType = .resonantLowPass
        bands[3].frequency = 18000
        bands[3].bandwidth = 1.0
        bands[3].gain = 0
        bands[3].bypass = true

        connectUpstreamNodes(format: canonicalFormat)
        engine.connect(channelMixer, to: engine.mainMixerNode, format: canonicalFormat)

        let processor = meterProcessor
        let weakSelf = StudioWeakBox(self)
        channelMixer.installTap(onBus: 0, bufferSize: 1024, format: canonicalFormat) { buffer, _ in
            processor.process(buffer: buffer) { vuL, vuR, bins, bass in
                Task { @MainActor in
                    weakSelf.value?.applyMeterUpdate(vuLeft: vuL, vuRight: vuR, bins: bins, bassEnergy: bass)
                }
            }
        }
    }

    private func connectUpstreamNodes(format: AVAudioFormat) {
        if let currentUpstreamFormat, currentUpstreamFormat == format {
            return
        }
        let wasRunning = engine.isRunning
        if wasRunning {
            playerNode.stop()
        }
        engine.disconnectNodeOutput(playerNode)
        engine.disconnectNodeOutput(timePitchNode)
        engine.disconnectNodeOutput(eqNode)

        engine.connect(playerNode, to: timePitchNode, format: format)
        engine.connect(timePitchNode, to: eqNode, format: format)
        engine.connect(eqNode, to: channelMixer, format: format)
        currentUpstreamFormat = format
    }

    private func ensureEngineStarted() {
        guard !engine.isRunning else { return }
        engine.prepare()
        try? engine.start()
    }

    // MARK: Loading & Playback

    public func loadAndPlay(meta: AudioSourceMeta, startAtSec: Double = 0) async {
        await load(meta: meta, startAtSec: startAtSec, autoplay: true)
    }

    public func load(meta: AudioSourceMeta, startAtSec: Double = 0, autoplay: Bool = false) async {
        loadGeneration &+= 1
        let currentLoadGen = loadGeneration
        cueHoldActive = false

        let sameURL = self.meta?.url == meta.url && audioFile != nil
        let initialCue = meta.highlightStart ?? startAtSec

        if sameURL {
            self.meta = meta
            if startAtSec > 0 {
                cuePoint = max(0, min(duration, startAtSec))
                seek(to: startAtSec)
            }
            if autoplay {
                play()
            }
            return
        }

        pauseInternal(keepCueHold: false)
        audioFile = nil
        fileTotalFrames = 0
        self.meta = meta
        loading = true
        currentTime = startAtSec
        duration = 0
        cuePoint = max(0, initialCue)
        loopRegion = nil

        do {
            let localURL = try await fileCache.localURL(for: meta.url, resolvedPath: meta.resolvedPath)
            guard currentLoadGen == loadGeneration else { return }

            let openedFile = try AVAudioFile(forReading: localURL)
            guard currentLoadGen == loadGeneration else { return }

            let procFormat = openedFile.processingFormat
            let totalFrames = max(0, openedFile.length)
            let sampleRate = procFormat.sampleRate > 0 ? procFormat.sampleRate : 44100
            let fileDuration = Double(totalFrames) / sampleRate

            connectUpstreamNodes(format: procFormat)

            self.audioFile = openedFile
            self.fileSampleRate = sampleRate
            self.fileTotalFrames = totalFrames
            self.duration = fileDuration
            self.cuePoint = max(0, min(fileDuration, initialCue))
            let clampedStart = max(0, min(max(0, fileDuration - 0.05), startAtSec))
            self.currentTime = clampedStart
            self.anchorSec = clampedStart
            self.scheduledStartFrame = AVAudioFramePosition(clampedStart * sampleRate)
            self.loading = false

            applyPitchSettings()
            syncDspParams()

            if autoplay {
                play()
            }
        } catch {
            guard currentLoadGen == loadGeneration else { return }
            self.loading = false
            self.playing = false
        }
    }

    public func togglePlay() {
        guard meta != nil else { return }
        cueHoldActive = false
        if playing {
            pause()
        } else {
            play()
        }
    }

    public func play() {
        guard audioFile != nil else { return }
        if playing && isNodeScheduled { return }

        onPlaybackStarted?()
        ensureEngineStarted()
        applyPitchSettings()
        syncDspParams()

        let startSec: Double
        if currentTime >= max(0, duration - 0.05) && duration > 0 {
            startSec = 0
        } else {
            startSec = currentTime
        }

        schedulePlayback(fromSeconds: startSec)
        playing = true
        loading = false
        meterProcessor.setActive(true)
        startPositionTimer()
    }

    public func pause() {
        cueHoldActive = false
        pauseInternal(keepCueHold: false)
    }

    public func stop() {
        cueHoldActive = false
        pauseInternal(keepCueHold: false)
        currentTime = 0
        anchorSec = 0
        scheduledStartFrame = 0
    }

    public func seek(to seconds: Double) {
        guard meta != nil else { return }
        let maxSec = duration > 0 ? duration : max(0, seconds)
        let clamped = max(0, min(seconds, maxSec))

        currentTime = clamped
        anchorSec = clamped
        anchorWallTime = CFAbsoluteTimeGetCurrent()

        if playing, audioFile != nil {
            schedulePlayback(fromSeconds: clamped)
        } else {
            scheduledStartFrame = AVAudioFramePosition(clamped * fileSampleRate)
        }
    }

    // MARK: CDJ CUE & Beat Jump & Loops

    public func setCuePoint(_ sec: Double? = nil) {
        guard meta != nil else { return }
        let target = sec ?? livePlaybackPosition()
        let maxSec = duration > 0 ? duration : max(0, target)
        cuePoint = max(0, min(target, maxSec))
    }

    public func jumpToCue() {
        guard meta != nil else { return }
        cueHoldActive = false
        pauseInternal(keepCueHold: false)
        seek(to: cuePoint)
    }

    public func cuePress() {
        guard meta != nil, audioFile != nil else { return }
        if playing {
            jumpToCue()
            return
        }
        let pos = livePlaybackPosition()
        if abs(pos - cuePoint) > 0.18 {
            setCuePoint(pos)
            return
        }
        cueHoldActive = true
        seek(to: cuePoint)
        play()
    }

    public func cueRelease() {
        guard cueHoldActive else { return }
        cueHoldActive = false
        pauseInternal(keepCueHold: false)
        seek(to: cuePoint)
    }

    public func beatJump(_ deltaBeats: Double) {
        guard meta != nil, duration > 0 else { return }
        let bpm = meta?.bpm
        let deltaSec = (bpm ?? 0) > 0 ? deltaBeats * (60.0 / bpm!) : deltaBeats * 0.5
        seek(to: livePlaybackPosition() + deltaSec)
    }

    public func toggleLoop() {
        loop.toggle()
    }

    public func setLoopRegion(_ region: LoopRegion) {
        let start = max(0, region.start)
        let endCap = duration > 0 ? duration : max(start + 0.4, region.end)
        let end = min(endCap, max(start + 0.1, region.end))
        loopRegion = LoopRegion(start: start, end: end, label: region.label, beats: region.beats)
        let pos = livePlaybackPosition()
        if pos < start || pos >= end {
            seek(to: start)
        }
    }

    public func clearLoopRegion() {
        loopRegion = nil
    }

    public func toggleHighlightLoop() {
        guard let meta, let hStart = meta.highlightStart, let hEnd = meta.highlightEnd else { return }
        if let current = loopRegion,
           abs(current.start - hStart) < 0.05,
           abs(current.end - hEnd) < 0.05 {
            loopRegion = nil
            return
        }
        let start = max(0, hStart)
        let end = max(start + 0.4, hEnd)
        setLoopRegion(LoopRegion(start: start, end: end, label: "Trecho"))
    }

    public func setBeatLoop(_ beats: Double) {
        guard let meta, let bpm = meta.bpm, bpm > 0, duration > 0 else { return }
        if let current = loopRegion, current.beats == beats {
            loopRegion = nil
            return
        }
        let start = livePlaybackPosition()
        let span = beats * (60.0 / bpm)
        let end = min(duration, start + span)
        guard end - start >= 0.25 else { return }
        let label = beats.truncatingRemainder(dividingBy: 1) == 0 ? "\(Int(beats))b" : "\(beats)b"
        loopRegion = LoopRegion(start: start, end: end, label: label, beats: beats)
    }

    // MARK: Mixer, EQ, Filter & Pitch

    public func setVolume(_ vol: Double) {
        let clamped = max(0, min(1, vol))
        volume = clamped
        muted = clamped == 0
        syncDspParams()
    }

    public func toggleMute() {
        muted.toggle()
        syncDspParams()
    }

    public func setPitchPct(_ pct: Double) {
        let clamped = max(-12.0, min(12.0, (pct * 10.0).rounded() / 10.0))
        pitchPct = clamped
        applyPitchSettings()
    }

    public func resetPitch() {
        setPitchPct(0)
    }

    public func setKeyLock(_ enabled: Bool) {
        keyLock = enabled
        applyPitchSettings()
    }

    public func toggleKeyLock() {
        keyLock.toggle()
        applyPitchSettings()
    }

    public func setEQ(low: Double? = nil, mid: Double? = nil, high: Double? = nil) {
        if let low { eqLow = max(-1, min(1, low)) }
        if let mid { eqMid = max(-1, min(1, mid)) }
        if let high { eqHigh = max(-1, min(1, high)) }
        syncDspParams()
    }

    public func setEQ(band: EQBand, value: Double) {
        let clamped = max(-1, min(1, value))
        switch band {
        case .low: eqLow = clamped
        case .mid: eqMid = clamped
        case .high: eqHigh = clamped
        }
        syncDspParams()
    }

    public func toggleKill(band: EQBand) {
        switch band {
        case .low: killLow.toggle()
        case .mid: killMid.toggle()
        case .high: killHigh.toggle()
        }
        syncDspParams()
    }

    public func setFilterKnob(_ val: Double) {
        filterKnob = max(-1, min(1, val))
        syncDspParams()
    }

    public func resetEQ() {
        eqLow = 0
        eqMid = 0
        eqHigh = 0
        killLow = false
        killMid = false
        killHigh = false
        filterKnob = 0
        syncDspParams()
    }

    public func resetMixer() {
        eqLow = 0
        eqMid = 0
        eqHigh = 0
        killLow = false
        killMid = false
        killHigh = false
        filterKnob = 0
        pitchPct = 0
        applyPitchSettings()
        syncDspParams()
    }

    public func hasActiveDsp() -> Bool {
        abs(eqLow) > 0.01
            || abs(eqMid) > 0.01
            || abs(eqHigh) > 0.01
            || killLow
            || killMid
            || killHigh
            || abs(filterKnob) >= 0.035
            || abs(pitchPct) > 0.05
    }

    public func updateMeta(waveform: RgbWaveform?, forURL url: String? = nil) {
        guard var current = meta else { return }
        if let url, current.url != url { return }
        current.waveform = waveform
        meta = current
    }

    public func livePlaybackPosition() -> Double {
        guard playing, isNodeScheduled else {
            return currentTime
        }
        if let nodeTime = playerNode.lastRenderTime,
           nodeTime.isSampleTimeValid,
           let playerTime = playerNode.playerTime(forNodeTime: nodeTime),
           playerTime.sampleTime >= 0 {
            let sampleRate = playerTime.sampleRate > 0 ? playerTime.sampleRate : fileSampleRate
            let framePos = Double(scheduledStartFrame) + Double(playerTime.sampleTime)
            let sec = framePos / max(1.0, sampleRate)
            return max(0, min(duration > 0 ? duration : sec, sec))
        }
        let rate = max(0.5, min(1.5, 1.0 + pitchPct / 100.0))
        let elapsed = (CFAbsoluteTimeGetCurrent() - anchorWallTime) * rate
        let sec = anchorSec + elapsed
        return max(0, min(duration > 0 ? duration : sec, sec))
    }

    // MARK: Internal DSP & Scheduling

    private func pauseInternal(keepCueHold: Bool) {
        if !keepCueHold {
            cueHoldActive = false
        }
        let pos = livePlaybackPosition()
        playbackGeneration &+= 1
        playerNode.stop()
        isNodeScheduled = false
        playing = false
        currentTime = pos
        anchorSec = pos
        meterProcessor.setActive(false)
        stopPositionTimer()
        resetMeters()
    }

    private func schedulePlayback(fromSeconds sec: Double) {
        guard let file = audioFile, fileTotalFrames > 0 else { return }

        playbackGeneration &+= 1
        let gen = playbackGeneration

        playerNode.stop()
        isNodeScheduled = false

        let clampedSec = max(0, min(duration > 0 ? max(0, duration - 0.01) : sec, sec))
        let startFrame = min(max(0, AVAudioFramePosition(clampedSec * fileSampleRate)), max(0, fileTotalFrames - 1))
        let remaining = fileTotalFrames - startFrame
        guard remaining > 0 else {
            handleSegmentEnded(generation: gen)
            return
        }

        scheduledStartFrame = startFrame
        anchorSec = Double(startFrame) / max(1.0, fileSampleRate)
        anchorWallTime = CFAbsoluteTimeGetCurrent()

        let frameCount = AVAudioFrameCount(min(remaining, AVAudioFramePosition(UInt32.max)))
        playerNode.scheduleSegment(
            file,
            startingFrame: startFrame,
            frameCount: frameCount,
            at: nil,
            completionCallbackType: .dataPlayedBack
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleSegmentEnded(generation: gen)
            }
        }

        playerNode.play()
        isNodeScheduled = true
    }

    private func handleSegmentEnded(generation: UInt64) {
        guard generation == playbackGeneration, playing else { return }
        if let reg = loopRegion {
            schedulePlayback(fromSeconds: reg.start)
            currentTime = reg.start
            return
        }
        if loop {
            schedulePlayback(fromSeconds: 0)
            currentTime = 0
            return
        }
        cueHoldActive = false
        playerNode.stop()
        isNodeScheduled = false
        playing = false
        currentTime = duration
        anchorSec = duration
        meterProcessor.setActive(false)
        stopPositionTimer()
        resetMeters()
    }

    private func applyPitchSettings() {
        let rate = Float(max(0.5, min(1.5, 1.0 + pitchPct / 100.0)))
        if playing {
            let pos = livePlaybackPosition()
            anchorSec = pos
            anchorWallTime = CFAbsoluteTimeGetCurrent()
        }
        timePitchNode.rate = rate
        if keyLock {
            timePitchNode.pitch = 0
        } else {
            // Modo vinil: ajusta altura tonal proporcional à razão da velocidade (1200 * log2(rate))
            timePitchNode.pitch = max(-2400, min(2400, 1200.0 * log2f(rate)))
        }
    }

    private func syncDspParams() {
        let bands = eqNode.bands
        bands[0].gain = studioEqKnobToDb(eqLow, killed: killLow)
        bands[1].gain = studioEqKnobToDb(eqMid, killed: killMid)
        bands[2].gain = studioEqKnobToDb(eqHigh, killed: killHigh)

        let f = filterKnob
        let colorBand = bands[3]
        if abs(f) < 0.035 {
            colorBand.bypass = true
            colorBand.frequency = 1000
            colorBand.bandwidth = 1.0
        } else if f < 0 {
            let t = (abs(f) - 0.035) / 0.965
            colorBand.filterType = .resonantLowPass
            colorBand.frequency = Float(18000.0 * pow(145.0 / 18000.0, t))
            colorBand.bandwidth = Float(max(0.25, 1.15 - t * 0.8))
            colorBand.bypass = false
        } else {
            let t = (f - 0.035) / 0.965
            colorBand.filterType = .resonantHighPass
            colorBand.frequency = Float(32.0 * pow(6200.0 / 32.0, t))
            colorBand.bandwidth = Float(max(0.25, 1.15 - t * 0.8))
            colorBand.bypass = false
        }

        channelMixer.outputVolume = muted ? 0 : Float(volume)
    }

    private func startPositionTimer() {
        guard !timerBox.hasTimer() else { return }
        let weakSelf = StudioWeakBox(self)
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { _ in
            Task { @MainActor in
                weakSelf.value?.tickPosition()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        timerBox.replace(with: timer)
    }

    private func stopPositionTimer() {
        timerBox.invalidate()
    }

    private func tickPosition() {
        guard playing else {
            stopPositionTimer()
            return
        }
        var pos = livePlaybackPosition()
        if let reg = loopRegion, pos >= reg.end - 0.015 {
            schedulePlayback(fromSeconds: reg.start)
            pos = reg.start
        } else if duration > 0, pos >= duration - 0.015 {
            if !engine.isRunning {
                handleSegmentEnded(generation: playbackGeneration)
                return
            }
        }
        currentTime = pos
    }

    private func applyMeterUpdate(vuLeft: Float, vuRight: Float, bins: [Float], bassEnergy: Float) {
        guard playing else { return }
        self.vuLeft = vuLeft
        self.vuRight = vuRight
        self.spectrumBins = bins
        self.bassEnergy = bassEnergy
    }

    private func resetMeters() {
        vuLeft = 0
        vuRight = 0
        bassEnergy = 0
        if spectrumBins.contains(where: { $0 != 0 }) {
            spectrumBins = Array(repeating: 0, count: 64)
        }
    }
}

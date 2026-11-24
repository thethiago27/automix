import AVFoundation
import Foundation
import XCTest
@testable import AutoMixCore

@MainActor
final class AudioEngineTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("AutoMixAudioEngineTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    private func makeTestCache() -> AudioFileCache {
        let cacheDir = tempDir.appendingPathComponent("cache", isDirectory: true)
        return AudioFileCache(cacheDirectory: cacheDir)
    }

    private func createTestWAV(filename: String = "test_tone.wav", durationSec: Double = 2.0, sampleRate: Double = 44100, freqHz: Double = 440.0) throws -> URL {
        let wavURL = tempDir.appendingPathComponent(filename)
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
        let frameCount = AVAudioFrameCount(sampleRate * durationSec)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount

        if let channels = buffer.floatChannelData {
            for i in 0..<Int(frameCount) {
                let sample = Float(sin(2.0 * Double.pi * freqHz * Double(i) / sampleRate) * 0.25)
                channels[0][i] = sample
                channels[1][i] = sample
            }
        }

        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let file = try AVAudioFile(
            forWriting: wavURL,
            settings: settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try file.write(from: buffer)
        return wavURL
    }

    func testStudioAudioEngineInitialStateAndDspControls() {
        let engine = StudioAudioEngine(fileCache: makeTestCache())

        XCTAssertNil(engine.meta)
        XCTAssertFalse(engine.playing)
        XCTAssertFalse(engine.loading)
        XCTAssertEqual(engine.currentTime, 0)
        XCTAssertEqual(engine.duration, 0)
        XCTAssertEqual(engine.volume, 0.9, accuracy: 0.001)
        XCTAssertFalse(engine.muted)
        XCTAssertFalse(engine.loop)
        XCTAssertEqual(engine.cuePoint, 0)
        XCTAssertNil(engine.loopRegion)
        XCTAssertEqual(engine.pitchPct, 0)
        XCTAssertTrue(engine.keyLock)
        XCTAssertEqual(engine.eqLow, 0)
        XCTAssertEqual(engine.eqMid, 0)
        XCTAssertEqual(engine.eqHigh, 0)
        XCTAssertFalse(engine.killLow)
        XCTAssertFalse(engine.killMid)
        XCTAssertFalse(engine.killHigh)
        XCTAssertEqual(engine.filterKnob, 0)
        XCTAssertEqual(engine.vuLeft, 0)
        XCTAssertEqual(engine.vuRight, 0)
        XCTAssertEqual(engine.spectrumBins.count, 64)
        XCTAssertEqual(engine.bassEnergy, 0)
        XCTAssertFalse(engine.hasActiveDsp())

        // Pitch clamping ±12% and 0.1% rounding
        engine.setPitchPct(25.0)
        XCTAssertEqual(engine.pitchPct, 12.0)
        XCTAssertTrue(engine.hasActiveDsp())

        engine.setPitchPct(-19.4)
        XCTAssertEqual(engine.pitchPct, -12.0)

        engine.setPitchPct(3.26)
        XCTAssertEqual(engine.pitchPct, 3.3, accuracy: 0.001)

        engine.resetPitch()
        XCTAssertEqual(engine.pitchPct, 0)
        XCTAssertFalse(engine.hasActiveDsp())

        // KeyLock toggle
        engine.setKeyLock(false)
        XCTAssertFalse(engine.keyLock)
        engine.toggleKeyLock()
        XCTAssertTrue(engine.keyLock)

        // EQ & Kill clamping and behavior
        engine.setEQ(low: -2.0, mid: 0.5, high: 3.0)
        XCTAssertEqual(engine.eqLow, -1.0)
        XCTAssertEqual(engine.eqMid, 0.5)
        XCTAssertEqual(engine.eqHigh, 1.0)
        XCTAssertTrue(engine.hasActiveDsp())

        engine.setEQ(band: .mid, value: -1.5)
        XCTAssertEqual(engine.eqMid, -1.0)

        engine.toggleKill(band: .low)
        engine.toggleKill(band: .high)
        XCTAssertTrue(engine.killLow)
        XCTAssertFalse(engine.killMid)
        XCTAssertTrue(engine.killHigh)

        // Color Filter clamping
        engine.setFilterKnob(-2.5)
        XCTAssertEqual(engine.filterKnob, -1.0)
        engine.setFilterKnob(2.5)
        XCTAssertEqual(engine.filterKnob, 1.0)

        // Reset EQ keeps pitch, Reset Mixer resets pitch too
        engine.setPitchPct(4.0)
        engine.resetEQ()
        XCTAssertEqual(engine.eqLow, 0)
        XCTAssertEqual(engine.eqMid, 0)
        XCTAssertEqual(engine.eqHigh, 0)
        XCTAssertFalse(engine.killLow)
        XCTAssertFalse(engine.killHigh)
        XCTAssertEqual(engine.filterKnob, 0)
        XCTAssertEqual(engine.pitchPct, 4.0)

        engine.resetMixer()
        XCTAssertEqual(engine.pitchPct, 0)
        XCTAssertFalse(engine.hasActiveDsp())

        // Volume & mute
        engine.setVolume(0)
        XCTAssertEqual(engine.volume, 0)
        XCTAssertTrue(engine.muted)
        engine.setVolume(1.5)
        XCTAssertEqual(engine.volume, 1.0)
        XCTAssertFalse(engine.muted)
        engine.toggleMute()
        XCTAssertTrue(engine.muted)
    }

    func testDJConsoleEngineInitialStateControlsHotCuesAndCrossfaderBounds() async throws {
        let console = DJConsoleEngine(fileCache: makeTestCache())
        defer { console.clearCache() }

        XCTAssertEqual(console.deckA.id, .A)
        XCTAssertEqual(console.deckB.id, .B)
        XCTAssertFalse(console.deckA.playing)
        XCTAssertFalse(console.deckB.playing)
        XCTAssertEqual(console.state.crossfader, 0)
        XCTAssertEqual(console.state.crossfaderCurve, .smooth)
        XCTAssertEqual(console.state.colorFxType, .filter)
        XCTAssertEqual(console.state.beatFxType, .echo)
        XCTAssertEqual(console.state.beatFxTarget, .MASTER)
        XCTAssertFalse(console.state.beatFxOn)
        XCTAssertEqual(console.state.masterVolume, 0.9, accuracy: 0.001)
        XCTAssertEqual(console.state.masterDeck, .A)
        XCTAssertFalse(console.state.autoFading)

        // Pitch clamping & sync
        console.setPitchPct(.A, pct: 18.0)
        XCTAssertEqual(console.deckA.pitchPct, 12.0)
        console.setPitchPct(.A, pct: -15.0)
        XCTAssertEqual(console.deckA.pitchPct, -12.0)
        console.setPitchPct(.A, pct: 0)

        // EQ, Kill & Color FX
        console.setDeckEQ(.A, band: .low, value: -1.8)
        console.setDeckEQ(.A, mid: 1.4, high: -0.5)
        XCTAssertEqual(console.deckA.eqLow, -1.0)
        XCTAssertEqual(console.deckA.eqMid, 1.0)
        XCTAssertEqual(console.deckA.eqHigh, -0.5)

        console.toggleDeckKill(.A, band: .low)
        console.toggleDeckKill(.A, band: .mid)
        XCTAssertTrue(console.deckA.killLow)
        XCTAssertTrue(console.deckA.killMid)
        XCTAssertFalse(console.deckA.killHigh)

        console.setColorFxType(.crush)
        console.setDeckColorKnob(.A, value: -2.0)
        XCTAssertEqual(console.state.colorFxType, .crush)
        XCTAssertEqual(console.deckA.colorKnob, -1.0)

        console.resetDeckEQ(.A)
        XCTAssertEqual(console.deckA.eqLow, 0)
        XCTAssertEqual(console.deckA.eqMid, 0)
        XCTAssertEqual(console.deckA.eqHigh, 0)
        XCTAssertFalse(console.deckA.killLow)
        XCTAssertFalse(console.deckA.killMid)
        XCTAssertEqual(console.deckA.colorKnob, 0)

        // Hot cues set & clear
        console.setHotCue(.A, index: 2, sec: 12.5, label: "BUILD")
        console.setHotCue(.A, index: 0, sec: 4.0, label: "INTRO")
        console.setHotCue(.A, index: 99, sec: 1.0) // out of bounds 0..<8 ignored
        XCTAssertEqual(console.deckA.hotCues.map(\.index), [0, 2])
        XCTAssertEqual(console.deckA.hotCues.first?.label, "INTRO")
        XCTAssertEqual(console.deckA.hotCues.last?.sec, 12.5)

        console.clearHotCue(.A, index: 0)
        XCTAssertEqual(console.deckA.hotCues.map(\.index), [2])

        // Crossfader curves & target clamping
        for curve in [CrossfaderCurve.smooth, .club, .scratch] {
            console.setCrossfaderCurve(curve)
            XCTAssertEqual(console.state.crossfaderCurve, curve)
        }
        console.setCrossfader(2.5)
        XCTAssertEqual(console.state.crossfader, 1.0)
        console.setCrossfader(-2.5)
        XCTAssertEqual(console.state.crossfader, -1.0)

        // autoFadeTo clamps targets to [-1, 1]
        console.autoFadeTo(3.0, durationSec: 0.06)
        try await Task.sleep(for: .milliseconds(160))
        XCTAssertEqual(console.state.crossfader, 1.0, accuracy: 0.001)
        XCTAssertFalse(console.state.autoFading)

        console.autoFadeTo(-3.0, durationSec: 0.06)
        try await Task.sleep(for: .milliseconds(160))
        XCTAssertEqual(console.state.crossfader, -1.0, accuracy: 0.001)
        XCTAssertFalse(console.state.autoFading)

        // Beat FX & master controls
        console.setBeatFxType(.spiral)
        console.setBeatFxTarget(.B)
        console.setBeatFxBeats(32.0)
        XCTAssertEqual(console.state.beatFxBeats, 16.0)
        console.setBeatFxDepth(1.5)
        XCTAssertEqual(console.state.beatFxDepth, 1.0)
        console.toggleBeatFx()
        XCTAssertTrue(console.state.beatFxOn)
        console.setMasterDeck(.B)
        XCTAssertEqual(console.state.masterDeck, .B)
        console.setMasterVolume(1.5)
        XCTAssertEqual(console.state.masterVolume, 1.0)
    }

    func testRealWAVPlaybackSmokeInStudioAndConsoleEngines() async throws {
        let wavURLA = try createTestWAV(filename: "deck_a.wav", durationSec: 2.0, sampleRate: 44100, freqHz: 220)
        let wavURLB = try createTestWAV(filename: "deck_b.wav", durationSec: 2.0, sampleRate: 48000, freqHz: 330)
        let cache = makeTestCache()

        // 1. StudioAudioEngine real WAV playback smoke test
        let studioEngine = StudioAudioEngine(fileCache: cache)
        var studioCallbackFired = false
        studioEngine.onPlaybackStarted = { studioCallbackFired = true }

        let meta = AudioSourceMeta(
            id: "trk-smoke",
            title: "Smoke Tone",
            subtitle: "440 Hz",
            url: wavURLA.path,
            resolvedPath: wavURLA.path,
            highlightStart: 0.4,
            highlightEnd: 1.2,
            bpm: 120.0,
            musicalKey: "8A",
            trackId: "trk-smoke"
        )

        await studioEngine.loadAndPlay(meta: meta, startAtSec: 0.2)
        XCTAssertTrue(studioCallbackFired)
        XCTAssertFalse(studioEngine.loading)
        XCTAssertEqual(studioEngine.duration, 2.0, accuracy: 0.05)
        XCTAssertTrue(studioEngine.playing)

        studioEngine.setEQ(low: -0.4, mid: 0.2, high: 0.1)
        studioEngine.setFilterKnob(0.35)
        studioEngine.setPitchPct(2.0)
        studioEngine.toggleLoop()
        XCTAssertTrue(studioEngine.loop)
        studioEngine.toggleHighlightLoop()
        XCTAssertNotNil(studioEngine.loopRegion)
        studioEngine.beatJump(1.0)
        studioEngine.setBeatLoop(2.0)
        studioEngine.clearLoopRegion()
        try await Task.sleep(for: .milliseconds(80))
        studioEngine.pause()
        XCTAssertFalse(studioEngine.playing)

        // Verify cuePress behavior: when paused > 0.18s from cuePoint, updates cuePoint; when at cuePoint, holds & plays
        studioEngine.setCuePoint(0.2)
        studioEngine.seek(to: 1.0)
        studioEngine.cuePress()
        XCTAssertEqual(studioEngine.cuePoint, 1.0, accuracy: 0.05)
        XCTAssertFalse(studioEngine.playing)
        studioEngine.cuePress() // at cuePoint -> starts cue hold play
        XCTAssertTrue(studioEngine.playing)
        studioEngine.cueRelease()
        XCTAssertFalse(studioEngine.playing)
        XCTAssertEqual(studioEngine.currentTime, 1.0, accuracy: 0.05)

        studioEngine.stop()
        XCTAssertEqual(studioEngine.currentTime, 0, accuracy: 0.05)

        // 2. DJConsoleEngine real WAV dual-deck playback smoke test
        let console = DJConsoleEngine(fileCache: cache)
        defer { console.clearCache() }

        var consoleCallbackCount = 0
        console.onPlaybackStarted = { consoleCallbackCount += 1 }

        let trackA = TrackSummary(
            trackId: "trk-a",
            name: "Deck A Tone",
            filename: "deck_a.wav",
            path: wavURLA.path,
            bpm: 120.0,
            duration: 2.0,
            key: "8A",
            keyName: "A minor",
            keyShort: "Am",
            keyConfidence: 0.9,
            lufs: -12.0,
            truePeakDb: -1.0,
            meanEnergy: 0.7,
            vocalDensity: 0.1,
            beatsCount: 4,
            downbeatsCount: 1,
            drop: 2,
            sections: [SectionInfo(startBeat: 0, endBeat: 4, label: .intro, energy: 0.5)],
            highlights: [HighlightSegment(startBeat: 1, endBeat: 3, label: "buildup_to_drop", score: 0.9, energy: 0.8)]
        )
        let trackB = TrackSummary(
            trackId: "trk-b",
            name: "Deck B Tone",
            filename: "deck_b.wav",
            path: wavURLB.path,
            bpm: 126.0,
            duration: 2.0,
            key: "9A",
            keyName: "E minor",
            keyShort: "Em",
            keyConfidence: 0.9,
            lufs: -12.0,
            truePeakDb: -1.0,
            meanEnergy: 0.75,
            vocalDensity: 0.1,
            beatsCount: 4,
            downbeatsCount: 1
        )

        await console.loadTrack(.A, track: trackA, startSec: 0.0, cueSec: 0.1)
        await console.loadTrack(.B, track: trackB, startSec: 0.0, cueSec: 0.0)

        XCTAssertFalse(console.deckA.loading)
        XCTAssertFalse(console.deckB.loading)
        XCTAssertEqual(console.deckA.duration, 2.0, accuracy: 0.05)
        XCTAssertEqual(console.deckB.duration, 2.0, accuracy: 0.05)
        XCTAssertFalse(console.deckA.hotCues.isEmpty) // auto-seeded from drop/highlights/sections

        console.syncDeckToOther(.B)
        XCTAssertEqual(console.deckB.pitchPct, ((120.0 / 126.0 - 1.0) * 100.0 * 10.0).rounded() / 10.0, accuracy: 0.11)

        // Verify hot cue jump by index
        console.setHotCue(.A, index: 7, sec: 0.5, label: "TEST7")
        console.jumpToHotCue(.A, index: 7)
        XCTAssertTrue(console.deckA.playing)
        XCTAssertEqual(console.deckA.currentTime, 0.5, accuracy: 0.05)

        console.playDeck(.A)
        console.playDeck(.B)
        XCTAssertTrue(console.deckA.playing)
        XCTAssertTrue(console.deckB.playing)
        XCTAssertEqual(consoleCallbackCount, 3)

        console.setBeatLoop(.A, beats: 1.0)
        XCTAssertNotNil(console.deckA.loop)
        console.halveLoop(.A)
        XCTAssertEqual(console.deckA.loop?.beats, 0.5)
        console.doubleLoop(.A)
        XCTAssertEqual(console.deckA.loop?.beats, 1.0)
        console.clearLoop(.A)
        XCTAssertNil(console.deckA.loop)

        console.startSlipRoll(.B, beats: 0.5)
        XCTAssertEqual(console.deckB.loop?.isSlipRoll, true)
        try await Task.sleep(for: .milliseconds(50))
        console.stopSlipRoll(.B)
        XCTAssertNil(console.deckB.loop)

        console.triggerNoiseRiser(beats: 2.0)
        console.triggerSubDrop()
        console.triggerBackspin(.A)
        XCTAssertEqual(console.deckA.trickActive, .backspin)
        console.triggerVinylBrake(.B)
        XCTAssertEqual(console.deckB.trickActive, .brake)

        try await Task.sleep(for: .milliseconds(40))
        console.pauseAllDecks()
        XCTAssertFalse(console.deckA.playing)
        XCTAssertFalse(console.deckB.playing)
        XCTAssertNil(console.deckA.trickActive)
        XCTAssertNil(console.deckB.trickActive)
    }

    /// Medidor de LUFS do master da Mesa de DJ (Apple MusicUnderstanding em streaming, macOS 27+).
    func testDJConsoleMasterLoudnessMeterStreamsWhilePlaying() async throws {
        let console = DJConsoleEngine(fileCache: makeTestCache())
        defer { console.clearCache() }
        guard console.supportsLoudnessMetering else {
            throw XCTSkip("Medição de LUFS ao vivo requer macOS 27+ com MusicUnderstanding")
        }
        XCTAssertNil(console.masterLoudness.shortTermLUFS)

        let wavURL = try createTestWAV(filename: "lufs_tone.wav", durationSec: 8.0, sampleRate: 44100, freqHz: 220)
        let track = TrackSummary(
            trackId: "trk-lufs", name: "LUFS Tone", filename: "lufs_tone.wav", path: wavURL.path,
            bpm: 120.0, duration: 8.0, key: "8A", keyName: "A minor", keyShort: "Am", keyConfidence: 0.9,
            lufs: -12.0, truePeakDb: -1.0, meanEnergy: 0.7, vocalDensity: 0.0, beatsCount: 16, downbeatsCount: 4
        )
        await console.loadTrack(.A, track: track, startSec: 0.0, cueSec: 0.0)

        var usage0 = rusage()
        getrusage(RUSAGE_SELF, &usage0)
        let wall0 = CFAbsoluteTimeGetCurrent()
        console.playDeck(.A)

        // Toca 3 s (uma janela short-term inteira) e lê o último valor publicado
        try await Task.sleep(for: .seconds(3.2))
        let shortTerm = console.masterLoudness.shortTermLUFS.flatMap { $0 > -70 ? $0 : nil }
        var usage1 = rusage()
        getrusage(RUSAGE_SELF, &usage1)
        let wall = CFAbsoluteTimeGetCurrent() - wall0
        func cpuSeconds(_ u: rusage) -> Double {
            Double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + Double(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6
        }
        let cpuPct = 100.0 * (cpuSeconds(usage1) - cpuSeconds(usage0)) / max(0.001, wall)
        print(String(format: "LUFS ao vivo: short-term=%@ após %.1f s, CPU do processo %.0f%%",
                     shortTerm.map { String(format: "%.1f", $0) } ?? "nil", wall, cpuPct))
        console.pauseAllDecks()

        let value = try XCTUnwrap(shortTerm, "o medidor não publicou LUFS short-term com o deck tocando")
        XCTAssertGreaterThan(value, -40.0)
        XCTAssertLessThan(value, 3.0)
        XCTAssertNotNil(console.masterLoudness.momentaryLUFS)
    }
}

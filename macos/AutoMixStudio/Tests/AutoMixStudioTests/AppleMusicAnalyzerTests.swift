import AVFoundation
import CoreMedia
import Foundation
import XCTest
@testable import AutoMixCore

#if canImport(MusicUnderstanding)
import MusicUnderstanding
#endif

final class AppleMusicAnalyzerTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("AutoMixAppleMusicTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    /// Synthesizes a rhythmic stereo WAV (4-on-the-floor kick, offbeat hat, A-minor bass/chords).
    private func createRhythmicWAV(
        filename: String = "rhythmic_6s.wav",
        durationSec: Double = 6.0,
        bpm: Double = 120.0,
        sampleRate: Double = 44100.0,
        silent: Bool = false
    ) throws -> URL {
        let wavURL = tempDir.appendingPathComponent(filename)
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
        let frameCount = AVAudioFrameCount(sampleRate * durationSec)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount

        let beatSec = 60.0 / bpm
        if let channels = buffer.floatChannelData {
            for i in 0..<Int(frameCount) {
                let sample: Float
                if silent {
                    sample = 0
                } else {
                    let t = Double(i) / sampleRate
                    let beatPos = t.truncatingRemainder(dividingBy: beatSec) / beatSec
                    let kickEnv = exp(-beatPos * 14.0)
                    let kickFreq = 45.0 + 75.0 * exp(-beatPos * 25.0)
                    let kick = 0.55 * kickEnv * sin(2.0 * Double.pi * kickFreq * t)

                    let hatPos = (t + beatSec * 0.5).truncatingRemainder(dividingBy: beatSec) / beatSec
                    let hat = 0.08 * exp(-hatPos * 35.0) * sin(2.0 * Double.pi * 6200.0 * t)

                    // A minor chord + A2 bass (A=110/220, C=261.63, E=329.63)
                    let pad =
                        0.12 * sin(2.0 * Double.pi * 110.0 * t)
                        + 0.10 * sin(2.0 * Double.pi * 220.0 * t)
                        + 0.09 * sin(2.0 * Double.pi * 261.63 * t)
                        + 0.09 * sin(2.0 * Double.pi * 329.63 * t)

                    sample = Float(max(-0.98, min(0.98, kick + hat + pad)))
                }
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

    // MARK: - Unit Tests

    func testAll17TonicPitchClassMappings() {
        let expected: [String: Int] = [
            "c": 0,
            "cSharp": 1,
            "dFlat": 1,
            "d": 2,
            "dSharp": 3,
            "eFlat": 3,
            "e": 4,
            "f": 5,
            "fSharp": 6,
            "gFlat": 6,
            "g": 7,
            "gSharp": 8,
            "aFlat": 8,
            "a": 9,
            "aSharp": 10,
            "bFlat": 10,
            "b": 11,
        ]

        XCTAssertEqual(AppleMusicAnalyzer.tonicPitchClasses.count, 17)
        XCTAssertEqual(AppleMusicAnalyzer.tonicPitchClasses, expected)

        for (name, expectedPC) in expected {
            XCTAssertEqual(AppleMusicAnalyzer.pitchClass(forTonicName: name), expectedPC)
        }
        XCTAssertNil(AppleMusicAnalyzer.pitchClass(forTonicName: "h"))

        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            let sdkTonics: [(KeyResult.Tonic, String, Int)] = [
                (.c, "c", 0),
                (.cSharp, "cSharp", 1),
                (.dFlat, "dFlat", 1),
                (.d, "d", 2),
                (.dSharp, "dSharp", 3),
                (.eFlat, "eFlat", 3),
                (.e, "e", 4),
                (.f, "f", 5),
                (.fSharp, "fSharp", 6),
                (.gFlat, "gFlat", 6),
                (.g, "g", 7),
                (.gSharp, "gSharp", 8),
                (.aFlat, "aFlat", 8),
                (.a, "a", 9),
                (.aSharp, "aSharp", 10),
                (.bFlat, "bFlat", 10),
                (.b, "b", 11),
            ]
            XCTAssertEqual(sdkTonics.count, 17)
            for (tonic, name, pc) in sdkTonics {
                let mapped = AppleMusicAnalyzer.mapTonic(tonic)
                XCTAssertEqual(mapped.name, name)
                XCTAssertEqual(mapped.pitchClass, pc)
            }
            XCTAssertEqual(AppleMusicAnalyzer.mapMode(.major), "major")
            XCTAssertEqual(AppleMusicAnalyzer.mapMode(.minor), "minor")
        }
        #endif
    }

    func testNonFiniteSanitizationAndSafeJSONEncoding() throws {
        // Scalar finite checks
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(Double.nan))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(Double.infinity))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(-Double.infinity))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(Float.nan))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(Float.infinity))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeFinite(-Float.infinity))
        XCTAssertEqual(AppleMusicAnalyzer.sanitizeFinite(-0.0), 0.0)
        XCTAssertEqual(AppleMusicAnalyzer.sanitizeFinite(128.5), 128.5)

        // CMTime & CMTimeRange sanitization
        XCTAssertNil(AppleMusicAnalyzer.sanitizeTime(.invalid))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeTime(.indefinite))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeTime(.positiveInfinity))
        XCTAssertNil(AppleMusicAnalyzer.sanitizeTime(.negativeInfinity))
        let validTime = CMTime(seconds: 1.25, preferredTimescale: 44100)
        XCTAssertEqual(AppleMusicAnalyzer.sanitizeTime(validTime) ?? -1, 1.25, accuracy: 0.0001)

        XCTAssertNil(AppleMusicAnalyzer.sanitizeTimeRange(.invalid))
        let invertedRange = CMTimeRange(
            start: CMTime(seconds: 5.0, preferredTimescale: 600),
            duration: CMTime(seconds: -2.0, preferredTimescale: 600)
        )
        XCTAssertNil(AppleMusicAnalyzer.sanitizeTimeRange(invertedRange))
        let goodRange = CMTimeRange(
            start: CMTime(seconds: 1.0, preferredTimescale: 600),
            duration: CMTime(seconds: 3.5, preferredTimescale: 600)
        )
        let sanitizedRange = try XCTUnwrap(AppleMusicAnalyzer.sanitizeTimeRange(goodRange))
        XCTAssertEqual(sanitizedRange.start, 1.0, accuracy: 0.0001)
        XCTAssertEqual(sanitizedRange.end, 4.5, accuracy: 0.0001)

        // Full payload injected with NaN / Infinity values must sanitize cleanly and encode as valid JSON
        let dirtyPayload = AppleMusicAnalysisPayload(
            path: "/tmp/dirty.wav",
            available: true,
            rhythm: AppleRhythmPayload(
                bpm: .nan,
                beats: [0.0, .infinity, 0.5, -.infinity, .nan, 1.0],
                bars: [.nan, 0.0]
            ),
            key: AppleKeyPayload(ranges: [
                AppleKeyRangePayload(start: .nan, end: 5.0, tonic: "a", pitchClass: 9, mode: "minor"),
                AppleKeyRangePayload(start: 6.0, end: 2.0, tonic: "c", pitchClass: 0, mode: "major"),
                AppleKeyRangePayload(start: 0.0, end: 10.0, tonic: "fSharp", pitchClass: 6, mode: "minor"),
            ]),
            loudness: AppleLoudnessPayload(
                integrated: -.infinity,
                peak: .nan,
                momentary: [
                    AppleTimedValue(time: 0.1, value: -.infinity),
                    AppleTimedValue(time: .nan, value: -10.0),
                    AppleTimedValue(time: 0.2, value: -11.5),
                ],
                shortTerm: [
                    AppleTimedValue(time: 0.5, value: .infinity),
                    AppleTimedValue(time: 1.0, value: -10.2),
                ]
            ),
            pace: ApplePacePayload(ranges: [
                AppleRangedValue(start: 0.0, end: 5.0, value: .nan),
                AppleRangedValue(start: 5.0, end: 10.0, value: 42.5),
            ]),
            structure: AppleStructurePayload(
                sections: [AppleTimeRange(start: .infinity, end: 5.0), AppleTimeRange(start: 0.0, end: 8.0)],
                segments: [AppleTimeRange(start: 4.0, end: 1.0)],
                phrases: [AppleTimeRange(start: 0.0, end: 4.0)]
            ),
            instrumentActivity: AppleInstrumentActivityPayload(
                activity: [
                    "vocal": [AppleTimedValue(time: 0.0, value: .nan), AppleTimedValue(time: 0.05, value: 0.4)],
                ],
                ranges: [
                    "drum": [AppleTimeRange(start: 0.0, end: .infinity), AppleTimeRange(start: 1.0, end: 3.0)],
                ]
            )
        )

        let jsonString = try AppleMusicAnalyzer.encodeJSONString(dirtyPayload)
        XCTAssertFalse(jsonString.contains("nan"))
        XCTAssertFalse(jsonString.contains("inf"))

        let decoded = try JSONDecoder().decode(AppleMusicAnalysisPayload.self, from: Data(jsonString.utf8))
        XCTAssertEqual(decoded.schemaVersion, 1)
        XCTAssertNil(decoded.rhythm?.bpm)
        XCTAssertEqual(decoded.rhythm?.beats, [0.0, 0.5, 1.0])
        XCTAssertEqual(decoded.rhythm?.bars, [0.0])
        XCTAssertEqual(decoded.key?.ranges.count, 1)
        XCTAssertEqual(decoded.key?.ranges.first?.tonic, "fSharp")
        XCTAssertEqual(decoded.key?.ranges.first?.pitchClass, 6)
        XCTAssertNil(decoded.loudness?.integrated)
        XCTAssertNil(decoded.loudness?.peak)
        XCTAssertEqual(decoded.loudness?.momentary, [AppleTimedValue(time: 0.2, value: -11.5)])
        XCTAssertEqual(decoded.loudness?.shortTerm, [AppleTimedValue(time: 1.0, value: -10.2)])
        XCTAssertEqual(decoded.pace?.ranges, [AppleRangedValue(start: 5.0, end: 10.0, value: 42.5)])
        XCTAssertEqual(decoded.structure?.sections, [AppleTimeRange(start: 0.0, end: 8.0)])
        XCTAssertEqual(decoded.structure?.segments, [])
        XCTAssertEqual(decoded.structure?.phrases, [AppleTimeRange(start: 0.0, end: 4.0)])
        XCTAssertEqual(decoded.instrumentActivity?.activity["vocal"], [AppleTimedValue(time: 0.05, value: 0.4)])
        XCTAssertEqual(decoded.instrumentActivity?.activity["bass"], [])
        XCTAssertEqual(decoded.instrumentActivity?.ranges["drum"], [AppleTimeRange(start: 1.0, end: 3.0)])
        XCTAssertEqual(decoded.instrumentActivity?.ranges["other"], [])
    }

    func testSchemaSnakeCaseKeysAndCheckPayload() throws {
        let check = AppleMusicAnalyzer.checkPayload()
        let checkJSON = try AppleMusicAnalyzer.encodeJSONString(check)
        let checkDict = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(checkJSON.utf8)) as? [String: Any]
        )
        XCTAssertEqual(checkDict["platform"] as? String, "macOS")
        XCTAssertEqual(checkDict["framework"] as? String, "MusicUnderstanding")
        XCTAssertNotNil(checkDict["os_version"] as? String)
        XCTAssertNotNil(checkDict["available"] as? Bool)

        let payload = AppleMusicAnalysisPayload(
            path: "/Users/test/song.mp3",
            available: true,
            rhythm: AppleRhythmPayload(bpm: 128.0, beats: [0.0, 0.46875], bars: [0.0]),
            key: AppleKeyPayload(ranges: [
                AppleKeyRangePayload(start: 0.0, end: 10.0, tonic: "a", pitchClass: 9, mode: "minor"),
            ]),
            loudness: AppleLoudnessPayload(
                integrated: -8.5,
                peak: -0.3,
                momentary: [AppleTimedValue(time: 0.1, value: -9.0)],
                shortTerm: [AppleTimedValue(time: 0.1, value: -8.8)]
            ),
            pace: ApplePacePayload(ranges: [AppleRangedValue(start: 0.0, end: 10.0, value: 75.0)]),
            structure: AppleStructurePayload(
                sections: [AppleTimeRange(start: 0.0, end: 10.0)],
                segments: [AppleTimeRange(start: 0.0, end: 5.0)],
                phrases: [AppleTimeRange(start: 0.0, end: 2.5)]
            ),
            instrumentActivity: AppleInstrumentActivityPayload(
                activity: ["vocal": [AppleTimedValue(time: 0.0, value: 0.1)]],
                ranges: ["vocal": [AppleTimeRange(start: 0.0, end: 1.0)]]
            )
        )
        let json = try AppleMusicAnalyzer.encodeJSONString(payload)
        let raw = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(raw["schema_version"] as? Int, 1)
        XCTAssertEqual(raw["path"] as? String, "/Users/test/song.mp3")
        XCTAssertEqual(raw["available"] as? Bool, true)
        XCTAssertNotNil(raw["instrument_activity"] as? [String: Any])

        let keyObj = try XCTUnwrap(raw["key"] as? [String: Any])
        let keyRanges = try XCTUnwrap(keyObj["ranges"] as? [[String: Any]])
        XCTAssertEqual(keyRanges.first?["pitch_class"] as? Int, 9)

        let loudObj = try XCTUnwrap(raw["loudness"] as? [String: Any])
        XCTAssertNotNil(loudObj["short_term"] as? [[String: Any]])
    }

    func testParseAnalysisNamesValidation() throws {
        let parsed = try AppleMusicAnalyzer.parseAnalysisNames("rhythm, key, instrument_activity, LOUDNESS")
        XCTAssertEqual(parsed, Set(["rhythm", "key", "instrumentActivity", "loudness"]))

        XCTAssertThrowsError(try AppleMusicAnalyzer.parseAnalysisNames("  ,  ")) { error in
            XCTAssertEqual(error as? AppleMusicAnalyzerError, .emptyAnalysisSet)
        }

        XCTAssertThrowsError(try AppleMusicAnalyzer.parseAnalysisNames("rhythm,bogus")) { error in
            XCTAssertEqual(error as? AppleMusicAnalyzerError, .invalidAnalysisType("bogus"))
        }
    }

    func testMissingAndInvalidFileErrors() async {
        let missingURL = tempDir.appendingPathComponent("missing_file.wav")
        do {
            _ = try await AppleMusicAnalyzer.analyze(url: missingURL)
            XCTFail("Expected fileNotFound error")
        } catch let error as AppleMusicAnalyzerError {
            XCTAssertEqual(error.errorCode, "file_not_found")
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }

        if AppleMusicAnalyzer.isAvailable() {
            let corruptURL = tempDir.appendingPathComponent("corrupt.wav")
            try? Data("not audio".utf8).write(to: corruptURL)
            do {
                _ = try await AppleMusicAnalyzer.analyze(url: corruptURL)
                XCTFail("Expected invalidAsset error")
            } catch let error as AppleMusicAnalyzerError {
                XCTAssertEqual(error.errorCode, "invalid_asset")
            } catch {
                XCTFail("Unexpected error type: \(error)")
            }
        }
    }

    // MARK: - Real macOS 27 Integration Tests

    func testRealMacOS27FullAnalysisAndJSONRoundTrip() async throws {
        guard AppleMusicAnalyzer.isAvailable() else {
            throw XCTSkip("MusicUnderstanding requires macOS 27.0+")
        }

        let wavURL = try createRhythmicWAV(filename: "integration_6s.wav", durationSec: 6.0, bpm: 120.0)
        let payload = try await AppleMusicAnalyzer.analyze(url: wavURL)

        XCTAssertEqual(payload.schemaVersion, 1)
        XCTAssertEqual(payload.path, wavURL.standardizedFileURL.path)
        XCTAssertTrue(payload.available)

        // Rhythm
        let rhythm = try XCTUnwrap(payload.rhythm)
        let bpm = try XCTUnwrap(rhythm.bpm)
        XCTAssertGreaterThan(bpm, 55.0)
        XCTAssertLessThan(bpm, 250.0)
        XCTAssertGreaterThanOrEqual(rhythm.beats.count, 8)
        XCTAssertGreaterThanOrEqual(rhythm.bars.count, 1)

        // Key
        let key = try XCTUnwrap(payload.key)
        XCTAssertFalse(key.ranges.isEmpty)
        for range in key.ranges {
            XCTAssertTrue((0...11).contains(range.pitchClass))
            XCTAssertTrue(["major", "minor"].contains(range.mode))
            XCTAssertNotNil(AppleMusicAnalyzer.pitchClass(forTonicName: range.tonic))
            XCTAssertGreaterThanOrEqual(range.end, range.start)
        }

        // Loudness
        let loudness = try XCTUnwrap(payload.loudness)
        let integrated = try XCTUnwrap(loudness.integrated)
        let peak = try XCTUnwrap(loudness.peak)
        XCTAssertTrue(integrated.isFinite && integrated < 0.0 && integrated > -60.0)
        XCTAssertTrue(peak.isFinite && peak <= 1.0 && peak > -60.0)
        XCTAssertFalse(loudness.momentary.isEmpty)
        XCTAssertFalse(loudness.shortTerm.isEmpty)

        // Pace & Structure
        XCTAssertNotNil(payload.pace)
        let structure = try XCTUnwrap(payload.structure)
        XCTAssertFalse(structure.sections.isEmpty)

        // Instrument activity
        let instruments = try XCTUnwrap(payload.instrumentActivity)
        for name in AppleInstrumentActivityPayload.standardInstruments {
            XCTAssertNotNil(instruments.activity[name])
            XCTAssertNotNil(instruments.ranges[name])
            XCTAssertFalse(instruments.activity[name]?.isEmpty ?? true)
        }

        // JSON round-trip
        let jsonString = try AppleMusicAnalyzer.encodeJSONString(payload)
        let decoded = try JSONDecoder().decode(AppleMusicAnalysisPayload.self, from: Data(jsonString.utf8))
        XCTAssertEqual(decoded, payload)
    }

    func testRealMacOS27SubsetAnalysisAndSilenceSafety() async throws {
        guard AppleMusicAnalyzer.isAvailable() else {
            throw XCTSkip("MusicUnderstanding requires macOS 27.0+")
        }

        let wavURL = try createRhythmicWAV(filename: "subset_6s.wav", durationSec: 6.0, bpm: 120.0)
        let subset = try await AppleMusicAnalyzer.analyze(url: wavURL, analyses: ["rhythm", "loudness"])
        XCTAssertNotNil(subset.rhythm)
        XCTAssertNotNil(subset.loudness)
        XCTAssertNil(subset.key)
        XCTAssertNil(subset.pace)
        XCTAssertNil(subset.structure)
        XCTAssertNil(subset.instrumentActivity)

        let silentURL = try createRhythmicWAV(filename: "silent_6s.wav", durationSec: 6.0, silent: true)
        let silentPayload = try await AppleMusicAnalyzer.analyze(url: silentURL)
        // Requested analyses are always present, and non-finite loudness is sanitized to nil
        XCTAssertNotNil(silentPayload.key)
        XCTAssertNil(silentPayload.loudness?.integrated)
        XCTAssertNil(silentPayload.loudness?.peak)
        let json = try AppleMusicAnalyzer.encodeJSONString(silentPayload)
        XCTAssertFalse(json.isEmpty)
    }

    func testRealMacOS27LiveLoudnessMonitorStreamsUpdates() async throws {
        guard LiveLoudnessMonitor.isSupported else {
            throw XCTSkip("LiveLoudnessMonitor requires macOS 27.0+")
        }

        let sampleRate: Double = 44100.0
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
        let chunkFrames: AVAudioFrameCount = 4410 // 0.1s per buffer

        let monitor = LiveLoudnessMonitor(bufferCapacity: 32)
        let updateExpectation = expectation(description: "Receive live loudness update")
        updateExpectation.assertForOverFulfill = false

        final class SnapshotCollector: @unchecked Sendable {
            private let lock = NSLock()
            private var items: [LiveLoudnessSnapshot] = []

            func append(_ snapshot: LiveLoudnessSnapshot) -> Int {
                lock.lock()
                items.append(snapshot)
                let count = items.count
                lock.unlock()
                return count
            }

            func all() -> [LiveLoudnessSnapshot] {
                lock.lock()
                let copy = items
                lock.unlock()
                return copy
            }
        }

        let collector = SnapshotCollector()

        monitor.start { snapshot in
            if collector.append(snapshot) == 1 {
                updateExpectation.fulfill()
            }
        }
        XCTAssertTrue(monitor.isRunning)

        // Feed ~1.5 seconds of stereo audio (15 x 100ms buffers)
        for chunkIdx in 0..<15 {
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunkFrames)!
            buffer.frameLength = chunkFrames
            if let channels = buffer.floatChannelData {
                for i in 0..<Int(chunkFrames) {
                    let sampleIdx = chunkIdx * Int(chunkFrames) + i
                    let t = Double(sampleIdx) / sampleRate
                    let s = Float(0.35 * sin(2.0 * Double.pi * 220.0 * t))
                    channels[0][i] = s
                    channels[1][i] = s
                }
            }
            monitor.feed(buffer)
            try await Task.sleep(for: .milliseconds(25))
        }

        await fulfillment(of: [updateExpectation], timeout: 5.0)

        let snapshots = collector.all()
        XCTAssertFalse(snapshots.isEmpty)
        let latest = monitor.latestSnapshot
        XCTAssertTrue(
            latest.momentaryLUFS != nil || latest.integratedLUFS != nil || latest.peakDB != nil,
            "Expected at least one finite loudness metric in snapshot: \(latest)"
        )
        if let integrated = latest.integratedLUFS {
            XCTAssertTrue(integrated.isFinite && integrated < 0.0 && integrated > -60.0)
        }

        monitor.reset()
        XCTAssertTrue(monitor.isRunning)
        XCTAssertEqual(monitor.latestSnapshot, .empty)

        monitor.stop()
        XCTAssertFalse(monitor.isRunning)
    }
}

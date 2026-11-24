import AVFoundation
import CoreMedia
import Foundation
import os.lock

#if canImport(MusicUnderstanding)
import MusicUnderstanding
#endif

// MARK: - Error Types

public enum AppleMusicAnalyzerError: Error, LocalizedError, Equatable, Sendable {
    case unavailable(reason: String)
    case fileNotFound(path: String)
    case invalidAnalysisType(String)
    case emptyAnalysisSet
    case invalidAsset(path: String)
    case hasProtectedContent(path: String)
    case sessionInProgress
    case internalError(String)
    case encodingFailed(String)
    case unknown(String)

    public var errorCode: String {
        switch self {
        case .unavailable:
            return "unavailable"
        case .fileNotFound:
            return "file_not_found"
        case .invalidAnalysisType:
            return "invalid_analysis_type"
        case .emptyAnalysisSet:
            return "empty_analysis_set"
        case .invalidAsset:
            return "invalid_asset"
        case .hasProtectedContent:
            return "has_protected_content"
        case .sessionInProgress:
            return "session_in_progress"
        case .internalError:
            return "internal_error"
        case .encodingFailed:
            return "encoding_failed"
        case .unknown:
            return "analysis_failed"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .unavailable(let reason):
            return "Apple MusicUnderstanding is unavailable: \(reason)"
        case .fileNotFound(let path):
            return "Audio file not found: \(path)"
        case .invalidAnalysisType(let name):
            return "Unknown analysis type '\(name)'. Supported: rhythm, key, loudness, pace, structure, instrumentActivity."
        case .emptyAnalysisSet:
            return "At least one analysis type must be requested."
        case .invalidAsset(let path):
            return "Invalid or unsupported audio asset: \(path)"
        case .hasProtectedContent(let path):
            return "Audio asset contains DRM-protected content: \(path)"
        case .sessionInProgress:
            return "A MusicUnderstanding analysis session is already in progress."
        case .internalError(let detail):
            return "MusicUnderstanding internal error: \(detail)"
        case .encodingFailed(let detail):
            return "Failed to encode analysis payload as JSON: \(detail)"
        case .unknown(let detail):
            return detail
        }
    }
}

// MARK: - Codable & Sendable DTOs

public struct AppleAnalyzerCheckPayload: Codable, Sendable, Equatable {
    public let available: Bool
    public let platform: String
    public let osVersion: String
    public let framework: String

    public init(
        available: Bool,
        platform: String = "macOS",
        osVersion: String,
        framework: String = "MusicUnderstanding"
    ) {
        self.available = available
        self.platform = platform
        self.osVersion = osVersion
        self.framework = framework
    }

    private enum CodingKeys: String, CodingKey {
        case available
        case platform
        case osVersion = "os_version"
        case framework
    }
}

public struct AppleAnalyzerErrorPayload: Codable, Sendable, Equatable {
    public let error: String
    public let code: String

    public init(error: String, code: String) {
        self.error = error
        self.code = code
    }
}

public struct AppleAnalyzerBatchErrorPayload: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let path: String
    public let available: Bool
    public let error: String
    public let code: String

    public init(
        schemaVersion: Int = AppleMusicAnalysisPayload.currentSchemaVersion,
        path: String,
        available: Bool,
        error: String,
        code: String
    ) {
        self.schemaVersion = schemaVersion
        self.path = path
        self.available = available
        self.error = error
        self.code = code
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case path
        case available
        case error
        case code
    }
}

public struct AppleTimeRange: Codable, Sendable, Equatable {
    public let start: Double
    public let end: Double

    public init(start: Double, end: Double) {
        self.start = start
        self.end = end
    }
}

public struct AppleTimedValue: Codable, Sendable, Equatable {
    public let time: Double
    public let value: Double

    public init(time: Double, value: Double) {
        self.time = time
        self.value = value
    }
}

public struct AppleRangedValue: Codable, Sendable, Equatable {
    public let start: Double
    public let end: Double
    public let value: Double

    public init(start: Double, end: Double, value: Double) {
        self.start = start
        self.end = end
        self.value = value
    }
}

public struct AppleRhythmPayload: Codable, Sendable, Equatable {
    public let bpm: Double?
    public let beats: [Double]
    public let bars: [Double]

    public init(bpm: Double?, beats: [Double], bars: [Double]) {
        self.bpm = AppleMusicAnalyzer.sanitizeFinite(bpm)
        self.beats = beats.compactMap { AppleMusicAnalyzer.sanitizeFinite($0) }
        self.bars = bars.compactMap { AppleMusicAnalyzer.sanitizeFinite($0) }
    }

    private enum CodingKeys: String, CodingKey {
        case bpm
        case beats
        case bars
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(AppleMusicAnalyzer.sanitizeFinite(bpm), forKey: .bpm)
        try container.encode(beats.compactMap { AppleMusicAnalyzer.sanitizeFinite($0) }, forKey: .beats)
        try container.encode(bars.compactMap { AppleMusicAnalyzer.sanitizeFinite($0) }, forKey: .bars)
    }
}

public struct AppleKeyRangePayload: Codable, Sendable, Equatable {
    public let start: Double
    public let end: Double
    public let tonic: String
    public let pitchClass: Int
    public let mode: String

    public init(start: Double, end: Double, tonic: String, pitchClass: Int, mode: String) {
        self.start = start
        self.end = end
        self.tonic = tonic
        self.pitchClass = pitchClass
        self.mode = mode
    }

    private enum CodingKeys: String, CodingKey {
        case start
        case end
        case tonic
        case pitchClass = "pitch_class"
        case mode
    }
}

public struct AppleKeyPayload: Codable, Sendable, Equatable {
    public let ranges: [AppleKeyRangePayload]

    public init(ranges: [AppleKeyRangePayload]) {
        self.ranges = ranges.filter { $0.start.isFinite && $0.end.isFinite && $0.end >= $0.start }
    }
}

public struct AppleLoudnessPayload: Codable, Sendable, Equatable {
    public let integrated: Double?
    public let peak: Double?
    public let momentary: [AppleTimedValue]
    public let shortTerm: [AppleTimedValue]

    public init(
        integrated: Double?,
        peak: Double?,
        momentary: [AppleTimedValue],
        shortTerm: [AppleTimedValue]
    ) {
        self.integrated = AppleMusicAnalyzer.sanitizeFinite(integrated)
        self.peak = AppleMusicAnalyzer.sanitizeFinite(peak)
        self.momentary = momentary.filter { $0.time.isFinite && $0.value.isFinite }
        self.shortTerm = shortTerm.filter { $0.time.isFinite && $0.value.isFinite }
    }

    private enum CodingKeys: String, CodingKey {
        case integrated
        case peak
        case momentary
        case shortTerm = "short_term"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(AppleMusicAnalyzer.sanitizeFinite(integrated), forKey: .integrated)
        try container.encode(AppleMusicAnalyzer.sanitizeFinite(peak), forKey: .peak)
        try container.encode(momentary.filter { $0.time.isFinite && $0.value.isFinite }, forKey: .momentary)
        try container.encode(shortTerm.filter { $0.time.isFinite && $0.value.isFinite }, forKey: .shortTerm)
    }
}

public struct ApplePacePayload: Codable, Sendable, Equatable {
    public let ranges: [AppleRangedValue]

    public init(ranges: [AppleRangedValue]) {
        self.ranges = ranges.filter {
            $0.start.isFinite && $0.end.isFinite && $0.value.isFinite && $0.end >= $0.start
        }
    }
}

public struct AppleStructurePayload: Codable, Sendable, Equatable {
    public let sections: [AppleTimeRange]
    public let segments: [AppleTimeRange]
    public let phrases: [AppleTimeRange]

    public init(
        sections: [AppleTimeRange],
        segments: [AppleTimeRange],
        phrases: [AppleTimeRange]
    ) {
        self.sections = sections.filter { $0.start.isFinite && $0.end.isFinite && $0.end >= $0.start }
        self.segments = segments.filter { $0.start.isFinite && $0.end.isFinite && $0.end >= $0.start }
        self.phrases = phrases.filter { $0.start.isFinite && $0.end.isFinite && $0.end >= $0.start }
    }
}

public struct AppleInstrumentActivityPayload: Codable, Sendable, Equatable {
    public static let standardInstruments: [String] = ["vocal", "drum", "bass", "other"]

    public let activity: [String: [AppleTimedValue]]
    public let ranges: [String: [AppleTimeRange]]

    public init(
        activity: [String: [AppleTimedValue]],
        ranges: [String: [AppleTimeRange]]
    ) {
        var sanitizedActivity: [String: [AppleTimedValue]] = [:]
        var sanitizedRanges: [String: [AppleTimeRange]] = [:]
        for name in Self.standardInstruments {
            sanitizedActivity[name] = []
            sanitizedRanges[name] = []
        }
        for (key, values) in activity {
            sanitizedActivity[key] = values.filter { $0.time.isFinite && $0.value.isFinite }
        }
        for (key, values) in ranges {
            sanitizedRanges[key] = values.filter { $0.start.isFinite && $0.end.isFinite && $0.end >= $0.start }
        }
        self.activity = sanitizedActivity
        self.ranges = sanitizedRanges
    }
}

public struct AppleMusicAnalysisPayload: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let path: String
    public let available: Bool
    public let rhythm: AppleRhythmPayload?
    public let key: AppleKeyPayload?
    public let loudness: AppleLoudnessPayload?
    public let pace: ApplePacePayload?
    public let structure: AppleStructurePayload?
    public let instrumentActivity: AppleInstrumentActivityPayload?

    public init(
        schemaVersion: Int = AppleMusicAnalysisPayload.currentSchemaVersion,
        path: String,
        available: Bool,
        rhythm: AppleRhythmPayload? = nil,
        key: AppleKeyPayload? = nil,
        loudness: AppleLoudnessPayload? = nil,
        pace: ApplePacePayload? = nil,
        structure: AppleStructurePayload? = nil,
        instrumentActivity: AppleInstrumentActivityPayload? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.path = path
        self.available = available
        self.rhythm = rhythm
        self.key = key
        self.loudness = loudness
        self.pace = pace
        self.structure = structure
        self.instrumentActivity = instrumentActivity
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case path
        case available
        case rhythm
        case key
        case loudness
        case pace
        case structure
        case instrumentActivity = "instrument_activity"
    }
}

// MARK: - Live Loudness Snapshot & Monitor

public struct LiveLoudnessSnapshot: Codable, Sendable, Equatable {
    public let momentaryLUFS: Double?
    public let shortTermLUFS: Double?
    public let integratedLUFS: Double?
    public let peakDB: Double?
    public let timestampSec: Double?

    public static let empty = LiveLoudnessSnapshot(
        momentaryLUFS: nil,
        shortTermLUFS: nil,
        integratedLUFS: nil,
        peakDB: nil,
        timestampSec: nil
    )

    public init(
        momentaryLUFS: Double?,
        shortTermLUFS: Double?,
        integratedLUFS: Double?,
        peakDB: Double?,
        timestampSec: Double?
    ) {
        self.momentaryLUFS = AppleMusicAnalyzer.sanitizeFinite(momentaryLUFS)
        self.shortTermLUFS = AppleMusicAnalyzer.sanitizeFinite(shortTermLUFS)
        self.integratedLUFS = AppleMusicAnalyzer.sanitizeFinite(integratedLUFS)
        self.peakDB = AppleMusicAnalyzer.sanitizeFinite(peakDB)
        self.timestampSec = AppleMusicAnalyzer.sanitizeFinite(timestampSec)
    }

    private enum CodingKeys: String, CodingKey {
        case momentaryLUFS = "momentary_lufs"
        case shortTermLUFS = "short_term_lufs"
        case integratedLUFS = "integrated_lufs"
        case peakDB = "peak_db"
        case timestampSec = "timestamp_sec"
    }
}

/// Reusable live loudness monitor backed by `MusicUnderstandingSession(audioProvider:)` on macOS 27+.
/// Safe no-op when built against older SDKs or running on macOS < 27.
public final class LiveLoudnessMonitor: @unchecked Sendable {
    private let lockPtr: UnsafeMutablePointer<os_unfair_lock_s>
    private let bufferCapacity: Int
    private var _snapshot: LiveLoudnessSnapshot = .empty
    private var _running: Bool = false
    private var _onUpdate: (@Sendable (LiveLoudnessSnapshot) -> Void)?
    private var _sessionStorage: Any?
    private var _continuationStorage: Any?
    private var _consumerTask: Task<Void, Never>?
    private var _analysisTask: Task<Void, Never>?

    public static var isSupported: Bool {
        AppleMusicAnalyzer.isAvailable()
    }

    public init(bufferCapacity: Int = 16) {
        self.bufferCapacity = max(2, bufferCapacity)
        self.lockPtr = UnsafeMutablePointer<os_unfair_lock_s>.allocate(capacity: 1)
        self.lockPtr.initialize(to: os_unfair_lock_s())
    }

    deinit {
        stop()
        lockPtr.deinitialize(count: 1)
        lockPtr.deallocate()
    }

    public var latestSnapshot: LiveLoudnessSnapshot {
        os_unfair_lock_lock(lockPtr)
        let value = _snapshot
        os_unfair_lock_unlock(lockPtr)
        return value
    }

    public var isRunning: Bool {
        os_unfair_lock_lock(lockPtr)
        let running = _running
        os_unfair_lock_unlock(lockPtr)
        return running
    }

    public func start(onUpdate: (@Sendable (LiveLoudnessSnapshot) -> Void)? = nil) {
        stop()

        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            startMacOS27(onUpdate: onUpdate)
            return
        }
        #endif

        os_unfair_lock_lock(lockPtr)
        _onUpdate = onUpdate
        _running = false
        os_unfair_lock_unlock(lockPtr)
    }

    public func reset() {
        os_unfair_lock_lock(lockPtr)
        let callback = _onUpdate
        let wasRunning = _running
        _snapshot = .empty
        os_unfair_lock_unlock(lockPtr)

        if wasRunning {
            start(onUpdate: callback)
        }
    }

    public func stop() {
        os_unfair_lock_lock(lockPtr)
        let consumerTask = _consumerTask
        let analysisTask = _analysisTask
        let continuationAny = _continuationStorage
        let sessionAny = _sessionStorage
        _consumerTask = nil
        _analysisTask = nil
        _continuationStorage = nil
        _sessionStorage = nil
        _running = false
        os_unfair_lock_unlock(lockPtr)

        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            if let continuation = continuationAny as? AsyncStream<AVReadOnlyAudioPCMBuffer>.Continuation {
                continuation.finish()
            }
            if let session = sessionAny as? MusicUnderstandingSession {
                Task {
                    await session.cancel()
                }
            }
        }
        #else
        _ = continuationAny
        _ = sessionAny
        #endif

        consumerTask?.cancel()
        analysisTask?.cancel()
    }

    /// Thread-safe ingestion from an existing `AVAudioNode.installTap` callback (e.g. `DJConsoleEngine`).
    /// Copies the PCM buffer into an immutable `AVReadOnlyAudioPCMBuffer` before yielding.
    public func feed(_ buffer: AVAudioPCMBuffer) {
        guard buffer.frameLength > 0 else { return }
        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            let readOnly = AVReadOnlyAudioPCMBuffer(copying: buffer)
            feed(readOnly)
        }
        #endif
    }

    #if canImport(MusicUnderstanding)
    /// Zero-copy ingestion for macOS 27+ `AVAudioNode.installAudioTap`.
    @available(macOS 27.0, *)
    public func feed(_ buffer: AVReadOnlyAudioPCMBuffer) {
        guard buffer.frameLength > 0 else { return }
        os_unfair_lock_lock(lockPtr)
        let continuation = _continuationStorage as? AsyncStream<AVReadOnlyAudioPCMBuffer>.Continuation
        let running = _running
        os_unfair_lock_unlock(lockPtr)

        guard running, let continuation else { return }
        _ = continuation.yield(buffer)
    }

    @available(macOS 27.0, *)
    private func startMacOS27(onUpdate: (@Sendable (LiveLoudnessSnapshot) -> Void)?) {
        var capturedContinuation: AsyncStream<AVReadOnlyAudioPCMBuffer>.Continuation?
        let stream = AsyncStream<AVReadOnlyAudioPCMBuffer>(
            bufferingPolicy: .bufferingNewest(bufferCapacity)
        ) { continuation in
            capturedContinuation = continuation
        }

        let session = MusicUnderstandingSession(audioProvider: stream)
        let loudnessResults = session.loudnessResults

        os_unfair_lock_lock(lockPtr)
        _onUpdate = onUpdate
        _snapshot = .empty
        _sessionStorage = session
        _continuationStorage = capturedContinuation
        _running = true
        os_unfair_lock_unlock(lockPtr)

        let consumerTask = Task { [weak self] in
            do {
                for try await result in loudnessResults {
                    guard !Task.isCancelled else { break }
                    let snapshot = AppleMusicAnalyzer.makeLiveLoudnessSnapshot(from: result)
                    self?.publish(snapshot)
                }
            } catch {
                // Stream terminated or cancelled cleanly.
            }
        }

        let analysisTask = Task {
            do {
                _ = try await session.analyze(for: [.loudness])
            } catch {
                // Session cancelled or ended cleanly when audio stream finished.
            }
        }

        os_unfair_lock_lock(lockPtr)
        _consumerTask = consumerTask
        _analysisTask = analysisTask
        os_unfair_lock_unlock(lockPtr)
    }
    #endif

    private func publish(_ snapshot: LiveLoudnessSnapshot) {
        os_unfair_lock_lock(lockPtr)
        _snapshot = snapshot
        let callback = _onUpdate
        os_unfair_lock_unlock(lockPtr)
        callback?(snapshot)
    }
}

// MARK: - AppleMusicAnalyzer

public enum AppleMusicAnalyzer {
    public static let supportedAnalysisNames: [String] = [
        "rhythm",
        "key",
        "loudness",
        "pace",
        "structure",
        "instrumentActivity",
    ]

    /// Canonical mapping of all 17 `KeyResult.Tonic` spellings to pitch class 0..11.
    public static let tonicPitchClasses: [String: Int] = [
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

    public static func pitchClass(forTonicName name: String) -> Int? {
        tonicPitchClasses[name]
    }

    public static func osVersionString() -> String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }

    public static func isAvailable() -> Bool {
        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            return true
        }
        #endif
        return false
    }

    public static func checkPayload() -> AppleAnalyzerCheckPayload {
        AppleAnalyzerCheckPayload(
            available: isAvailable(),
            platform: "macOS",
            osVersion: osVersionString(),
            framework: "MusicUnderstanding"
        )
    }

    // MARK: Sanitization

    public static func sanitizeFinite(_ value: Double?) -> Double? {
        guard let value, value.isFinite else { return nil }
        return value == 0 ? 0.0 : value
    }

    public static func sanitizeFinite(_ value: Float?) -> Double? {
        guard let value, value.isFinite else { return nil }
        let d = Double(value)
        guard d.isFinite else { return nil }
        return d == 0 ? 0.0 : d
    }

    public static func sanitizeTime(_ time: CMTime) -> Double? {
        guard time.isValid, !time.isIndefinite, time.isNumeric else { return nil }
        let seconds = CMTimeGetSeconds(time)
        return sanitizeFinite(seconds)
    }

    public static func sanitizeTimeRange(_ range: CMTimeRange) -> AppleTimeRange? {
        guard range.isValid, !range.isIndefinite else { return nil }
        guard let start = sanitizeTime(range.start),
              let end = sanitizeTime(CMTimeRangeGetEnd(range)),
              end >= start
        else {
            return nil
        }
        return AppleTimeRange(start: start, end: end)
    }

    // MARK: JSON Encoding Helpers

    public static func makeJSONEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }

    public static func encodeJSONString<T: Encodable>(_ value: T) throws -> String {
        do {
            let data = try makeJSONEncoder().encode(value)
            guard let text = String(data: data, encoding: .utf8) else {
                throw AppleMusicAnalyzerError.encodingFailed("UTF-8 conversion failed")
            }
            return text
        } catch let error as AppleMusicAnalyzerError {
            throw error
        } catch {
            throw AppleMusicAnalyzerError.encodingFailed(error.localizedDescription)
        }
    }

    // MARK: Validation Helpers

    public static func parseAnalysisNames(_ csv: String) throws -> Set<String> {
        let rawTokens = csv
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !rawTokens.isEmpty else {
            throw AppleMusicAnalyzerError.emptyAnalysisSet
        }
        var normalized: Set<String> = []
        for token in rawTokens {
            switch token.lowercased() {
            case "rhythm":
                normalized.insert("rhythm")
            case "key":
                normalized.insert("key")
            case "loudness":
                normalized.insert("loudness")
            case "pace":
                normalized.insert("pace")
            case "structure":
                normalized.insert("structure")
            case "instrumentactivity", "instrument_activity":
                normalized.insert("instrumentActivity")
            default:
                throw AppleMusicAnalyzerError.invalidAnalysisType(token)
            }
        }
        return normalized
    }

    // MARK: Main Analysis Entry Point

    public static func analyze(
        url: URL,
        analyses: Set<String>? = nil
    ) async throws -> AppleMusicAnalysisPayload {
        let standardizedPath = url.standardizedFileURL.path

        if url.isFileURL && !FileManager.default.fileExists(atPath: standardizedPath) {
            throw AppleMusicAnalyzerError.fileNotFound(path: standardizedPath)
        }

        if let analyses {
            if analyses.isEmpty {
                throw AppleMusicAnalyzerError.emptyAnalysisSet
            }
            for item in analyses {
                _ = try parseAnalysisNames(item)
            }
        }

        #if canImport(MusicUnderstanding)
        if #available(macOS 27.0, *) {
            return try await analyzeMacOS27(url: url, standardizedPath: standardizedPath, analyses: analyses)
        }
        throw AppleMusicAnalyzerError.unavailable(reason: "Requires macOS 27.0 or newer (current: \(osVersionString())).")
        #else
        throw AppleMusicAnalyzerError.unavailable(reason: "Built without MusicUnderstanding.framework in SDK.")
        #endif
    }

    // MARK: macOS 27+ Implementation

    #if canImport(MusicUnderstanding)
    @available(macOS 27.0, *)
    internal static func mapTonic(_ tonic: KeyResult.Tonic) -> (name: String, pitchClass: Int) {
        switch tonic {
        case .c: return ("c", 0)
        case .cSharp: return ("cSharp", 1)
        case .dFlat: return ("dFlat", 1)
        case .d: return ("d", 2)
        case .dSharp: return ("dSharp", 3)
        case .eFlat: return ("eFlat", 3)
        case .e: return ("e", 4)
        case .f: return ("f", 5)
        case .fSharp: return ("fSharp", 6)
        case .gFlat: return ("gFlat", 6)
        case .g: return ("g", 7)
        case .gSharp: return ("gSharp", 8)
        case .aFlat: return ("aFlat", 8)
        case .a: return ("a", 9)
        case .aSharp: return ("aSharp", 10)
        case .bFlat: return ("bFlat", 10)
        case .b: return ("b", 11)
        }
    }

    @available(macOS 27.0, *)
    internal static func mapMode(_ mode: KeyResult.Mode) -> String {
        switch mode {
        case .major: return "major"
        case .minor: return "minor"
        @unknown default: return mode.rawValue.lowercased()
        }
    }

    @available(macOS 27.0, *)
    internal static func mapInstrumentName(_ instrument: InstrumentActivityResult.Instrument) -> String {
        if instrument == .vocal { return "vocal" }
        if instrument == .drum { return "drum" }
        if instrument == .bass { return "bass" }
        if instrument == .other { return "other" }
        return instrument.rawValue.lowercased()
    }

    @available(macOS 27.0, *)
    internal static func mapAnalysisTypes(_ analyses: Set<String>) throws -> Set<AnalysisType> {
        guard !analyses.isEmpty else {
            throw AppleMusicAnalyzerError.emptyAnalysisSet
        }
        var result: Set<AnalysisType> = []
        for raw in analyses {
            switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "rhythm":
                result.insert(.rhythm)
            case "key":
                result.insert(.key)
            case "loudness":
                result.insert(.loudness)
            case "pace":
                result.insert(.pace)
            case "structure":
                result.insert(.structure)
            case "instrumentactivity", "instrument_activity":
                result.insert(.instrumentActivity)
            default:
                throw AppleMusicAnalyzerError.invalidAnalysisType(raw)
            }
        }
        guard !result.isEmpty else {
            throw AppleMusicAnalyzerError.emptyAnalysisSet
        }
        return result
    }

    @available(macOS 27.0, *)
    internal static func makeLiveLoudnessSnapshot(from result: LoudnessResult) -> LiveLoudnessSnapshot {
        let lastMomentary = result.momentary.last
        let lastShortTerm = result.shortTerm.last
        let timestamp = lastMomentary.flatMap { sanitizeTime($0.time) }
            ?? lastShortTerm.flatMap { sanitizeTime($0.time) }
            ?? sanitizeTime(result.integrated.time)
        return LiveLoudnessSnapshot(
            momentaryLUFS: lastMomentary.flatMap { sanitizeFinite($0.value) },
            shortTermLUFS: lastShortTerm.flatMap { sanitizeFinite($0.value) },
            integratedLUFS: sanitizeFinite(result.integrated.value),
            peakDB: sanitizeFinite(result.peak.value),
            timestampSec: timestamp
        )
    }

    @available(macOS 27.0, *)
    private static func mapError(_ error: Error, path: String) -> AppleMusicAnalyzerError {
        if let analyzerError = error as? AppleMusicAnalyzerError {
            return analyzerError
        }
        if let muError = error as? MusicUnderstandingError {
            switch muError {
            case .sessionInProgress:
                return .sessionInProgress
            case .emptyAnalysisSet:
                return .emptyAnalysisSet
            case .invalidAsset:
                return .invalidAsset(path: path)
            case .hasProtectedContent:
                return .hasProtectedContent(path: path)
            case .internalError:
                return .internalError("MusicUnderstanding reported an internal error for \(path)")
            @unknown default:
                return .unknown(String(describing: muError))
            }
        }
        return .unknown(error.localizedDescription)
    }

    @available(macOS 27.0, *)
    private static func analyzeMacOS27(
        url: URL,
        standardizedPath: String,
        analyses: Set<String>?
    ) async throws -> AppleMusicAnalysisPayload {
        let requestedTypes: Set<AnalysisType>?
        if let analyses {
            requestedTypes = try mapAnalysisTypes(analyses)
        } else {
            requestedTypes = nil
        }

        let asset = AVURLAsset(url: url)

        do {
            let session = try await MusicUnderstandingSession(asset: asset)
            let result: MusicUnderstandingSession.SessionResult
            if let requestedTypes {
                result = try await session.analyze(for: requestedTypes)
            } else {
                result = try await session.analyze()
            }
            return convertResult(result, path: standardizedPath, requestedTypes: requestedTypes)
        } catch {
            throw mapError(error, path: standardizedPath)
        }
    }

    @available(macOS 27.0, *)
    private static func convertResult(
        _ result: MusicUnderstandingSession.SessionResult,
        path: String,
        requestedTypes: Set<AnalysisType>?
    ) -> AppleMusicAnalysisPayload {
        let shouldInclude: (AnalysisType) -> Bool = { type in
            guard let requestedTypes else { return true }
            return requestedTypes.contains(type)
        }

        let rhythmPayload: AppleRhythmPayload?
        if let rhythm = result.rhythm {
            rhythmPayload = AppleRhythmPayload(
                bpm: sanitizeFinite(rhythm.beatsPerMinute),
                beats: rhythm.beats.compactMap { sanitizeTime($0) },
                bars: rhythm.bars.compactMap { sanitizeTime($0) }
            )
        } else if shouldInclude(.rhythm) {
            rhythmPayload = AppleRhythmPayload(bpm: nil, beats: [], bars: [])
        } else {
            rhythmPayload = nil
        }

        let keyPayload: AppleKeyPayload?
        if let keyResult = result.key {
            let ranges: [AppleKeyRangePayload] = keyResult.ranges.compactMap { entry in
                guard let range = sanitizeTimeRange(entry.range) else { return nil }
                let mappedTonic = mapTonic(entry.value.tonic)
                let mappedMode = mapMode(entry.value.mode)
                return AppleKeyRangePayload(
                    start: range.start,
                    end: range.end,
                    tonic: mappedTonic.name,
                    pitchClass: mappedTonic.pitchClass,
                    mode: mappedMode
                )
            }
            keyPayload = AppleKeyPayload(ranges: ranges)
        } else if shouldInclude(.key) {
            keyPayload = AppleKeyPayload(ranges: [])
        } else {
            keyPayload = nil
        }

        let loudnessPayload: AppleLoudnessPayload?
        if let loudness = result.loudness {
            let momentary: [AppleTimedValue] = loudness.momentary.compactMap { item in
                guard let t = sanitizeTime(item.time), let v = sanitizeFinite(item.value) else {
                    return nil
                }
                return AppleTimedValue(time: t, value: v)
            }
            let shortTerm: [AppleTimedValue] = loudness.shortTerm.compactMap { item in
                guard let t = sanitizeTime(item.time), let v = sanitizeFinite(item.value) else {
                    return nil
                }
                return AppleTimedValue(time: t, value: v)
            }
            loudnessPayload = AppleLoudnessPayload(
                integrated: sanitizeFinite(loudness.integrated.value),
                peak: sanitizeFinite(loudness.peak.value),
                momentary: momentary,
                shortTerm: shortTerm
            )
        } else if shouldInclude(.loudness) {
            loudnessPayload = AppleLoudnessPayload(integrated: nil, peak: nil, momentary: [], shortTerm: [])
        } else {
            loudnessPayload = nil
        }

        let pacePayload: ApplePacePayload?
        if let pace = result.pace {
            let ranges: [AppleRangedValue] = pace.ranges.compactMap { entry in
                guard let range = sanitizeTimeRange(entry.range),
                      let value = sanitizeFinite(entry.value)
                else {
                    return nil
                }
                return AppleRangedValue(start: range.start, end: range.end, value: value)
            }
            pacePayload = ApplePacePayload(ranges: ranges)
        } else if shouldInclude(.pace) {
            pacePayload = ApplePacePayload(ranges: [])
        } else {
            pacePayload = nil
        }

        let structurePayload: AppleStructurePayload?
        if let structure = result.structure {
            structurePayload = AppleStructurePayload(
                sections: structure.sections.compactMap { sanitizeTimeRange($0) },
                segments: structure.segments.compactMap { sanitizeTimeRange($0) },
                phrases: structure.phrases.compactMap { sanitizeTimeRange($0) }
            )
        } else if shouldInclude(.structure) {
            structurePayload = AppleStructurePayload(sections: [], segments: [], phrases: [])
        } else {
            structurePayload = nil
        }

        let instrumentPayload: AppleInstrumentActivityPayload?
        if let activityResult = result.instrumentActivity {
            var activityMap: [String: [AppleTimedValue]] = [:]
            var rangesMap: [String: [AppleTimeRange]] = [:]

            for name in AppleInstrumentActivityPayload.standardInstruments {
                activityMap[name] = []
                rangesMap[name] = []
            }

            for (instrument, entries) in activityResult.activity {
                let key = mapInstrumentName(instrument)
                activityMap[key] = entries.compactMap { item in
                    guard let t = sanitizeTime(item.time), let v = sanitizeFinite(item.value) else {
                        return nil
                    }
                    return AppleTimedValue(time: t, value: v)
                }
            }

            for (instrument, timeRanges) in activityResult.ranges {
                let key = mapInstrumentName(instrument)
                rangesMap[key] = timeRanges.compactMap { sanitizeTimeRange($0) }
            }

            instrumentPayload = AppleInstrumentActivityPayload(activity: activityMap, ranges: rangesMap)
        } else if shouldInclude(.instrumentActivity) {
            instrumentPayload = AppleInstrumentActivityPayload(activity: [:], ranges: [:])
        } else {
            instrumentPayload = nil
        }

        return AppleMusicAnalysisPayload(
            schemaVersion: AppleMusicAnalysisPayload.currentSchemaVersion,
            path: path,
            available: true,
            rhythm: rhythmPayload,
            key: keyPayload,
            loudness: loudnessPayload,
            pace: pacePayload,
            structure: structurePayload,
            instrumentActivity: instrumentPayload
        )
    }
    #endif
}

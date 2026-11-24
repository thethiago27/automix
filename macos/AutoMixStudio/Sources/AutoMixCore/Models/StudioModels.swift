import Foundation

// MARK: - Navegação & Seleção

public enum StudioTab: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case library
    case mix
    case export
    case console
    case camelot
    case fxlab
    case trainer
    case yaml

    public var id: String { rawValue }

    public var isPrimaryStep: Bool {
        switch self {
        case .library, .mix, .export:
            return true
        case .console, .camelot, .fxlab, .trainer, .yaml:
            return false
        }
    }

    public static func from(rawOrLegacy value: String?) -> StudioTab? {
        guard let value else { return nil }
        if let direct = StudioTab(rawValue: value) {
            return direct
        }
        switch value {
        case "studio", "transitions":
            return .mix
        default:
            return nil
        }
    }
}

public enum MixSelection: Codable, Hashable, Sendable {
    case track(index: Int)
    case transition(index: Int)

    private enum CodingKeys: String, CodingKey {
        case kind
        case index
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try container.decodeIfPresent(String.self, forKey: .kind) ?? "transition"
        let index = try container.decodeIfPresent(Int.self, forKey: .index) ?? 0
        switch kind {
        case "track":
            self = .track(index: index)
        default:
            self = .transition(index: index)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .track(let index):
            try container.encode("track", forKey: .kind)
            try container.encode(index, forKey: .index)
        case .transition(let index):
            try container.encode("transition", forKey: .kind)
            try container.encode(index, forKey: .index)
        }
    }

    public var index: Int {
        switch self {
        case .track(let index), .transition(let index):
            return index
        }
    }

    public var isTrack: Bool {
        if case .track = self { return true }
        return false
    }

    public var isTransition: Bool {
        if case .transition = self { return true }
        return false
    }
}

// MARK: - Domínio Musical & Efeitos

public enum EnergyArc: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case warmup_peak_cooldown
    case ascending
    case club_peak
    case chill
    case keep_order

    public var id: String { rawValue }
}

public enum MixMode: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case full
    case club
    case quick_mix
    case festival

    public var id: String { rawValue }
}

public enum CreativityLevel: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case subtle
    case club
    case festival

    public var id: String { rawValue }
}

public enum LoopMode: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case `repeat` = "repeat"
    case ramp_hpf
    case ramp_lpf
    case roll_halving
    case echo_fade

    public var id: String { rawValue }
}

public enum LoopRole: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case solo_hook
    case buildup_roll
    case loop_out
    case loop_in

    public var id: String { rawValue }
}

public enum TransitionStyle: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case bass_swap
    case eq_blend
    case filter_sweep
    case echo_out
    case stem_vocal_bridge
    case drop_swap
    case vinyl_brake_cut
    case loop_out_blend
    case backspin_cut
    case riser_drop_swap

    public var id: String { rawValue }
}

public enum EffectKind: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case filter_sweep
    case echo_out
    case reverb_wash
    case beat_repeat
    case vinyl_brake
    case flanger
    case eq_kill
    case backspin
    case trans_gate
    case phaser
    case noise_riser
    case spiral_echo
    case bitcrush
    case slip_roll
    case sub_drop

    public var id: String { rawValue }
}

public enum RampCurve: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case constant
    case linear
    case s_curve

    public var id: String { rawValue }
}

public enum StemMode: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case none
    case vocal_duck_a
    case vocal_bridge_a
    case drum_swap
    case vocal_mashup_a

    public var id: String { rawValue }
}

public enum SectionLabel: String, Codable, CaseIterable, Hashable, Sendable {
    case intro
    case verse
    case buildup
    case drop
    case breakdown
    case outro
}

public enum LoopCandidateKind: String, Codable, CaseIterable, Hashable, Sendable {
    case instrumental_groove
    case vocal_hook
    case buildup_groove
}

public struct SectionInfo: Codable, Hashable, Sendable {
    public var startBeat: Int
    public var endBeat: Int
    public var label: SectionLabel
    public var energy: Double

    private enum CodingKeys: String, CodingKey {
        case startBeat = "start_beat"
        case endBeat = "end_beat"
        case label
        case energy
    }

    public init(startBeat: Int, endBeat: Int, label: SectionLabel, energy: Double) {
        self.startBeat = startBeat
        self.endBeat = endBeat
        self.label = label
        self.energy = energy
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        startBeat = try c.decodeIfPresent(Int.self, forKey: .startBeat) ?? 0
        endBeat = try c.decodeIfPresent(Int.self, forKey: .endBeat) ?? 0
        let rawLabel = try c.decodeIfPresent(String.self, forKey: .label) ?? "verse"
        label = SectionLabel(rawValue: rawLabel) ?? .verse
        energy = try c.decodeIfPresent(Double.self, forKey: .energy) ?? 0.0
    }
}

public struct LoopCandidate: Codable, Hashable, Sendable {
    public var startBeat: Int
    public var lengthBeats: Int
    public var kind: LoopCandidateKind
    public var score: Double
    public var vocalMean: Double
    public var energy: Double

    private enum CodingKeys: String, CodingKey {
        case startBeat = "start_beat"
        case lengthBeats = "length_beats"
        case kind
        case score
        case vocalMean = "vocal_mean"
        case energy
    }

    public init(
        startBeat: Int,
        lengthBeats: Int,
        kind: LoopCandidateKind,
        score: Double,
        vocalMean: Double,
        energy: Double
    ) {
        self.startBeat = startBeat
        self.lengthBeats = lengthBeats
        self.kind = kind
        self.score = score
        self.vocalMean = vocalMean
        self.energy = energy
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        startBeat = try c.decodeIfPresent(Int.self, forKey: .startBeat) ?? 0
        lengthBeats = try c.decodeIfPresent(Int.self, forKey: .lengthBeats) ?? 4
        let rawKind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "instrumental_groove"
        kind = LoopCandidateKind(rawValue: rawKind) ?? .instrumental_groove
        score = try c.decodeIfPresent(Double.self, forKey: .score) ?? 0.0
        vocalMean = try c.decodeIfPresent(Double.self, forKey: .vocalMean) ?? 0.0
        energy = try c.decodeIfPresent(Double.self, forKey: .energy) ?? 0.0
    }
}

public struct HighlightSegment: Codable, Hashable, Sendable {
    public var startBeat: Int
    public var endBeat: Int
    public var label: String
    public var score: Double
    public var energy: Double

    private enum CodingKeys: String, CodingKey {
        case startBeat = "start_beat"
        case endBeat = "end_beat"
        case label
        case score
        case energy
    }

    public init(startBeat: Int, endBeat: Int, label: String, score: Double, energy: Double) {
        self.startBeat = startBeat
        self.endBeat = endBeat
        self.label = label
        self.score = score
        self.energy = energy
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        startBeat = try c.decodeIfPresent(Int.self, forKey: .startBeat) ?? 0
        endBeat = try c.decodeIfPresent(Int.self, forKey: .endBeat) ?? 0
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? "highlight"
        score = try c.decodeIfPresent(Double.self, forKey: .score) ?? 0.0
        energy = try c.decodeIfPresent(Double.self, forKey: .energy) ?? 0.0
    }
}

public struct LoopSpec: Codable, Hashable, Sendable {
    public var atBeat: Double
    public var lengthBeats: Double
    public var repeats: Int
    public var mode: LoopMode
    public var role: LoopRole
    public var params: [String: AnyCodable]?

    private enum CodingKeys: String, CodingKey {
        case atBeat = "at_beat"
        case lengthBeats = "length_beats"
        case repeats
        case mode
        case role
        case params
    }

    public init(
        atBeat: Double,
        lengthBeats: Double,
        repeats: Int,
        mode: LoopMode = .repeat,
        role: LoopRole = .solo_hook,
        params: [String: AnyCodable]? = nil
    ) {
        self.atBeat = atBeat
        self.lengthBeats = lengthBeats
        self.repeats = repeats
        self.mode = mode
        self.role = role
        self.params = params
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        atBeat = try c.decodeIfPresent(Double.self, forKey: .atBeat) ?? 0
        lengthBeats = try c.decodeIfPresent(Double.self, forKey: .lengthBeats) ?? 4
        repeats = try c.decodeIfPresent(Int.self, forKey: .repeats) ?? 2
        let rawMode = try c.decodeIfPresent(String.self, forKey: .mode) ?? "repeat"
        mode = LoopMode(rawValue: rawMode) ?? .repeat
        let rawRole = try c.decodeIfPresent(String.self, forKey: .role) ?? "solo_hook"
        role = LoopRole(rawValue: rawRole) ?? .solo_hook
        params = try c.decodeIfPresent([String: AnyCodable].self, forKey: .params)
    }
}

public struct BeatCut: Codable, Hashable, Sendable {
    public var startBeat: Int
    public var endBeat: Int
    public var reason: String?

    private enum CodingKeys: String, CodingKey {
        case startBeat = "start_beat"
        case endBeat = "end_beat"
        case reason
    }

    public init(startBeat: Int, endBeat: Int, reason: String? = nil) {
        self.startBeat = startBeat
        self.endBeat = endBeat
        self.reason = reason
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        startBeat = try c.decodeIfPresent(Int.self, forKey: .startBeat) ?? 0
        endBeat = try c.decodeIfPresent(Int.self, forKey: .endBeat) ?? 0
        reason = try c.decodeIfPresent(String.self, forKey: .reason)
    }
}

public struct EffectSpec: Codable, Hashable, Sendable {
    public var kind: EffectKind
    public var atBeat: Double
    public var durationBeats: Double
    public var params: [String: AnyCodable]?

    private enum CodingKeys: String, CodingKey {
        case kind
        case atBeat = "at_beat"
        case durationBeats = "duration_beats"
        case params
    }

    public init(kind: EffectKind, atBeat: Double, durationBeats: Double, params: [String: AnyCodable]? = nil) {
        self.kind = kind
        self.atBeat = atBeat
        self.durationBeats = durationBeats
        self.params = params
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawKind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "filter_sweep"
        kind = EffectKind(rawValue: rawKind) ?? .filter_sweep
        atBeat = try c.decodeIfPresent(Double.self, forKey: .atBeat) ?? 0
        durationBeats = try c.decodeIfPresent(Double.self, forKey: .durationBeats) ?? 4
        params = try c.decodeIfPresent([String: AnyCodable].self, forKey: .params)
    }
}

// MARK: - Biblioteca, Waveform & Plano

public struct RgbWaveform: Codable, Hashable, Sendable {
    public var amp: [Double]
    public var low: [Double]
    public var mid: [Double]
    public var high: [Double]

    public init(amp: [Double] = [], low: [Double] = [], mid: [Double] = [], high: [Double] = []) {
        self.amp = amp
        self.low = low
        self.mid = mid
        self.high = high
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        amp = try c.decodeIfPresent([Double].self, forKey: .amp) ?? []
        low = try c.decodeIfPresent([Double].self, forKey: .low) ?? []
        mid = try c.decodeIfPresent([Double].self, forKey: .mid) ?? []
        high = try c.decodeIfPresent([Double].self, forKey: .high) ?? []
    }
}

public struct TrackSummary: Codable, Hashable, Sendable, Identifiable {
    public var trackId: String
    public var name: String
    public var filename: String
    public var path: String
    public var bpm: Double
    public var duration: Double
    public var key: String
    public var keyName: String
    public var keyShort: String
    public var keyConfidence: Double
    public var lufs: Double
    public var truePeakDb: Double
    public var meanEnergy: Double
    public var vocalDensity: Double
    public var beatsCount: Int
    public var downbeatsCount: Int
    public var drop: Int?
    public var sections: [SectionInfo]
    public var cueInCandidates: [Int]
    public var cueOutCandidates: [Int]
    public var loopCandidates: [LoopCandidate]?
    public var highlights: [HighlightSegment]?
    public var risers: [[Int]]
    public var hits: [Int]
    public var hasWaveform: Bool
    /// `apple_music` quando batidas, tom, estrutura e instrumentos vieram do Apple MusicUnderstanding.
    public var analysisBackend: String
    /// Ritmo percebido médio em eventos/min (Apple `pace`); nil em análises sem esse dado.
    public var meanPace: Double?
    /// Quantas vezes a música muda de tom (Apple `key_segments`).
    public var keyChanges: Int

    public var id: String { trackId }

    /// True quando a análise veio do Apple MusicUnderstanding (inclui grade de fallback).
    public var isAppleAnalysis: Bool { analysisBackend.hasPrefix("apple_music") }

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case name
        case filename
        case path
        case bpm
        case duration
        case key
        case keyName = "key_name"
        case keyShort = "key_short"
        case keyConfidence = "key_confidence"
        case lufs
        case truePeakDb = "true_peak_db"
        case meanEnergy = "mean_energy"
        case vocalDensity = "vocal_density"
        case beatsCount = "beats_count"
        case downbeatsCount = "downbeats_count"
        case drop
        case sections
        case cueInCandidates = "cue_in_candidates"
        case cueOutCandidates = "cue_out_candidates"
        case loopCandidates = "loop_candidates"
        case highlights
        case risers
        case hits
        case hasWaveform = "has_waveform"
        case analysisBackend = "analysis_backend"
        case meanPace = "mean_pace"
        case keyChanges = "key_changes"
    }

    public init(
        trackId: String,
        name: String,
        filename: String,
        path: String,
        bpm: Double,
        duration: Double,
        key: String,
        keyName: String,
        keyShort: String,
        keyConfidence: Double,
        lufs: Double,
        truePeakDb: Double,
        meanEnergy: Double,
        vocalDensity: Double,
        beatsCount: Int,
        downbeatsCount: Int,
        drop: Int? = nil,
        sections: [SectionInfo] = [],
        cueInCandidates: [Int] = [],
        cueOutCandidates: [Int] = [],
        loopCandidates: [LoopCandidate]? = nil,
        highlights: [HighlightSegment]? = nil,
        risers: [[Int]] = [],
        hits: [Int] = [],
        hasWaveform: Bool = false,
        analysisBackend: String = "librosa",
        meanPace: Double? = nil,
        keyChanges: Int = 0
    ) {
        self.trackId = trackId
        self.name = name
        self.filename = filename
        self.path = path
        self.bpm = bpm
        self.duration = duration
        self.key = key
        self.keyName = keyName
        self.keyShort = keyShort
        self.keyConfidence = keyConfidence
        self.lufs = lufs
        self.truePeakDb = truePeakDb
        self.meanEnergy = meanEnergy
        self.vocalDensity = vocalDensity
        self.beatsCount = beatsCount
        self.downbeatsCount = downbeatsCount
        self.drop = drop
        self.sections = sections
        self.cueInCandidates = cueInCandidates
        self.cueOutCandidates = cueOutCandidates
        self.loopCandidates = loopCandidates
        self.highlights = highlights
        self.risers = risers
        self.hits = hits
        self.hasWaveform = hasWaveform
        self.analysisBackend = analysisBackend
        self.meanPace = meanPace
        self.keyChanges = keyChanges
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        trackId = try c.decode(String.self, forKey: .trackId)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? ""
        path = try c.decodeIfPresent(String.self, forKey: .path) ?? ""
        bpm = try c.decodeIfPresent(Double.self, forKey: .bpm) ?? 120
        duration = try c.decodeIfPresent(Double.self, forKey: .duration) ?? 0
        key = try c.decodeIfPresent(String.self, forKey: .key) ?? "8A"
        keyName = try c.decodeIfPresent(String.self, forKey: .keyName) ?? ""
        keyShort = try c.decodeIfPresent(String.self, forKey: .keyShort) ?? ""
        keyConfidence = try c.decodeIfPresent(Double.self, forKey: .keyConfidence) ?? 0
        lufs = try c.decodeIfPresent(Double.self, forKey: .lufs) ?? -14
        truePeakDb = try c.decodeIfPresent(Double.self, forKey: .truePeakDb) ?? -1
        meanEnergy = try c.decodeIfPresent(Double.self, forKey: .meanEnergy) ?? 0
        vocalDensity = try c.decodeIfPresent(Double.self, forKey: .vocalDensity) ?? 0
        beatsCount = try c.decodeIfPresent(Int.self, forKey: .beatsCount) ?? 0
        downbeatsCount = try c.decodeIfPresent(Int.self, forKey: .downbeatsCount) ?? 0
        drop = try c.decodeIfPresent(Int.self, forKey: .drop)
        sections = try c.decodeIfPresent([SectionInfo].self, forKey: .sections) ?? []
        cueInCandidates = try c.decodeIfPresent([Int].self, forKey: .cueInCandidates) ?? []
        cueOutCandidates = try c.decodeIfPresent([Int].self, forKey: .cueOutCandidates) ?? []
        loopCandidates = try c.decodeIfPresent([LoopCandidate].self, forKey: .loopCandidates)
        highlights = try c.decodeIfPresent([HighlightSegment].self, forKey: .highlights)
        risers = try c.decodeIfPresent([[Int]].self, forKey: .risers) ?? []
        hits = try c.decodeIfPresent([Int].self, forKey: .hits) ?? []
        hasWaveform = try c.decodeIfPresent(Bool.self, forKey: .hasWaveform) ?? false
        analysisBackend = try c.decodeIfPresent(String.self, forKey: .analysisBackend) ?? "librosa"
        meanPace = try c.decodeIfPresent(Double.self, forKey: .meanPace)
        keyChanges = try c.decodeIfPresent(Int.self, forKey: .keyChanges) ?? 0
    }
}

/// Trecho com tonalidade própria (modulação detectada pelo Apple MusicUnderstanding), em batidas.
public struct KeySegmentInfo: Codable, Hashable, Sendable {
    public var startBeat: Int
    public var endBeat: Int
    /// Camelot (ex.: "8A").
    public var key: String
    public var keyName: String

    private enum CodingKeys: String, CodingKey {
        case startBeat = "start_beat"
        case endBeat = "end_beat"
        case key
        case keyName = "key_name"
    }

    public init(startBeat: Int, endBeat: Int, key: String, keyName: String = "") {
        self.startBeat = startBeat
        self.endBeat = endBeat
        self.key = key
        self.keyName = keyName
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        startBeat = try c.decodeIfPresent(Int.self, forKey: .startBeat) ?? 0
        endBeat = try c.decodeIfPresent(Int.self, forKey: .endBeat) ?? 0
        key = try c.decodeIfPresent(String.self, forKey: .key) ?? ""
        keyName = try c.decodeIfPresent(String.self, forKey: .keyName) ?? ""
    }
}

/// Presença por batida (0...1) de voz, bateria, baixo e outros (Apple `instrumentActivity`).
/// Listas vazias quando a análise não veio da Apple.
public struct InstrumentLanes: Codable, Hashable, Sendable {
    public var vocal: [Double]
    public var drum: [Double]
    public var bass: [Double]
    public var other: [Double]

    public init(vocal: [Double] = [], drum: [Double] = [], bass: [Double] = [], other: [Double] = []) {
        self.vocal = vocal
        self.drum = drum
        self.bass = bass
        self.other = other
    }

    public var isEmpty: Bool { drum.isEmpty && bass.isEmpty && other.isEmpty }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vocal = try c.decodeIfPresent([Double].self, forKey: .vocal) ?? []
        drum = try c.decodeIfPresent([Double].self, forKey: .drum) ?? []
        bass = try c.decodeIfPresent([Double].self, forKey: .bass) ?? []
        other = try c.decodeIfPresent([Double].self, forKey: .other) ?? []
    }

    private enum CodingKeys: String, CodingKey {
        case vocal, drum, bass, other
    }
}

public struct TrackSpectralProfile: Codable, Hashable, Sendable {
    public var energy: [Double]
    public var vocal: [Double]
    public var percussive: [Double]
    public var lowDb: [Double]
    public var midDb: [Double]
    public var highDb: [Double]

    private enum CodingKeys: String, CodingKey {
        case energy
        case vocal
        case percussive
        case lowDb = "low_db"
        case midDb = "mid_db"
        case highDb = "high_db"
    }

    public init(
        energy: [Double] = [],
        vocal: [Double] = [],
        percussive: [Double] = [],
        lowDb: [Double] = [],
        midDb: [Double] = [],
        highDb: [Double] = []
    ) {
        self.energy = energy
        self.vocal = vocal
        self.percussive = percussive
        self.lowDb = lowDb
        self.midDb = midDb
        self.highDb = highDb
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        energy = try c.decodeIfPresent([Double].self, forKey: .energy) ?? []
        vocal = try c.decodeIfPresent([Double].self, forKey: .vocal) ?? []
        percussive = try c.decodeIfPresent([Double].self, forKey: .percussive) ?? []
        lowDb = try c.decodeIfPresent([Double].self, forKey: .lowDb) ?? []
        midDb = try c.decodeIfPresent([Double].self, forKey: .midDb) ?? []
        highDb = try c.decodeIfPresent([Double].self, forKey: .highDb) ?? []
    }
}

public struct TrackWaveformData: Codable, Hashable, Sendable, Identifiable {
    public var trackId: String
    public var name: String
    public var duration: Double
    public var bpm: Double
    public var key: String
    public var keyName: String
    public var lufs: Double
    public var audioUrl: String
    public var waveform: RgbWaveform
    public var beats: [Double]
    public var downbeats: [Int]
    public var drop: Int?
    public var hits: [Int]
    public var risers: [[Int]]
    public var sections: [SectionInfo]
    public var cueInCandidates: [Int]
    public var cueOutCandidates: [Int]
    public var loopCandidates: [LoopCandidate]?
    public var highlights: [HighlightSegment]?
    public var spectral: TrackSpectralProfile
    public var analysisBackend: String
    public var instruments: InstrumentLanes
    /// Ritmo percebido por batida (eventos/min, Apple `pace`).
    public var pace: [Double]
    public var keySegments: [KeySegmentInfo]
    /// Fronteiras de frase musical em batidas (Apple `structure.phrases`).
    public var phraseBoundaries: [Int]
    public var loudnessShortTerm: [Double]

    public var id: String { trackId }

    public var isAppleAnalysis: Bool { analysisBackend.hasPrefix("apple_music") }

    /// Batidas por compasso pelo espaçamento mediano dos downbeats (4 quando não dá para saber).
    public var beatsPerBar: Int {
        guard downbeats.count >= 3 else { return 4 }
        let diffs = zip(downbeats.dropFirst(), downbeats).map { $0 - $1 }.filter { $0 >= 2 && $0 <= 7 }.sorted()
        guard !diffs.isEmpty else { return 4 }
        return diffs[diffs.count / 2]
    }

    /// `pace` (eventos/min) dividido pela taxa de compassos: 0...1 e comparável entre BPMs.
    /// O teto observado na Apple é um evento por compasso (medido em 2026-11-23).
    public var paceIntensity: [Double] {
        guard bpm > 0 else { return [] }
        let barRate = bpm / Double(max(1, beatsPerBar))
        return pace.map { v in v.isFinite ? max(0, min(1, v / barRate)) : 0 }
    }

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case name
        case duration
        case bpm
        case key
        case keyName = "key_name"
        case lufs
        case audioUrl = "audio_url"
        case waveform
        case beats
        case downbeats
        case drop
        case hits
        case risers
        case sections
        case cueInCandidates = "cue_in_candidates"
        case cueOutCandidates = "cue_out_candidates"
        case loopCandidates = "loop_candidates"
        case highlights
        case spectral
        case analysisBackend = "analysis_backend"
        case instruments
        case pace
        case keySegments = "key_segments"
        case phraseBoundaries = "phrase_boundaries"
        case loudnessShortTerm = "loudness_short_term"
    }

    public init(
        trackId: String,
        name: String,
        duration: Double,
        bpm: Double,
        key: String,
        keyName: String,
        lufs: Double,
        audioUrl: String,
        waveform: RgbWaveform,
        beats: [Double] = [],
        downbeats: [Int] = [],
        drop: Int? = nil,
        hits: [Int] = [],
        risers: [[Int]] = [],
        sections: [SectionInfo] = [],
        cueInCandidates: [Int] = [],
        cueOutCandidates: [Int] = [],
        loopCandidates: [LoopCandidate]? = nil,
        highlights: [HighlightSegment]? = nil,
        spectral: TrackSpectralProfile = TrackSpectralProfile(),
        analysisBackend: String = "librosa",
        instruments: InstrumentLanes = InstrumentLanes(),
        pace: [Double] = [],
        keySegments: [KeySegmentInfo] = [],
        phraseBoundaries: [Int] = [],
        loudnessShortTerm: [Double] = []
    ) {
        self.trackId = trackId
        self.name = name
        self.duration = duration
        self.bpm = bpm
        self.key = key
        self.keyName = keyName
        self.lufs = lufs
        self.audioUrl = audioUrl
        self.waveform = waveform
        self.beats = beats
        self.downbeats = downbeats
        self.drop = drop
        self.hits = hits
        self.risers = risers
        self.sections = sections
        self.cueInCandidates = cueInCandidates
        self.cueOutCandidates = cueOutCandidates
        self.loopCandidates = loopCandidates
        self.highlights = highlights
        self.spectral = spectral
        self.analysisBackend = analysisBackend
        self.instruments = instruments
        self.pace = pace
        self.keySegments = keySegments
        self.phraseBoundaries = phraseBoundaries
        self.loudnessShortTerm = loudnessShortTerm
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        trackId = try c.decode(String.self, forKey: .trackId)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        duration = try c.decodeIfPresent(Double.self, forKey: .duration) ?? 0
        bpm = try c.decodeIfPresent(Double.self, forKey: .bpm) ?? 120
        key = try c.decodeIfPresent(String.self, forKey: .key) ?? "8A"
        keyName = try c.decodeIfPresent(String.self, forKey: .keyName) ?? ""
        lufs = try c.decodeIfPresent(Double.self, forKey: .lufs) ?? -14
        audioUrl = try c.decodeIfPresent(String.self, forKey: .audioUrl) ?? ""
        waveform = try c.decodeIfPresent(RgbWaveform.self, forKey: .waveform) ?? RgbWaveform()
        beats = try c.decodeIfPresent([Double].self, forKey: .beats) ?? []
        downbeats = try c.decodeIfPresent([Int].self, forKey: .downbeats) ?? []
        drop = try c.decodeIfPresent(Int.self, forKey: .drop)
        hits = try c.decodeIfPresent([Int].self, forKey: .hits) ?? []
        risers = try c.decodeIfPresent([[Int]].self, forKey: .risers) ?? []
        sections = try c.decodeIfPresent([SectionInfo].self, forKey: .sections) ?? []
        cueInCandidates = try c.decodeIfPresent([Int].self, forKey: .cueInCandidates) ?? []
        cueOutCandidates = try c.decodeIfPresent([Int].self, forKey: .cueOutCandidates) ?? []
        loopCandidates = try c.decodeIfPresent([LoopCandidate].self, forKey: .loopCandidates)
        highlights = try c.decodeIfPresent([HighlightSegment].self, forKey: .highlights)
        spectral = try c.decodeIfPresent(TrackSpectralProfile.self, forKey: .spectral) ?? TrackSpectralProfile()
        analysisBackend = try c.decodeIfPresent(String.self, forKey: .analysisBackend) ?? "librosa"
        instruments = try c.decodeIfPresent(InstrumentLanes.self, forKey: .instruments) ?? InstrumentLanes()
        pace = try c.decodeIfPresent([Double].self, forKey: .pace) ?? []
        keySegments = try c.decodeIfPresent([KeySegmentInfo].self, forKey: .keySegments) ?? []
        phraseBoundaries = try c.decodeIfPresent([Int].self, forKey: .phraseBoundaries) ?? []
        loudnessShortTerm = try c.decodeIfPresent([Double].self, forKey: .loudnessShortTerm) ?? []
    }
}

public struct AutomationCurves: Codable, Hashable, Sendable {
    public var u: [Double]
    public var gainA: [Double]
    public var gainB: [Double]
    public var eqALow: [Double]
    public var eqAMid: [Double]
    public var eqAHigh: [Double]
    public var eqBLow: [Double]
    public var eqBMid: [Double]
    public var eqBHigh: [Double]
    public var filterAKnob: [Double]
    public var filterBKnob: [Double]
    public var fxAWet: [Double]
    public var fxBWet: [Double]

    private enum CodingKeys: String, CodingKey {
        case u
        case gainA = "gain_a"
        case gainB = "gain_b"
        case eqALow = "eq_a_low"
        case eqAMid = "eq_a_mid"
        case eqAHigh = "eq_a_high"
        case eqBLow = "eq_b_low"
        case eqBMid = "eq_b_mid"
        case eqBHigh = "eq_b_high"
        case filterAKnob = "filter_a_knob"
        case filterBKnob = "filter_b_knob"
        case fxAWet = "fx_a_wet"
        case fxBWet = "fx_b_wet"
    }

    public init(
        u: [Double] = [],
        gainA: [Double] = [],
        gainB: [Double] = [],
        eqALow: [Double] = [],
        eqAMid: [Double] = [],
        eqAHigh: [Double] = [],
        eqBLow: [Double] = [],
        eqBMid: [Double] = [],
        eqBHigh: [Double] = [],
        filterAKnob: [Double] = [],
        filterBKnob: [Double] = [],
        fxAWet: [Double] = [],
        fxBWet: [Double] = []
    ) {
        self.u = u
        self.gainA = gainA
        self.gainB = gainB
        self.eqALow = eqALow
        self.eqAMid = eqAMid
        self.eqAHigh = eqAHigh
        self.eqBLow = eqBLow
        self.eqBMid = eqBMid
        self.eqBHigh = eqBHigh
        self.filterAKnob = filterAKnob
        self.filterBKnob = filterBKnob
        self.fxAWet = fxAWet
        self.fxBWet = fxBWet
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        u = try c.decodeIfPresent([Double].self, forKey: .u) ?? []
        gainA = try c.decodeIfPresent([Double].self, forKey: .gainA) ?? []
        gainB = try c.decodeIfPresent([Double].self, forKey: .gainB) ?? []
        eqALow = try c.decodeIfPresent([Double].self, forKey: .eqALow) ?? []
        eqAMid = try c.decodeIfPresent([Double].self, forKey: .eqAMid) ?? []
        eqAHigh = try c.decodeIfPresent([Double].self, forKey: .eqAHigh) ?? []
        eqBLow = try c.decodeIfPresent([Double].self, forKey: .eqBLow) ?? []
        eqBMid = try c.decodeIfPresent([Double].self, forKey: .eqBMid) ?? []
        eqBHigh = try c.decodeIfPresent([Double].self, forKey: .eqBHigh) ?? []
        filterAKnob = try c.decodeIfPresent([Double].self, forKey: .filterAKnob) ?? []
        filterBKnob = try c.decodeIfPresent([Double].self, forKey: .filterBKnob) ?? []
        fxAWet = try c.decodeIfPresent([Double].self, forKey: .fxAWet) ?? []
        fxBWet = try c.decodeIfPresent([Double].self, forKey: .fxBWet) ?? []
    }
}

public struct TransitionAudition: Codable, Hashable, Sendable {
    public var artifactRelPath: String?
    public var audioUrl: String
    public var totalDurationSec: Double
    public var transitionStartSec: Double
    public var transitionEndSec: Double
    public var transitionDurationSec: Double
    public var kickShiftSamples: Int
    public var kickShiftMs: Double
    public var kickConfidence: Double
    public var melSpectrogram: [[Double]]

    private enum CodingKeys: String, CodingKey {
        case artifactRelPath = "artifact_rel_path"
        case audioUrl = "audio_url"
        case totalDurationSec = "total_duration_sec"
        case transitionStartSec = "transition_start_sec"
        case transitionEndSec = "transition_end_sec"
        case transitionDurationSec = "transition_duration_sec"
        case kickShiftSamples = "kick_shift_samples"
        case kickShiftMs = "kick_shift_ms"
        case kickConfidence = "kick_confidence"
        case melSpectrogram = "mel_spectrogram"
    }

    public init(
        artifactRelPath: String? = nil,
        audioUrl: String,
        totalDurationSec: Double,
        transitionStartSec: Double,
        transitionEndSec: Double,
        transitionDurationSec: Double,
        kickShiftSamples: Int,
        kickShiftMs: Double,
        kickConfidence: Double,
        melSpectrogram: [[Double]] = []
    ) {
        self.artifactRelPath = artifactRelPath
        self.audioUrl = audioUrl
        self.totalDurationSec = totalDurationSec
        self.transitionStartSec = transitionStartSec
        self.transitionEndSec = transitionEndSec
        self.transitionDurationSec = transitionDurationSec
        self.kickShiftSamples = kickShiftSamples
        self.kickShiftMs = kickShiftMs
        self.kickConfidence = kickConfidence
        self.melSpectrogram = melSpectrogram
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        artifactRelPath = try c.decodeIfPresent(String.self, forKey: .artifactRelPath)
        audioUrl = try c.decodeIfPresent(String.self, forKey: .audioUrl) ?? ""
        totalDurationSec = try c.decodeIfPresent(Double.self, forKey: .totalDurationSec) ?? 0
        transitionStartSec = try c.decodeIfPresent(Double.self, forKey: .transitionStartSec) ?? 0
        transitionEndSec = try c.decodeIfPresent(Double.self, forKey: .transitionEndSec) ?? 0
        transitionDurationSec = try c.decodeIfPresent(Double.self, forKey: .transitionDurationSec) ?? 0
        kickShiftSamples = try c.decodeIfPresent(Int.self, forKey: .kickShiftSamples) ?? 0
        kickShiftMs = try c.decodeIfPresent(Double.self, forKey: .kickShiftMs) ?? 0
        kickConfidence = try c.decodeIfPresent(Double.self, forKey: .kickConfidence) ?? 0
        melSpectrogram = try c.decodeIfPresent([[Double]].self, forKey: .melSpectrogram) ?? []
    }
}

public struct PlanTrackEntry: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var id: String
    public var trackId: String?
    public var name: String
    public var filename: String
    public var file: String
    public var resolvedPath: String
    public var audioUrl: String
    public var bpm: Double
    public var key: String
    public var lufs: Double
    public var cueIn: Int
    public var cueOut: Int
    public var cueInSec: Double
    public var cueOutSec: Double
    public var durationSec: Double
    public var playableSec: Double
    public var totalBeats: Int
    public var pitchShiftSemitones: Int
    public var gainDb: Double
    public var fx: [EffectSpec]
    public var loops: [LoopSpec]
    public var cuts: [BeatCut]
    public var sections: [SectionInfo]
    public var loopCandidates: [LoopCandidate]?
    public var highlights: [HighlightSegment]?
    public var drop: Int?
    public var meanEnergy: Double

    private enum CodingKeys: String, CodingKey {
        case index
        case id
        case trackId = "track_id"
        case name
        case filename
        case file
        case resolvedPath = "resolved_path"
        case audioUrl = "audio_url"
        case bpm
        case key
        case lufs
        case cueIn = "cue_in"
        case cueOut = "cue_out"
        case cueInSec = "cue_in_sec"
        case cueOutSec = "cue_out_sec"
        case durationSec = "duration_sec"
        case playableSec = "playable_sec"
        case totalBeats = "total_beats"
        case pitchShiftSemitones = "pitch_shift_semitones"
        case gainDb = "gain_db"
        case fx
        case loops
        case cuts
        case sections
        case loopCandidates = "loop_candidates"
        case highlights
        case drop
        case meanEnergy = "mean_energy"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decodeIfPresent(Int.self, forKey: .index) ?? 0
        id = try c.decode(String.self, forKey: .id)
        trackId = try c.decodeIfPresent(String.self, forKey: .trackId)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? ""
        file = try c.decodeIfPresent(String.self, forKey: .file) ?? ""
        resolvedPath = try c.decodeIfPresent(String.self, forKey: .resolvedPath) ?? ""
        audioUrl = try c.decodeIfPresent(String.self, forKey: .audioUrl) ?? ""
        bpm = try c.decodeIfPresent(Double.self, forKey: .bpm) ?? 120
        key = try c.decodeIfPresent(String.self, forKey: .key) ?? "8A"
        lufs = try c.decodeIfPresent(Double.self, forKey: .lufs) ?? -14
        cueIn = try c.decodeIfPresent(Int.self, forKey: .cueIn) ?? 0
        cueOut = try c.decodeIfPresent(Int.self, forKey: .cueOut) ?? 0
        cueInSec = try c.decodeIfPresent(Double.self, forKey: .cueInSec) ?? 0
        cueOutSec = try c.decodeIfPresent(Double.self, forKey: .cueOutSec) ?? 0
        durationSec = try c.decodeIfPresent(Double.self, forKey: .durationSec) ?? 0
        playableSec = try c.decodeIfPresent(Double.self, forKey: .playableSec) ?? 0
        totalBeats = try c.decodeIfPresent(Int.self, forKey: .totalBeats) ?? 0
        pitchShiftSemitones = try c.decodeIfPresent(Int.self, forKey: .pitchShiftSemitones) ?? 0
        gainDb = try c.decodeIfPresent(Double.self, forKey: .gainDb) ?? 0
        fx = try c.decodeIfPresent([EffectSpec].self, forKey: .fx) ?? []
        loops = try c.decodeIfPresent([LoopSpec].self, forKey: .loops) ?? []
        cuts = try c.decodeIfPresent([BeatCut].self, forKey: .cuts) ?? []
        sections = try c.decodeIfPresent([SectionInfo].self, forKey: .sections) ?? []
        loopCandidates = try c.decodeIfPresent([LoopCandidate].self, forKey: .loopCandidates)
        highlights = try c.decodeIfPresent([HighlightSegment].self, forKey: .highlights)
        drop = try c.decodeIfPresent(Int.self, forKey: .drop)
        meanEnergy = try c.decodeIfPresent(Double.self, forKey: .meanEnergy) ?? 0.65
    }
}

public struct PlanTransition: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var fromId: String
    public var toId: String
    public var fromName: String
    public var toName: String
    public var fromTrackId: String?
    public var toTrackId: String?
    public var bpmA: Double
    public var bpmB: Double
    public var keyA: String
    public var keyB: String
    public var cueInA: Int?
    public var cueOutA: Int?
    public var totalBeatsA: Int?
    public var cueInB: Int?
    public var cueOutB: Int?
    public var totalBeatsB: Int?
    public var style: TransitionStyle
    public var beats: Int
    public var durationSec: Double
    public var tempoRamp: RampCurve
    public var useStems: Bool
    public var stemMode: StemMode
    public var fxOut: EffectSpec?
    public var fxIn: EffectSpec?
    public var loopA: LoopSpec?
    public var loopB: LoopSpec?
    public var curves: AutomationCurves
    public var metrics: [String: Double]
    public var camelotRelation: String
    public var camelotScore: Double
    public var audition: TransitionAudition?

    public var id: String { "\(index)-\(fromId)-\(toId)" }

    private enum CodingKeys: String, CodingKey {
        case index
        case fromId = "from_id"
        case toId = "to_id"
        case fromName = "from_name"
        case toName = "to_name"
        case fromTrackId = "from_track_id"
        case toTrackId = "to_track_id"
        case bpmA = "bpm_a"
        case bpmB = "bpm_b"
        case keyA = "key_a"
        case keyB = "key_b"
        case cueInA = "cue_in_a"
        case cueOutA = "cue_out_a"
        case totalBeatsA = "total_beats_a"
        case cueInB = "cue_in_b"
        case cueOutB = "cue_out_b"
        case totalBeatsB = "total_beats_b"
        case style
        case beats
        case durationSec = "duration_sec"
        case tempoRamp = "tempo_ramp"
        case useStems = "use_stems"
        case stemMode = "stem_mode"
        case fxOut = "fx_out"
        case fxIn = "fx_in"
        case loopA = "loop_a"
        case loopB = "loop_b"
        case curves
        case metrics
        case camelotRelation = "camelot_relation"
        case camelotScore = "camelot_score"
        case audition
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decodeIfPresent(Int.self, forKey: .index) ?? 0
        fromId = try c.decodeIfPresent(String.self, forKey: .fromId) ?? ""
        toId = try c.decodeIfPresent(String.self, forKey: .toId) ?? ""
        fromName = try c.decodeIfPresent(String.self, forKey: .fromName) ?? ""
        toName = try c.decodeIfPresent(String.self, forKey: .toName) ?? ""
        fromTrackId = try c.decodeIfPresent(String.self, forKey: .fromTrackId)
        toTrackId = try c.decodeIfPresent(String.self, forKey: .toTrackId)
        bpmA = try c.decodeIfPresent(Double.self, forKey: .bpmA) ?? 120
        bpmB = try c.decodeIfPresent(Double.self, forKey: .bpmB) ?? 120
        keyA = try c.decodeIfPresent(String.self, forKey: .keyA) ?? "8A"
        keyB = try c.decodeIfPresent(String.self, forKey: .keyB) ?? "8A"
        cueInA = try c.decodeIfPresent(Int.self, forKey: .cueInA)
        cueOutA = try c.decodeIfPresent(Int.self, forKey: .cueOutA)
        totalBeatsA = try c.decodeIfPresent(Int.self, forKey: .totalBeatsA)
        cueInB = try c.decodeIfPresent(Int.self, forKey: .cueInB)
        cueOutB = try c.decodeIfPresent(Int.self, forKey: .cueOutB)
        totalBeatsB = try c.decodeIfPresent(Int.self, forKey: .totalBeatsB)
        let rawStyle = try c.decodeIfPresent(String.self, forKey: .style) ?? "bass_swap"
        style = TransitionStyle(rawValue: rawStyle) ?? .bass_swap
        beats = try c.decodeIfPresent(Int.self, forKey: .beats) ?? 16
        durationSec = try c.decodeIfPresent(Double.self, forKey: .durationSec) ?? 0
        let rawRamp = try c.decodeIfPresent(String.self, forKey: .tempoRamp) ?? "s_curve"
        tempoRamp = RampCurve(rawValue: rawRamp) ?? .s_curve
        useStems = try c.decodeIfPresent(Bool.self, forKey: .useStems) ?? false
        let rawStem = try c.decodeIfPresent(String.self, forKey: .stemMode) ?? "none"
        stemMode = StemMode(rawValue: rawStem) ?? .none
        fxOut = try c.decodeIfPresent(EffectSpec.self, forKey: .fxOut)
        fxIn = try c.decodeIfPresent(EffectSpec.self, forKey: .fxIn)
        loopA = try c.decodeIfPresent(LoopSpec.self, forKey: .loopA)
        loopB = try c.decodeIfPresent(LoopSpec.self, forKey: .loopB)
        curves = try c.decodeIfPresent(AutomationCurves.self, forKey: .curves) ?? AutomationCurves()
        metrics = try c.decodeIfPresent([String: Double].self, forKey: .metrics) ?? [:]
        camelotRelation = try c.decodeIfPresent(String.self, forKey: .camelotRelation) ?? "unknown"
        camelotScore = try c.decodeIfPresent(Double.self, forKey: .camelotScore) ?? 0.5
        audition = try c.decodeIfPresent(TransitionAudition.self, forKey: .audition)
    }
}

public struct MasterConfigData: Codable, Hashable, Sendable {
    public var sampleRate: Int
    public var targetLufs: Double
    public var truePeakDb: Double
    public var energyArc: EnergyArc
    public var mixMode: MixMode?
    public var creativity: CreativityLevel?
    public var crossoverLowHz: Double
    public var crossoverHighHz: Double

    private enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate"
        case targetLufs = "target_lufs"
        case truePeakDb = "true_peak_db"
        case energyArc = "energy_arc"
        case mixMode = "mix_mode"
        case creativity
        case crossoverLowHz = "crossover_low_hz"
        case crossoverHighHz = "crossover_high_hz"
    }

    public init(
        sampleRate: Int = 44100,
        targetLufs: Double = -14.0,
        truePeakDb: Double = -1.0,
        energyArc: EnergyArc = .warmup_peak_cooldown,
        mixMode: MixMode? = .club,
        creativity: CreativityLevel? = .club,
        crossoverLowHz: Double = 250.0,
        crossoverHighHz: Double = 2500.0
    ) {
        self.sampleRate = sampleRate
        self.targetLufs = targetLufs
        self.truePeakDb = truePeakDb
        self.energyArc = energyArc
        self.mixMode = mixMode
        self.creativity = creativity
        self.crossoverLowHz = crossoverLowHz
        self.crossoverHighHz = crossoverHighHz
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sampleRate = try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 44100
        targetLufs = try c.decodeIfPresent(Double.self, forKey: .targetLufs) ?? -14.0
        truePeakDb = try c.decodeIfPresent(Double.self, forKey: .truePeakDb) ?? -1.0
        let rawArc = try c.decodeIfPresent(String.self, forKey: .energyArc) ?? "warmup_peak_cooldown"
        energyArc = EnergyArc(rawValue: rawArc) ?? .warmup_peak_cooldown
        if let rawMode = try c.decodeIfPresent(String.self, forKey: .mixMode) {
            mixMode = MixMode(rawValue: rawMode)
        } else {
            mixMode = nil
        }
        if let rawCreativity = try c.decodeIfPresent(String.self, forKey: .creativity) {
            creativity = CreativityLevel(rawValue: rawCreativity)
        } else {
            creativity = nil
        }
        crossoverLowHz = try c.decodeIfPresent(Double.self, forKey: .crossoverLowHz) ?? 250.0
        crossoverHighHz = try c.decodeIfPresent(Double.self, forKey: .crossoverHighHz) ?? 2500.0
    }
}

public struct MixPlanData: Codable, Hashable, Sendable {
    public var version: Int
    public var etag: String
    public var planPath: String?
    public var master: MasterConfigData
    public var tracks: [PlanTrackEntry]
    public var transitions: [PlanTransition]
    public var notes: [String]
    public var estimatedDurationSec: Double
    public var yaml: String
    public var canUndo: Bool?
    public var canRedo: Bool?
    public var undoLabel: String?
    public var redoLabel: String?
    public var undoCount: Int?
    public var redoCount: Int?

    private enum CodingKeys: String, CodingKey {
        case version
        case etag
        case planPath = "plan_path"
        case master
        case tracks
        case transitions
        case notes
        case estimatedDurationSec = "estimated_duration_sec"
        case yaml
        case canUndo = "can_undo"
        case canRedo = "can_redo"
        case undoLabel = "undo_label"
        case redoLabel = "redo_label"
        case undoCount = "undo_count"
        case redoCount = "redo_count"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 0
        etag = try c.decodeIfPresent(String.self, forKey: .etag) ?? ""
        planPath = try c.decodeIfPresent(String.self, forKey: .planPath)
        master = try c.decodeIfPresent(MasterConfigData.self, forKey: .master) ?? MasterConfigData()
        tracks = try c.decodeIfPresent([PlanTrackEntry].self, forKey: .tracks) ?? []
        transitions = try c.decodeIfPresent([PlanTransition].self, forKey: .transitions) ?? []
        notes = try c.decodeIfPresent([String].self, forKey: .notes) ?? []
        estimatedDurationSec = try c.decodeIfPresent(Double.self, forKey: .estimatedDurationSec) ?? 0
        yaml = try c.decodeIfPresent(String.self, forKey: .yaml) ?? ""
        canUndo = try c.decodeIfPresent(Bool.self, forKey: .canUndo)
        canRedo = try c.decodeIfPresent(Bool.self, forKey: .canRedo)
        undoLabel = try c.decodeIfPresent(String.self, forKey: .undoLabel)
        redoLabel = try c.decodeIfPresent(String.self, forKey: .redoLabel)
        undoCount = try c.decodeIfPresent(Int.self, forKey: .undoCount)
        redoCount = try c.decodeIfPresent(Int.self, forKey: .redoCount)
    }
}

// MARK: - Render, FX Lab, Modelos & Treino

public struct TracklistItem: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var id: String
    public var name: String
    public var startSec: Double
    public var timestamp: String
    public var bpm: Double
    public var key: String

    private enum CodingKeys: String, CodingKey {
        case index
        case id
        case name
        case startSec = "start_sec"
        case timestamp
        case bpm
        case key
    }
}

public struct RenderResultData: Codable, Hashable, Sendable {
    public var filename: String?
    public var artifactRelPath: String?
    public var previewRelPath: String?
    public var diagnosticRelPath: String?
    public var cueRelPath: String?
    public var audioUrl: String
    public var previewUrl: String?
    public var diagnosticUrl: String?
    public var cueUrl: String?
    public var cueFilename: String?
    public var exportedPath: String
    public var durationSeconds: Double
    public var lufs: Double
    public var truePeakDb: Double
    public var sr: Int
    public var transitionSpansSec: [[Double]]
    public var tracklist: [TracklistItem]?
    public var waveform: RgbWaveform

    private enum CodingKeys: String, CodingKey {
        case filename
        case artifactRelPath = "artifact_rel_path"
        case previewRelPath = "preview_rel_path"
        case diagnosticRelPath = "diagnostic_rel_path"
        case cueRelPath = "cue_rel_path"
        case audioUrl = "audio_url"
        case previewUrl = "preview_url"
        case diagnosticUrl = "diagnostic_url"
        case cueUrl = "cue_url"
        case cueFilename = "cue_filename"
        case exportedPath = "exported_path"
        case durationSeconds = "duration_seconds"
        case lufs
        case truePeakDb = "true_peak_db"
        case sr
        case transitionSpansSec = "transition_spans_sec"
        case tracklist
        case waveform
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        filename = try c.decodeIfPresent(String.self, forKey: .filename)
        artifactRelPath = try c.decodeIfPresent(String.self, forKey: .artifactRelPath)
        previewRelPath = try c.decodeIfPresent(String.self, forKey: .previewRelPath)
        diagnosticRelPath = try c.decodeIfPresent(String.self, forKey: .diagnosticRelPath)
        cueRelPath = try c.decodeIfPresent(String.self, forKey: .cueRelPath)
        audioUrl = try c.decodeIfPresent(String.self, forKey: .audioUrl) ?? ""
        previewUrl = try c.decodeIfPresent(String.self, forKey: .previewUrl)
        diagnosticUrl = try c.decodeIfPresent(String.self, forKey: .diagnosticUrl)
        cueUrl = try c.decodeIfPresent(String.self, forKey: .cueUrl)
        cueFilename = try c.decodeIfPresent(String.self, forKey: .cueFilename)
        exportedPath = try c.decodeIfPresent(String.self, forKey: .exportedPath) ?? ""
        durationSeconds = try c.decodeIfPresent(Double.self, forKey: .durationSeconds) ?? 0
        lufs = try c.decodeIfPresent(Double.self, forKey: .lufs) ?? -14
        truePeakDb = try c.decodeIfPresent(Double.self, forKey: .truePeakDb) ?? -1
        sr = try c.decodeIfPresent(Int.self, forKey: .sr) ?? 44100
        transitionSpansSec = try c.decodeIfPresent([[Double]].self, forKey: .transitionSpansSec) ?? []
        tracklist = try c.decodeIfPresent([TracklistItem].self, forKey: .tracklist)
        waveform = try c.decodeIfPresent(RgbWaveform.self, forKey: .waveform) ?? RgbWaveform()
    }
}

public struct FxPreviewData: Codable, Hashable, Sendable {
    public var trackId: String
    public var trackName: String
    public var kind: EffectKind
    public var atBeat: Double
    public var durationBeats: Double
    public var params: [String: AnyCodable]
    public var wetRelPath: String?
    public var dryRelPath: String?
    public var wetUrl: String
    public var dryUrl: String
    public var windowStartBeat: Double
    public var windowEndBeat: Double
    public var fxStartSec: Double
    public var fxEndSec: Double
    public var durationSec: Double
    public var melSpectrogram: [[Double]]

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case trackName = "track_name"
        case kind
        case atBeat = "at_beat"
        case durationBeats = "duration_beats"
        case params
        case wetRelPath = "wet_rel_path"
        case dryRelPath = "dry_rel_path"
        case wetUrl = "wet_url"
        case dryUrl = "dry_url"
        case windowStartBeat = "window_start_beat"
        case windowEndBeat = "window_end_beat"
        case fxStartSec = "fx_start_sec"
        case fxEndSec = "fx_end_sec"
        case durationSec = "duration_sec"
        case melSpectrogram = "mel_spectrogram"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        trackId = try c.decode(String.self, forKey: .trackId)
        trackName = try c.decodeIfPresent(String.self, forKey: .trackName) ?? ""
        let rawKind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "filter_sweep"
        kind = EffectKind(rawValue: rawKind) ?? .filter_sweep
        atBeat = try c.decodeIfPresent(Double.self, forKey: .atBeat) ?? 0
        durationBeats = try c.decodeIfPresent(Double.self, forKey: .durationBeats) ?? 4
        params = try c.decodeIfPresent([String: AnyCodable].self, forKey: .params) ?? [:]
        wetRelPath = try c.decodeIfPresent(String.self, forKey: .wetRelPath)
        dryRelPath = try c.decodeIfPresent(String.self, forKey: .dryRelPath)
        wetUrl = try c.decodeIfPresent(String.self, forKey: .wetUrl) ?? ""
        dryUrl = try c.decodeIfPresent(String.self, forKey: .dryUrl) ?? ""
        windowStartBeat = try c.decodeIfPresent(Double.self, forKey: .windowStartBeat) ?? 0
        windowEndBeat = try c.decodeIfPresent(Double.self, forKey: .windowEndBeat) ?? 0
        fxStartSec = try c.decodeIfPresent(Double.self, forKey: .fxStartSec) ?? 0
        fxEndSec = try c.decodeIfPresent(Double.self, forKey: .fxEndSec) ?? 0
        durationSec = try c.decodeIfPresent(Double.self, forKey: .durationSec) ?? 0
        melSpectrogram = try c.decodeIfPresent([[Double]].self, forKey: .melSpectrogram) ?? []
    }
}

public struct ModelInfo: Codable, Hashable, Sendable, Identifiable {
    public var name: String
    public var path: String
    public var sizeKb: Double
    public var modified: Double

    public var id: String { path }

    private enum CodingKeys: String, CodingKey {
        case name
        case path
        case sizeKb = "size_kb"
        case modified
    }
}

public struct TrainEpochPoint: Codable, Hashable, Sendable, Identifiable {
    public var epoch: Int
    public var loss: Double
    public var accuracy: Double

    public var id: Int { epoch }

    public init(epoch: Int, loss: Double, accuracy: Double) {
        self.epoch = epoch
        self.loss = loss
        self.accuracy = accuracy
    }
}

public struct TrainingDataSummary: Codable, Hashable, Sendable {
    public var reviewedTransitions: Int
    public var styleChanged: Int
    public var flagForced: Int?
    public var freeChanges: Int?
    public var unknownOrigin: Int?

    private enum CodingKeys: String, CodingKey {
        case reviewedTransitions = "reviewed_transitions"
        case styleChanged = "style_changed"
        case flagForced = "flag_forced"
        case freeChanges = "free_changes"
        case unknownOrigin = "unknown_origin"
    }

    public init(
        reviewedTransitions: Int = 0,
        styleChanged: Int = 0,
        flagForced: Int? = nil,
        freeChanges: Int? = nil,
        unknownOrigin: Int? = nil
    ) {
        self.reviewedTransitions = reviewedTransitions
        self.styleChanged = styleChanged
        self.flagForced = flagForced
        self.freeChanges = freeChanges
        self.unknownOrigin = unknownOrigin
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        reviewedTransitions = try c.decodeIfPresent(Int.self, forKey: .reviewedTransitions) ?? 0
        styleChanged = try c.decodeIfPresent(Int.self, forKey: .styleChanged) ?? 0
        flagForced = try c.decodeIfPresent(Int.self, forKey: .flagForced)
        freeChanges = try c.decodeIfPresent(Int.self, forKey: .freeChanges)
        unknownOrigin = try c.decodeIfPresent(Int.self, forKey: .unknownOrigin)
    }
}

public struct ListeningScore: Codable, Hashable, Sendable {
    public var total: Int
    public var netWins: Int
    public var ruleWins: Int
    public var ties: Int

    private enum CodingKeys: String, CodingKey {
        case total
        case netWins = "net_wins"
        case ruleWins = "rule_wins"
        case ties
    }

    public init(total: Int = 0, netWins: Int = 0, ruleWins: Int = 0, ties: Int = 0) {
        self.total = total
        self.netWins = netWins
        self.ruleWins = ruleWins
        self.ties = ties
    }
}

public struct ListeningSummary: Codable, Hashable, Sendable {
    public var all: ListeningScore
    public var modelPath: String?
    public var model: ListeningScore?

    private enum CodingKeys: String, CodingKey {
        case all
        case modelPath = "model_path"
        case model
    }
}

public struct AbTestClip: Codable, Hashable, Sendable {
    public var audioUrl: String
    public var totalDurationSec: Double
    public var transitionStartSec: Double
    public var transitionEndSec: Double

    private enum CodingKeys: String, CodingKey {
        case audioUrl = "audio_url"
        case totalDurationSec = "total_duration_sec"
        case transitionStartSec = "transition_start_sec"
        case transitionEndSec = "transition_end_sec"
    }
}

public enum AbTestData: Codable, Hashable, Sendable {
    case sameStyle(style: TransitionStyle, styleTitle: String)
    case pair(
        testId: String,
        transitionIndex: Int,
        fromName: String,
        toName: String,
        a: AbTestClip,
        b: AbTestClip
    )

    private enum CodingKeys: String, CodingKey {
        case sameStyle = "same_style"
        case style
        case styleTitle = "style_title"
        case testId = "test_id"
        case transitionIndex = "transition_index"
        case fromName = "from_name"
        case toName = "to_name"
        case a
        case b
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let isSame = try c.decode(Bool.self, forKey: .sameStyle)
        if isSame {
            let rawStyle = try c.decodeIfPresent(String.self, forKey: .style) ?? "bass_swap"
            let style = TransitionStyle(rawValue: rawStyle) ?? .bass_swap
            let title = try c.decodeIfPresent(String.self, forKey: .styleTitle) ?? style.rawValue
            self = .sameStyle(style: style, styleTitle: title)
        } else {
            let testId = try c.decode(String.self, forKey: .testId)
            let idx = try c.decodeIfPresent(Int.self, forKey: .transitionIndex) ?? 0
            let fromName = try c.decodeIfPresent(String.self, forKey: .fromName) ?? ""
            let toName = try c.decodeIfPresent(String.self, forKey: .toName) ?? ""
            let a = try c.decode(AbTestClip.self, forKey: .a)
            let b = try c.decode(AbTestClip.self, forKey: .b)
            self = .pair(testId: testId, transitionIndex: idx, fromName: fromName, toName: toName, a: a, b: b)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .sameStyle(let style, let styleTitle):
            try c.encode(true, forKey: .sameStyle)
            try c.encode(style, forKey: .style)
            try c.encode(styleTitle, forKey: .styleTitle)
        case .pair(let testId, let transitionIndex, let fromName, let toName, let a, let b):
            try c.encode(false, forKey: .sameStyle)
            try c.encode(testId, forKey: .testId)
            try c.encode(transitionIndex, forKey: .transitionIndex)
            try c.encode(fromName, forKey: .fromName)
            try c.encode(toName, forKey: .toName)
            try c.encode(a, forKey: .a)
            try c.encode(b, forKey: .b)
        }
    }
}

public enum AbVoteChoice: String, Codable, CaseIterable, Hashable, Sendable {
    case a
    case b
    case same
}

public enum AbWinner: String, Codable, Hashable, Sendable {
    case rule
    case net
    case tie
}

public enum AbSlotIdentity: String, Codable, Hashable, Sendable {
    case rule
    case net
}

public struct AbVoteResult: Codable, Hashable, Sendable {
    public var winner: AbWinner
    public var aIs: AbSlotIdentity
    public var bIs: AbSlotIdentity
    public var ruleStyle: TransitionStyle
    public var netStyle: TransitionStyle
    public var ruleStyleTitle: String
    public var netStyleTitle: String
    public var listeningTests: ListeningSummary

    private enum CodingKeys: String, CodingKey {
        case winner
        case aIs = "a_is"
        case bIs = "b_is"
        case ruleStyle = "rule_style"
        case netStyle = "net_style"
        case ruleStyleTitle = "rule_style_title"
        case netStyleTitle = "net_style_title"
        case listeningTests = "listening_tests"
    }
}

public enum EpochSelectionMethod: String, Codable, Hashable, Sendable {
    case reviewed
    case rule_val
    case none
}

public enum ReviewedValidationScheme: String, Codable, Hashable, Sendable {
    case leave_one_pair_out
    case group_kfold
    case holdout
}

public struct TrainReportData: Codable, Hashable, Sendable {
    public var epochs: Int
    public var maxEpochs: Int?
    public var bestEpoch: Int?
    public var epochSelection: EpochSelectionMethod?
    public var selectionCurve: [Double]?
    public var initialLoss: Double
    public var finalLoss: Double
    public var styleAccuracy: Double
    public var valLoss: Double?
    public var valStyleAccuracy: Double?
    public var ruleValExamples: Int?
    public var ruleValPairs: Int?
    public var reviewedExamples: Int
    public var reviewedStyleChanged: Int
    public var reviewedSkipped: Int
    public var reviewedForced: Int?
    public var reviewedForcedExcluded: Int?
    public var reviewedFree: Int?
    public var reviewedUnknown: Int?
    public var reviewedValScheme: ReviewedValidationScheme?
    public var reviewedValFolds: Int?
    public var reviewedValExamples: Int
    public var reviewedValPairs: Int
    public var reviewedValNetAgreement: Double?
    public var reviewedValRuleAgreement: Double?
    public var reviewedValNetCi: [Double]?
    public var reviewedValRuleCi: [Double]?
    public var reviewedValBoth: Int?
    public var reviewedValNetOnly: Int?
    public var reviewedValRuleOnly: Int?
    public var reviewedValNeither: Int?
    public var classWeights: [String: Double]?
    public var checkpointPath: String

    private enum CodingKeys: String, CodingKey {
        case epochs
        case maxEpochs = "max_epochs"
        case bestEpoch = "best_epoch"
        case epochSelection = "epoch_selection"
        case selectionCurve = "selection_curve"
        case initialLoss = "initial_loss"
        case finalLoss = "final_loss"
        case styleAccuracy = "style_accuracy"
        case valLoss = "val_loss"
        case valStyleAccuracy = "val_style_accuracy"
        case ruleValExamples = "rule_val_examples"
        case ruleValPairs = "rule_val_pairs"
        case reviewedExamples = "reviewed_examples"
        case reviewedStyleChanged = "reviewed_style_changed"
        case reviewedSkipped = "reviewed_skipped"
        case reviewedForced = "reviewed_forced"
        case reviewedForcedExcluded = "reviewed_forced_excluded"
        case reviewedFree = "reviewed_free"
        case reviewedUnknown = "reviewed_unknown"
        case reviewedValScheme = "reviewed_val_scheme"
        case reviewedValFolds = "reviewed_val_folds"
        case reviewedValExamples = "reviewed_val_examples"
        case reviewedValPairs = "reviewed_val_pairs"
        case reviewedValNetAgreement = "reviewed_val_net_agreement"
        case reviewedValRuleAgreement = "reviewed_val_rule_agreement"
        case reviewedValNetCi = "reviewed_val_net_ci"
        case reviewedValRuleCi = "reviewed_val_rule_ci"
        case reviewedValBoth = "reviewed_val_both"
        case reviewedValNetOnly = "reviewed_val_net_only"
        case reviewedValRuleOnly = "reviewed_val_rule_only"
        case reviewedValNeither = "reviewed_val_neither"
        case classWeights = "class_weights"
        case checkpointPath = "checkpoint_path"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        epochs = try c.decodeIfPresent(Int.self, forKey: .epochs) ?? 0
        maxEpochs = try c.decodeIfPresent(Int.self, forKey: .maxEpochs)
        bestEpoch = try c.decodeIfPresent(Int.self, forKey: .bestEpoch)
        if let rawSel = try c.decodeIfPresent(String.self, forKey: .epochSelection) {
            epochSelection = EpochSelectionMethod(rawValue: rawSel)
        } else {
            epochSelection = nil
        }
        selectionCurve = try c.decodeIfPresent([Double].self, forKey: .selectionCurve)
        initialLoss = try c.decodeIfPresent(Double.self, forKey: .initialLoss) ?? 0
        finalLoss = try c.decodeIfPresent(Double.self, forKey: .finalLoss) ?? 0
        styleAccuracy = try c.decodeIfPresent(Double.self, forKey: .styleAccuracy) ?? 0
        valLoss = try c.decodeIfPresent(Double.self, forKey: .valLoss)
        valStyleAccuracy = try c.decodeIfPresent(Double.self, forKey: .valStyleAccuracy)
        ruleValExamples = try c.decodeIfPresent(Int.self, forKey: .ruleValExamples)
        ruleValPairs = try c.decodeIfPresent(Int.self, forKey: .ruleValPairs)
        reviewedExamples = try c.decodeIfPresent(Int.self, forKey: .reviewedExamples) ?? 0
        reviewedStyleChanged = try c.decodeIfPresent(Int.self, forKey: .reviewedStyleChanged) ?? 0
        reviewedSkipped = try c.decodeIfPresent(Int.self, forKey: .reviewedSkipped) ?? 0
        reviewedForced = try c.decodeIfPresent(Int.self, forKey: .reviewedForced)
        reviewedForcedExcluded = try c.decodeIfPresent(Int.self, forKey: .reviewedForcedExcluded)
        reviewedFree = try c.decodeIfPresent(Int.self, forKey: .reviewedFree)
        reviewedUnknown = try c.decodeIfPresent(Int.self, forKey: .reviewedUnknown)
        if let rawScheme = try c.decodeIfPresent(String.self, forKey: .reviewedValScheme) {
            reviewedValScheme = ReviewedValidationScheme(rawValue: rawScheme)
        } else {
            reviewedValScheme = nil
        }
        reviewedValFolds = try c.decodeIfPresent(Int.self, forKey: .reviewedValFolds)
        reviewedValExamples = try c.decodeIfPresent(Int.self, forKey: .reviewedValExamples) ?? 0
        reviewedValPairs = try c.decodeIfPresent(Int.self, forKey: .reviewedValPairs) ?? 0
        reviewedValNetAgreement = try c.decodeIfPresent(Double.self, forKey: .reviewedValNetAgreement)
        reviewedValRuleAgreement = try c.decodeIfPresent(Double.self, forKey: .reviewedValRuleAgreement)
        reviewedValNetCi = try c.decodeIfPresent([Double].self, forKey: .reviewedValNetCi)
        reviewedValRuleCi = try c.decodeIfPresent([Double].self, forKey: .reviewedValRuleCi)
        reviewedValBoth = try c.decodeIfPresent(Int.self, forKey: .reviewedValBoth)
        reviewedValNetOnly = try c.decodeIfPresent(Int.self, forKey: .reviewedValNetOnly)
        reviewedValRuleOnly = try c.decodeIfPresent(Int.self, forKey: .reviewedValRuleOnly)
        reviewedValNeither = try c.decodeIfPresent(Int.self, forKey: .reviewedValNeither)
        classWeights = try c.decodeIfPresent([String: Double].self, forKey: .classWeights)
        checkpointPath = try c.decodeIfPresent(String.self, forKey: .checkpointPath) ?? ""
    }
}

// MARK: - Tarefas (Jobs), Saúde & Projetos

public enum JobStatusValue: String, Codable, Hashable, Sendable {
    case queued
    case running
    case done
    case error
    case cancelled
}

public struct JobStatus: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var kind: String
    public var status: JobStatusValue
    public var progress: Double
    public var message: String
    public var logs: [String]
    public var extra: [String: AnyCodable]
    public var result: AnyCodable?
    public var error: String?
    public var cancelRequested: Bool?

    private enum CodingKeys: String, CodingKey {
        case id
        case kind
        case status
        case progress
        case message
        case logs
        case extra
        case result
        case error
        case cancelRequested = "cancel_requested"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? ""
        let rawStatus = try c.decodeIfPresent(String.self, forKey: .status) ?? "queued"
        status = JobStatusValue(rawValue: rawStatus) ?? .queued
        progress = try c.decodeIfPresent(Double.self, forKey: .progress) ?? 0
        message = try c.decodeIfPresent(String.self, forKey: .message) ?? ""
        logs = try c.decodeIfPresent([String].self, forKey: .logs) ?? []
        extra = try c.decodeIfPresent([String: AnyCodable].self, forKey: .extra) ?? [:]
        result = try c.decodeIfPresent(AnyCodable.self, forKey: .result)
        error = try c.decodeIfPresent(String.self, forKey: .error)
        cancelRequested = try c.decodeIfPresent(Bool.self, forKey: .cancelRequested)
    }

    public var isActive: Bool {
        status == .queued || status == .running
    }
}

public struct LlmModelOption: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var note: String
}

public enum KeySourceKind: String, Codable, Hashable, Sendable {
    case saved
    case env
    case oidc
    case none
}

public struct LlmReviewHealth: Codable, Hashable, Sendable {
    public var available: Bool
    public var provider: String
    public var configured: Bool
    public var envVar: String
    public var keySource: KeySourceKind?
    public var keyHint: String?
    public var hasSavedKey: Bool?
    public var defaultModel: String
    public var suggestedModels: [LlmModelOption]

    private enum CodingKeys: String, CodingKey {
        case available
        case provider
        case configured
        case envVar = "env_var"
        case keySource = "key_source"
        case keyHint = "key_hint"
        case hasSavedKey = "has_saved_key"
        case defaultModel = "default_model"
        case suggestedModels = "suggested_models"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        available = try c.decodeIfPresent(Bool.self, forKey: .available) ?? false
        provider = try c.decodeIfPresent(String.self, forKey: .provider) ?? ""
        configured = try c.decodeIfPresent(Bool.self, forKey: .configured) ?? false
        envVar = try c.decodeIfPresent(String.self, forKey: .envVar) ?? "AI_GATEWAY_API_KEY"
        if let rawSource = try c.decodeIfPresent(String.self, forKey: .keySource) {
            keySource = KeySourceKind(rawValue: rawSource)
        } else {
            keySource = nil
        }
        keyHint = try c.decodeIfPresent(String.self, forKey: .keyHint)
        hasSavedKey = try c.decodeIfPresent(Bool.self, forKey: .hasSavedKey)
        defaultModel = try c.decodeIfPresent(String.self, forKey: .defaultModel) ?? "anthropic/claude-sonnet-5.5"
        suggestedModels = try c.decodeIfPresent([LlmModelOption].self, forKey: .suggestedModels) ?? []
    }
}

public struct HealthInfo: Codable, Hashable, Sendable {
    public var status: String
    public var version: String
    public var device: String
    public var studioRoot: String
    public var workspace: String
    public var activeProjectId: String?
    public var hasFfmpeg: Bool
    public var styles: [TransitionStyle]
    public var effects: [EffectKind]
    public var mixModes: [MixMode]?
    public var creativityLevels: [CreativityLevel]?
    public var llmReview: LlmReviewHealth?

    private enum CodingKeys: String, CodingKey {
        case status
        case version
        case device
        case studioRoot = "studio_root"
        case workspace
        case activeProjectId = "active_project_id"
        case hasFfmpeg = "has_ffmpeg"
        case styles
        case effects
        case mixModes = "mix_modes"
        case creativityLevels = "creativity_levels"
        case llmReview = "llm_review"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        status = try c.decodeIfPresent(String.self, forKey: .status) ?? "ok"
        version = try c.decodeIfPresent(String.self, forKey: .version) ?? ""
        device = try c.decodeIfPresent(String.self, forKey: .device) ?? "cpu"
        studioRoot = try c.decodeIfPresent(String.self, forKey: .studioRoot) ?? ""
        workspace = try c.decodeIfPresent(String.self, forKey: .workspace) ?? ""
        activeProjectId = try c.decodeIfPresent(String.self, forKey: .activeProjectId)
        hasFfmpeg = try c.decodeIfPresent(Bool.self, forKey: .hasFfmpeg) ?? false
        let rawStyles = try c.decodeIfPresent([String].self, forKey: .styles) ?? []
        styles = rawStyles.compactMap(TransitionStyle.init(rawValue:))
        let rawEffects = try c.decodeIfPresent([String].self, forKey: .effects) ?? []
        effects = rawEffects.compactMap(EffectKind.init(rawValue:))
        if let rawModes = try c.decodeIfPresent([String].self, forKey: .mixModes) {
            mixModes = rawModes.compactMap(MixMode.init(rawValue:))
        } else {
            mixModes = nil
        }
        if let rawCre = try c.decodeIfPresent([String].self, forKey: .creativityLevels) {
            creativityLevels = rawCre.compactMap(CreativityLevel.init(rawValue:))
        } else {
            creativityLevels = nil
        }
        llmReview = try c.decodeIfPresent(LlmReviewHealth.self, forKey: .llmReview)
    }
}

public struct ProjectUiState: Codable, Hashable, Sendable {
    public var activeTab: StudioTab?
    public var selectedTrackId: String?
    public var mixSelection: MixSelection?

    private enum CodingKeys: String, CodingKey {
        case activeTab = "active_tab"
        case selectedTrackId = "selected_track_id"
        case mixSelection = "mix_selection"
    }

    public init(
        activeTab: StudioTab? = nil,
        selectedTrackId: String? = nil,
        mixSelection: MixSelection? = nil
    ) {
        self.activeTab = activeTab
        self.selectedTrackId = selectedTrackId
        self.mixSelection = mixSelection
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawTab = try c.decodeIfPresent(String.self, forKey: .activeTab)
        activeTab = StudioTab.from(rawOrLegacy: rawTab)
        selectedTrackId = try c.decodeIfPresent(String.self, forKey: .selectedTrackId)
        mixSelection = try c.decodeIfPresent(MixSelection.self, forKey: .mixSelection)
    }
}

public struct ProjectSummary: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var name: String
    public var description: String
    public var path: String
    public var isManaged: Bool
    public var exists: Bool
    public var isActive: Bool
    public var trackCount: Int
    public var hasPlan: Bool
    public var transitionCount: Int
    public var estimatedDurationSec: Double?
    public var hasRender: Bool
    public var reviewScore: Double?
    public var createdAt: Double
    public var updatedAt: Double
    public var lastOpenedAt: Double

    private enum CodingKeys: String, CodingKey {
        case id
        case name
        case description
        case path
        case isManaged = "is_managed"
        case exists
        case isActive = "is_active"
        case trackCount = "track_count"
        case hasPlan = "has_plan"
        case transitionCount = "transition_count"
        case estimatedDurationSec = "estimated_duration_sec"
        case hasRender = "has_render"
        case reviewScore = "review_score"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case lastOpenedAt = "last_opened_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        path = try c.decodeIfPresent(String.self, forKey: .path) ?? ""
        isManaged = try c.decodeIfPresent(Bool.self, forKey: .isManaged) ?? true
        exists = try c.decodeIfPresent(Bool.self, forKey: .exists) ?? true
        isActive = try c.decodeIfPresent(Bool.self, forKey: .isActive) ?? false
        trackCount = try c.decodeIfPresent(Int.self, forKey: .trackCount) ?? 0
        hasPlan = try c.decodeIfPresent(Bool.self, forKey: .hasPlan) ?? false
        transitionCount = try c.decodeIfPresent(Int.self, forKey: .transitionCount) ?? 0
        estimatedDurationSec = try c.decodeIfPresent(Double.self, forKey: .estimatedDurationSec)
        hasRender = try c.decodeIfPresent(Bool.self, forKey: .hasRender) ?? false
        reviewScore = try c.decodeIfPresent(Double.self, forKey: .reviewScore)
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt) ?? 0
        updatedAt = try c.decodeIfPresent(Double.self, forKey: .updatedAt) ?? 0
        lastOpenedAt = try c.decodeIfPresent(Double.self, forKey: .lastOpenedAt) ?? 0
    }
}

public struct StudioSnapshot: Codable, Hashable, Sendable {
    public var version: String
    public var studioRoot: String
    public var workspace: String
    public var project: ProjectSummary
    public var projects: [ProjectSummary]
    public var activeModelPath: String?
    public var uiState: ProjectUiState
    public var missingFiles: [String]
    public var tracks: [TrackSummary]
    public var plan: MixPlanData?
    public var lastRender: RenderResultData?
    public var lastReview: ReviewReportData?
    public var pendingReview: PendingReviewData?
    public var fxPreview: FxPreviewData?
    public var models: [ModelInfo]
    public var jobs: [JobStatus]
    public var trainHistory: [TrainEpochPoint]
    public var lastTrain: TrainReportData?
    public var trainingData: TrainingDataSummary
    public var listeningTests: ListeningSummary?

    private enum CodingKeys: String, CodingKey {
        case version
        case studioRoot = "studio_root"
        case workspace
        case project
        case projects
        case activeModelPath = "active_model_path"
        case uiState = "ui_state"
        case missingFiles = "missing_files"
        case tracks
        case plan
        case lastRender = "last_render"
        case lastReview = "last_review"
        case pendingReview = "pending_review"
        case fxPreview = "fx_preview"
        case models
        case jobs
        case trainHistory = "train_history"
        case lastTrain = "last_train"
        case trainingData = "training_data"
        case listeningTests = "listening_tests"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decodeIfPresent(String.self, forKey: .version) ?? ""
        studioRoot = try c.decodeIfPresent(String.self, forKey: .studioRoot) ?? ""
        workspace = try c.decodeIfPresent(String.self, forKey: .workspace) ?? ""
        project = try c.decode(ProjectSummary.self, forKey: .project)
        projects = try c.decodeIfPresent([ProjectSummary].self, forKey: .projects) ?? []
        activeModelPath = try c.decodeIfPresent(String.self, forKey: .activeModelPath)
        uiState = try c.decodeIfPresent(ProjectUiState.self, forKey: .uiState) ?? ProjectUiState()
        missingFiles = try c.decodeIfPresent([String].self, forKey: .missingFiles) ?? []
        tracks = try c.decodeIfPresent([TrackSummary].self, forKey: .tracks) ?? []
        plan = try c.decodeIfPresent(MixPlanData.self, forKey: .plan)
        lastRender = try c.decodeIfPresent(RenderResultData.self, forKey: .lastRender)
        lastReview = try c.decodeIfPresent(ReviewReportData.self, forKey: .lastReview)
        pendingReview = try c.decodeIfPresent(PendingReviewData.self, forKey: .pendingReview)
        fxPreview = try c.decodeIfPresent(FxPreviewData.self, forKey: .fxPreview)
        models = try c.decodeIfPresent([ModelInfo].self, forKey: .models) ?? []
        jobs = try c.decodeIfPresent([JobStatus].self, forKey: .jobs) ?? []
        trainHistory = try c.decodeIfPresent([TrainEpochPoint].self, forKey: .trainHistory) ?? []
        lastTrain = try c.decodeIfPresent(TrainReportData.self, forKey: .lastTrain)
        trainingData = try c.decodeIfPresent(TrainingDataSummary.self, forKey: .trainingData) ?? TrainingDataSummary()
        listeningTests = try c.decodeIfPresent(ListeningSummary.self, forKey: .listeningTests)
    }

    public init(
        version: String,
        studioRoot: String,
        workspace: String,
        project: ProjectSummary,
        projects: [ProjectSummary],
        activeModelPath: String?,
        uiState: ProjectUiState,
        missingFiles: [String],
        tracks: [TrackSummary],
        plan: MixPlanData?,
        lastRender: RenderResultData?,
        lastReview: ReviewReportData?,
        pendingReview: PendingReviewData?,
        fxPreview: FxPreviewData?,
        models: [ModelInfo],
        jobs: [JobStatus],
        trainHistory: [TrainEpochPoint],
        lastTrain: TrainReportData?,
        trainingData: TrainingDataSummary,
        listeningTests: ListeningSummary?
    ) {
        self.version = version
        self.studioRoot = studioRoot
        self.workspace = workspace
        self.project = project
        self.projects = projects
        self.activeModelPath = activeModelPath
        self.uiState = uiState
        self.missingFiles = missingFiles
        self.tracks = tracks
        self.plan = plan
        self.lastRender = lastRender
        self.lastReview = lastReview
        self.pendingReview = pendingReview
        self.fxPreview = fxPreview
        self.models = models
        self.jobs = jobs
        self.trainHistory = trainHistory
        self.lastTrain = lastTrain
        self.trainingData = trainingData
        self.listeningTests = listeningTests
    }
}

public struct ProjectSnapshotResponse: Codable, Hashable, Sendable {
    public var snapshot: StudioSnapshot
    public var jobId: String?

    private enum CodingKeys: String, CodingKey {
        case jobId = "job_id"
    }

    public init(from decoder: Decoder) throws {
        snapshot = try StudioSnapshot(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        jobId = try c.decodeIfPresent(String.self, forKey: .jobId)
    }

    public func encode(to encoder: Encoder) throws {
        try snapshot.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(jobId, forKey: .jobId)
    }
}

// MARK: - Camelot Matrix

public enum CamelotLetter: String, Codable, Hashable, Sendable {
    case A
    case B
}

public struct CamelotTrackNode: Codable, Hashable, Sendable, Identifiable {
    public var trackId: String
    public var name: String
    public var bpm: Double
    public var key: String
    public var keyShort: String
    public var camelotNum: Int
    public var camelotLetter: CamelotLetter
    public var energy: Double

    public var id: String { trackId }

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case name
        case bpm
        case key
        case keyShort = "key_short"
        case camelotNum = "camelot_num"
        case camelotLetter = "camelot_letter"
        case energy
    }
}

public struct CamelotCompatiblePair: Codable, Hashable, Sendable, Identifiable {
    public var fromId: String
    public var toId: String
    public var score: Double
    public var relation: String
    public var pitchShift: Int

    public var id: String { "\(fromId)->\(toId)" }

    private enum CodingKeys: String, CodingKey {
        case fromId = "from_id"
        case toId = "to_id"
        case score
        case relation
        case pitchShift = "pitch_shift"
    }
}

public struct CamelotMatrixData: Codable, Hashable, Sendable {
    public var tracks: [CamelotTrackNode]
    public var compatiblePairs: [CamelotCompatiblePair]

    private enum CodingKeys: String, CodingKey {
        case tracks
        case compatiblePairs = "compatible_pairs"
    }

    public init(tracks: [CamelotTrackNode] = [], compatiblePairs: [CamelotCompatiblePair] = []) {
        self.tracks = tracks
        self.compatiblePairs = compatiblePairs
    }
}

// MARK: - Áudio & Console DJ

public enum AudioAccent: String, Codable, Hashable, Sendable {
    case cyan
    case coral
    case violet
    case mint
    case amber
}

public struct AudioSourceMeta: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var title: String
    public var subtitle: String
    public var url: String
    public var resolvedPath: String?
    public var badge: String?
    public var accent: AudioAccent?
    public var highlightStart: Double?
    public var highlightEnd: Double?
    public var bpm: Double?
    public var musicalKey: String?
    public var trackId: String?
    public var deckLabel: String?
    public var waveform: RgbWaveform?
    public var transitionSpans: [[Double]]?
    public var fromTitle: String?
    public var toTitle: String?

    public init(
        id: String,
        title: String,
        subtitle: String,
        url: String,
        resolvedPath: String? = nil,
        badge: String? = nil,
        accent: AudioAccent? = nil,
        highlightStart: Double? = nil,
        highlightEnd: Double? = nil,
        bpm: Double? = nil,
        musicalKey: String? = nil,
        trackId: String? = nil,
        deckLabel: String? = nil,
        waveform: RgbWaveform? = nil,
        transitionSpans: [[Double]]? = nil,
        fromTitle: String? = nil,
        toTitle: String? = nil
    ) {
        self.id = id
        self.title = title
        self.subtitle = subtitle
        self.url = url
        self.resolvedPath = resolvedPath
        self.badge = badge
        self.accent = accent
        self.highlightStart = highlightStart
        self.highlightEnd = highlightEnd
        self.bpm = bpm
        self.musicalKey = musicalKey
        self.trackId = trackId
        self.deckLabel = deckLabel
        self.waveform = waveform
        self.transitionSpans = transitionSpans
        self.fromTitle = fromTitle
        self.toTitle = toTitle
    }
}

public struct LoopRegion: Codable, Hashable, Sendable {
    public var start: Double
    public var end: Double
    public var label: String
    public var beats: Double?

    public init(start: Double, end: Double, label: String, beats: Double? = nil) {
        self.start = start
        self.end = end
        self.label = label
        self.beats = beats
    }
}

public enum EQBand: String, Codable, CaseIterable, Hashable, Sendable {
    case low
    case mid
    case high
}

public typealias EqBand = EQBand

public struct PlayerState: Codable, Hashable, Sendable {
    public var meta: AudioSourceMeta?
    public var playing: Bool
    public var loading: Bool
    public var currentTime: Double
    public var duration: Double
    public var volume: Double
    public var muted: Bool
    public var loop: Bool
    public var cuePoint: Double
    public var loopRegion: LoopRegion?
    public var pitchPct: Double
    public var keyLock: Bool
    public var eqLow: Double
    public var eqMid: Double
    public var eqHigh: Double
    public var killLow: Bool
    public var killMid: Bool
    public var killHigh: Bool
    public var filterKnob: Double

    public init(
        meta: AudioSourceMeta? = nil,
        playing: Bool = false,
        loading: Bool = false,
        currentTime: Double = 0,
        duration: Double = 0,
        volume: Double = 0.9,
        muted: Bool = false,
        loop: Bool = false,
        cuePoint: Double = 0,
        loopRegion: LoopRegion? = nil,
        pitchPct: Double = 0,
        keyLock: Bool = true,
        eqLow: Double = 0,
        eqMid: Double = 0,
        eqHigh: Double = 0,
        killLow: Bool = false,
        killMid: Bool = false,
        killHigh: Bool = false,
        filterKnob: Double = 0
    ) {
        self.meta = meta
        self.playing = playing
        self.loading = loading
        self.currentTime = currentTime
        self.duration = duration
        self.volume = volume
        self.muted = muted
        self.loop = loop
        self.cuePoint = cuePoint
        self.loopRegion = loopRegion
        self.pitchPct = pitchPct
        self.keyLock = keyLock
        self.eqLow = eqLow
        self.eqMid = eqMid
        self.eqHigh = eqHigh
        self.killLow = killLow
        self.killMid = killMid
        self.killHigh = killHigh
        self.filterKnob = filterKnob
    }
}

public enum DeckId: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case A = "A"
    case B = "B"

    public var id: String { rawValue }
    public var other: DeckId { self == .A ? .B : .A }
}

public enum ColorFxType: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case filter
    case crush
    case jet
    case noise

    public var id: String { rawValue }
}

public enum BeatFxType: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case echo
    case reverb
    case trans_gate
    case phaser
    case flanger
    case spiral

    public var id: String { rawValue }
}

public enum BeatFxTarget: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case A = "A"
    case B = "B"
    case MASTER = "MASTER"

    public var id: String { rawValue }
}

public enum CrossfaderCurve: String, Codable, CaseIterable, Hashable, Sendable, Identifiable {
    case smooth
    case club
    case scratch

    public var id: String { rawValue }
}

public enum DeckTrick: String, Codable, Hashable, Sendable {
    case backspin
    case brake
}

public struct HotCuePoint: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var label: String
    public var sec: Double
    public var beat: Double
    public var color: String

    public var id: Int { index }

    public init(index: Int, label: String, sec: Double, beat: Double, color: String) {
        self.index = index
        self.label = label
        self.sec = sec
        self.beat = beat
        self.color = color
    }
}

public struct DeckLoopState: Codable, Hashable, Sendable {
    public var startSec: Double
    public var endSec: Double
    public var beats: Double
    public var isSlipRoll: Bool

    public init(startSec: Double, endSec: Double, beats: Double, isSlipRoll: Bool) {
        self.startSec = startSec
        self.endSec = endSec
        self.beats = beats
        self.isSlipRoll = isSlipRoll
    }
}

public struct DeckState: Codable, Hashable, Sendable, Identifiable {
    public var id: DeckId
    public var trackId: String?
    public var title: String
    public var bpm: Double
    public var musicalKey: String
    public var duration: Double
    public var currentTime: Double
    public var playing: Bool
    public var loading: Bool
    public var cuePoint: Double
    public var pitchPct: Double
    public var fader: Double
    public var eqLow: Double
    public var eqMid: Double
    public var eqHigh: Double
    public var killLow: Bool
    public var killMid: Bool
    public var killHigh: Bool
    public var colorKnob: Double
    public var loop: DeckLoopState?
    public var hotCues: [HotCuePoint]
    public var waveform: RgbWaveform?
    public var beats: [Double]
    public var sections: [SectionInfo]
    public var drop: Int?
    public var trickActive: DeckTrick?

    public init(
        id: DeckId,
        trackId: String? = nil,
        title: String = "",
        bpm: Double = 124,
        musicalKey: String = "",
        duration: Double = 0,
        currentTime: Double = 0,
        playing: Bool = false,
        loading: Bool = false,
        cuePoint: Double = 0,
        pitchPct: Double = 0,
        fader: Double = 0.9,
        eqLow: Double = 0,
        eqMid: Double = 0,
        eqHigh: Double = 0,
        killLow: Bool = false,
        killMid: Bool = false,
        killHigh: Bool = false,
        colorKnob: Double = 0,
        loop: DeckLoopState? = nil,
        hotCues: [HotCuePoint] = [],
        waveform: RgbWaveform? = nil,
        beats: [Double] = [],
        sections: [SectionInfo] = [],
        drop: Int? = nil,
        trickActive: DeckTrick? = nil
    ) {
        self.id = id
        self.trackId = trackId
        self.title = title
        self.bpm = bpm
        self.musicalKey = musicalKey
        self.duration = duration
        self.currentTime = currentTime
        self.playing = playing
        self.loading = loading
        self.cuePoint = cuePoint
        self.pitchPct = pitchPct
        self.fader = fader
        self.eqLow = eqLow
        self.eqMid = eqMid
        self.eqHigh = eqHigh
        self.killLow = killLow
        self.killMid = killMid
        self.killHigh = killHigh
        self.colorKnob = colorKnob
        self.loop = loop
        self.hotCues = hotCues
        self.waveform = waveform
        self.beats = beats
        self.sections = sections
        self.drop = drop
        self.trickActive = trickActive
    }
}

public struct ConsoleState: Codable, Hashable, Sendable {
    public var decks: [DeckId: DeckState]
    public var crossfader: Double
    public var crossfaderCurve: CrossfaderCurve
    public var colorFxType: ColorFxType
    public var beatFxType: BeatFxType
    public var beatFxTarget: BeatFxTarget
    public var beatFxBeats: Double
    public var beatFxDepth: Double
    public var beatFxOn: Bool
    public var masterVolume: Double
    public var masterDeck: DeckId
    public var autoFading: Bool

    public init(
        decks: [DeckId: DeckState] = [.A: DeckState(id: .A), .B: DeckState(id: .B)],
        crossfader: Double = 0,
        crossfaderCurve: CrossfaderCurve = .smooth,
        colorFxType: ColorFxType = .filter,
        beatFxType: BeatFxType = .echo,
        beatFxTarget: BeatFxTarget = .MASTER,
        beatFxBeats: Double = 0.75,
        beatFxDepth: Double = 0.55,
        beatFxOn: Bool = false,
        masterVolume: Double = 0.9,
        masterDeck: DeckId = .A,
        autoFading: Bool = false
    ) {
        self.decks = decks
        self.crossfader = crossfader
        self.crossfaderCurve = crossfaderCurve
        self.colorFxType = colorFxType
        self.beatFxType = beatFxType
        self.beatFxTarget = beatFxTarget
        self.beatFxBeats = beatFxBeats
        self.beatFxDepth = beatFxDepth
        self.beatFxOn = beatFxOn
        self.masterVolume = masterVolume
        self.masterDeck = masterDeck
        self.autoFading = autoFading
    }
}

import Foundation

// MARK: - Auditoria de Mix

public enum IssueSeverity: String, Codable, Hashable, Sendable {
    case critical
    case warning
    case info
}

public struct AuditIssueData: Codable, Hashable, Sendable, Identifiable {
    public var severity: IssueSeverity
    public var target: String
    public var code: String
    public var message: String
    public var suggestion: String
    public var resolved: Bool

    public var id: String { "\(target)::\(code)::\(message)" }

    public init(
        severity: IssueSeverity,
        target: String,
        code: String,
        message: String,
        suggestion: String = "",
        resolved: Bool = false
    ) {
        self.severity = severity
        self.target = target
        self.code = code
        self.message = message
        self.suggestion = suggestion
        self.resolved = resolved
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawSev = try c.decodeIfPresent(String.self, forKey: .severity) ?? "info"
        severity = IssueSeverity(rawValue: rawSev) ?? .info
        target = try c.decodeIfPresent(String.self, forKey: .target) ?? "setlist"
        code = try c.decodeIfPresent(String.self, forKey: .code) ?? ""
        message = try c.decodeIfPresent(String.self, forKey: .message) ?? ""
        suggestion = try c.decodeIfPresent(String.self, forKey: .suggestion) ?? ""
        resolved = try c.decodeIfPresent(Bool.self, forKey: .resolved) ?? false
    }
}

public struct TrackAuditData: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var id: String
    public var name: String
    public var bpm: Double
    public var key: String
    public var effectiveKey: String
    public var pitchShiftSemitones: Int
    public var gainDb: Double
    public var lufs: Double
    public var meanEnergy: Double
    public var vocalDensity: Double
    public var cueIn: Int
    public var cueOut: Int
    public var totalBeats: Int
    public var beatsPerBar: Int
    public var downbeatPhase: Int
    public var cueInBarAligned: Bool
    public var cueOutBarAligned: Bool
    public var cueInSection: String
    public var cueOutSection: String
    public var soloStartBeat: Int
    public var soloEndBeat: Int
    public var soloBeats: Int
    public var playableBeats: Int
    public var playableSeconds: Double
    public var drop: Int?
    public var drops: [Int]?
    public var fxInSoloBounds: Bool

    private enum CodingKeys: String, CodingKey {
        case index
        case id
        case name
        case bpm
        case key
        case effectiveKey = "effective_key"
        case pitchShiftSemitones = "pitch_shift_semitones"
        case gainDb = "gain_db"
        case lufs
        case meanEnergy = "mean_energy"
        case vocalDensity = "vocal_density"
        case cueIn = "cue_in"
        case cueOut = "cue_out"
        case totalBeats = "total_beats"
        case beatsPerBar = "beats_per_bar"
        case downbeatPhase = "downbeat_phase"
        case cueInBarAligned = "cue_in_bar_aligned"
        case cueOutBarAligned = "cue_out_bar_aligned"
        case cueInSection = "cue_in_section"
        case cueOutSection = "cue_out_section"
        case soloStartBeat = "solo_start_beat"
        case soloEndBeat = "solo_end_beat"
        case soloBeats = "solo_beats"
        case playableBeats = "playable_beats"
        case playableSeconds = "playable_seconds"
        case drop
        case drops
        case fxInSoloBounds = "fx_in_solo_bounds"
    }
}

public struct TransitionAuditData: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var fromId: String
    public var toId: String
    public var fromName: String
    public var toName: String
    public var style: String
    public var beats: Int
    public var durationSeconds: Double
    public var tempoRamp: String
    public var useStems: Bool
    public var stemMode: String
    public var bpmA: Double
    public var bpmB: Double
    public var bpmDiffPct: Double
    public var keyA: String
    public var keyB: String
    public var effectiveKeyA: String
    public var effectiveKeyB: String
    public var camelotScore: Double
    public var camelotRelation: String
    public var recommendedPitchShiftB: Int
    public var vocalOverlap: Double
    public var vocalAMean: Double
    public var vocalBMean: Double
    public var harmonicClash: Double
    public var energyJump: Double
    public var sectionAOut: String
    public var sectionBIn: String
    public var hasCurves: Bool
    public var ddspLoss: Double
    public var baselineLoss: Double
    public var ddspImprovementPct: Double
    public var ddspLoudness: Double
    public var ddspBassClash: Double
    public var ddspVocalClash: Double
    public var ddspSpectralMasking: Double
    public var ddspBandBalance: Double
    public var ddspSmoothness: Double
    public var maxSimultaneousBass: Double
    public var fxBoundsOk: Bool
    public var score: Double

    public var id: String { "\(index)-\(fromId)-\(toId)" }

    private enum CodingKeys: String, CodingKey {
        case index
        case fromId = "from_id"
        case toId = "to_id"
        case fromName = "from_name"
        case toName = "to_name"
        case style
        case beats
        case durationSeconds = "duration_seconds"
        case tempoRamp = "tempo_ramp"
        case useStems = "use_stems"
        case stemMode = "stem_mode"
        case bpmA = "bpm_a"
        case bpmB = "bpm_b"
        case bpmDiffPct = "bpm_diff_pct"
        case keyA = "key_a"
        case keyB = "key_b"
        case effectiveKeyA = "effective_key_a"
        case effectiveKeyB = "effective_key_b"
        case camelotScore = "camelot_score"
        case camelotRelation = "camelot_relation"
        case recommendedPitchShiftB = "recommended_pitch_shift_b"
        case vocalOverlap = "vocal_overlap"
        case vocalAMean = "vocal_a_mean"
        case vocalBMean = "vocal_b_mean"
        case harmonicClash = "harmonic_clash"
        case energyJump = "energy_jump"
        case sectionAOut = "section_a_out"
        case sectionBIn = "section_b_in"
        case hasCurves = "has_curves"
        case ddspLoss = "ddsp_loss"
        case baselineLoss = "baseline_loss"
        case ddspImprovementPct = "ddsp_improvement_pct"
        case ddspLoudness = "ddsp_loudness"
        case ddspBassClash = "ddsp_bass_clash"
        case ddspVocalClash = "ddsp_vocal_clash"
        case ddspSpectralMasking = "ddsp_spectral_masking"
        case ddspBandBalance = "ddsp_band_balance"
        case ddspSmoothness = "ddsp_smoothness"
        case maxSimultaneousBass = "max_simultaneous_bass"
        case fxBoundsOk = "fx_bounds_ok"
        case score
    }
}

public struct MixAuditData: Codable, Hashable, Sendable {
    public var overallScore: Double
    public var energyArc: String
    public var arcAdherenceScore: Double
    public var averageHarmonicCompat: Double
    public var averageBpmCompat: Double
    public var averageTransitionScore: Double
    public var estimatedDurationSeconds: Double
    public var criticalCount: Int
    public var warningCount: Int
    public var infoCount: Int
    public var tracks: [TrackAuditData]?
    public var transitions: [TransitionAuditData]?
    public var issues: [AuditIssueData]

    private enum CodingKeys: String, CodingKey {
        case overallScore = "overall_score"
        case energyArc = "energy_arc"
        case arcAdherenceScore = "arc_adherence_score"
        case averageHarmonicCompat = "average_harmonic_compat"
        case averageBpmCompat = "average_bpm_compat"
        case averageTransitionScore = "average_transition_score"
        case estimatedDurationSeconds = "estimated_duration_seconds"
        case criticalCount = "critical_count"
        case warningCount = "warning_count"
        case infoCount = "info_count"
        case tracks
        case transitions
        case issues
    }

    public init(
        overallScore: Double = 0,
        energyArc: String = "warmup_peak_cooldown",
        arcAdherenceScore: Double = 0,
        averageHarmonicCompat: Double = 0,
        averageBpmCompat: Double = 0,
        averageTransitionScore: Double = 0,
        estimatedDurationSeconds: Double = 0,
        criticalCount: Int = 0,
        warningCount: Int = 0,
        infoCount: Int = 0,
        tracks: [TrackAuditData]? = nil,
        transitions: [TransitionAuditData]? = nil,
        issues: [AuditIssueData] = []
    ) {
        self.overallScore = overallScore
        self.energyArc = energyArc
        self.arcAdherenceScore = arcAdherenceScore
        self.averageHarmonicCompat = averageHarmonicCompat
        self.averageBpmCompat = averageBpmCompat
        self.averageTransitionScore = averageTransitionScore
        self.estimatedDurationSeconds = estimatedDurationSeconds
        self.criticalCount = criticalCount
        self.warningCount = warningCount
        self.infoCount = infoCount
        self.tracks = tracks
        self.transitions = transitions
        self.issues = issues
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        overallScore = try c.decodeIfPresent(Double.self, forKey: .overallScore) ?? 0
        energyArc = try c.decodeIfPresent(String.self, forKey: .energyArc) ?? "warmup_peak_cooldown"
        arcAdherenceScore = try c.decodeIfPresent(Double.self, forKey: .arcAdherenceScore) ?? 0
        averageHarmonicCompat = try c.decodeIfPresent(Double.self, forKey: .averageHarmonicCompat) ?? 0
        averageBpmCompat = try c.decodeIfPresent(Double.self, forKey: .averageBpmCompat) ?? 0
        averageTransitionScore = try c.decodeIfPresent(Double.self, forKey: .averageTransitionScore) ?? 0
        estimatedDurationSeconds = try c.decodeIfPresent(Double.self, forKey: .estimatedDurationSeconds) ?? 0
        criticalCount = try c.decodeIfPresent(Int.self, forKey: .criticalCount) ?? 0
        warningCount = try c.decodeIfPresent(Int.self, forKey: .warningCount) ?? 0
        infoCount = try c.decodeIfPresent(Int.self, forKey: .infoCount) ?? 0
        tracks = try c.decodeIfPresent([TrackAuditData].self, forKey: .tracks)
        transitions = try c.decodeIfPresent([TransitionAuditData].self, forKey: .transitions)
        issues = try c.decodeIfPresent([AuditIssueData].self, forKey: .issues) ?? []
    }
}

// MARK: - Revisão por IA & Transcrições LLM

public struct ReviewChangeData: Codable, Hashable, Sendable, Identifiable {
    public var step: Int
    public var tool: String
    public var target: String
    public var summary: String
    public var reason: String
    public var scoreBefore: Double
    public var scoreAfter: Double
    public var metricsBefore: [String: AnyCodable]
    public var metricsAfter: [String: AnyCodable]
    public var pair: [String]?
    public var styleBefore: String?
    public var styleAfter: String?
    public var issueCodes: [String]?

    public var id: String { "\(step)-\(tool)-\(target)" }

    private enum CodingKeys: String, CodingKey {
        case step
        case tool
        case target
        case summary
        case reason
        case scoreBefore = "score_before"
        case scoreAfter = "score_after"
        case metricsBefore = "metrics_before"
        case metricsAfter = "metrics_after"
        case pair
        case styleBefore = "style_before"
        case styleAfter = "style_after"
        case issueCodes = "issue_codes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        step = try c.decodeIfPresent(Int.self, forKey: .step) ?? 0
        tool = try c.decodeIfPresent(String.self, forKey: .tool) ?? ""
        target = try c.decodeIfPresent(String.self, forKey: .target) ?? ""
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        reason = try c.decodeIfPresent(String.self, forKey: .reason) ?? ""
        scoreBefore = try c.decodeIfPresent(Double.self, forKey: .scoreBefore) ?? 0
        scoreAfter = try c.decodeIfPresent(Double.self, forKey: .scoreAfter) ?? 0
        metricsBefore = try c.decodeIfPresent([String: AnyCodable].self, forKey: .metricsBefore) ?? [:]
        metricsAfter = try c.decodeIfPresent([String: AnyCodable].self, forKey: .metricsAfter) ?? [:]
        pair = try c.decodeIfPresent([String].self, forKey: .pair)
        styleBefore = try c.decodeIfPresent(String.self, forKey: .styleBefore)
        styleAfter = try c.decodeIfPresent(String.self, forKey: .styleAfter)
        issueCodes = try c.decodeIfPresent([String].self, forKey: .issueCodes)
    }
}

public enum ReviewVerdict: String, Codable, Hashable, Sendable {
    case impeccable
    case improved
    case approved
    case needs_attention
}

public struct TokenUsage: Codable, Hashable, Sendable {
    public var inputTokens: Int?
    public var outputTokens: Int?
    public var totalTokens: Int?
    public var reasoningTokens: Int?
    public var cacheReadTokens: Int?
    public var cacheWriteTokens: Int?

    private enum CodingKeys: String, CodingKey {
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case totalTokens = "total_tokens"
        case reasoningTokens = "reasoning_tokens"
        case cacheReadTokens = "cache_read_tokens"
        case cacheWriteTokens = "cache_write_tokens"
    }

    public init(
        inputTokens: Int? = nil,
        outputTokens: Int? = nil,
        totalTokens: Int? = nil,
        reasoningTokens: Int? = nil,
        cacheReadTokens: Int? = nil,
        cacheWriteTokens: Int? = nil
    ) {
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.totalTokens = totalTokens
        self.reasoningTokens = reasoningTokens
        self.cacheReadTokens = cacheReadTokens
        self.cacheWriteTokens = cacheWriteTokens
    }
}

public struct ReviewReportData: Codable, Hashable, Sendable {
    public var reviewId: String?
    public var createdAt: Double?
    public var durationSeconds: Double?
    public var userInstructions: String?
    public var savedLogPath: String?
    public var savedMarkdownPath: String?
    public var assistantMessagesCount: Int?
    public var toolCallsCount: Int?
    public var hasReasoning: Bool?
    public var modelId: String
    public var verdict: ReviewVerdict
    public var summary: String
    public var highlights: [String]
    public var remainingRecommendations: [String]
    public var scoreBefore: Double
    public var scoreAfter: Double
    public var scoreDelta: Double
    public var criticalBefore: Int
    public var criticalAfter: Int
    public var warningBefore: Int
    public var warningAfter: Int
    public var auditBefore: MixAuditData
    public var auditAfter: MixAuditData
    public var issuesBefore: [AuditIssueData]
    public var issuesAfter: [AuditIssueData]
    public var changes: [ReviewChangeData]
    public var trainingExamplesSaved: Int?
    public var turnsUsed: Int
    public var usage: TokenUsage
    public var notesAdded: [String]

    private enum CodingKeys: String, CodingKey {
        case reviewId = "review_id"
        case createdAt = "created_at"
        case durationSeconds = "duration_seconds"
        case userInstructions = "user_instructions"
        case savedLogPath = "saved_log_path"
        case savedMarkdownPath = "saved_markdown_path"
        case assistantMessagesCount = "assistant_messages_count"
        case toolCallsCount = "tool_calls_count"
        case hasReasoning = "has_reasoning"
        case modelId = "model_id"
        case verdict
        case summary
        case highlights
        case remainingRecommendations = "remaining_recommendations"
        case scoreBefore = "score_before"
        case scoreAfter = "score_after"
        case scoreDelta = "score_delta"
        case criticalBefore = "critical_before"
        case criticalAfter = "critical_after"
        case warningBefore = "warning_before"
        case warningAfter = "warning_after"
        case auditBefore = "audit_before"
        case auditAfter = "audit_after"
        case issuesBefore = "issues_before"
        case issuesAfter = "issues_after"
        case changes
        case trainingExamplesSaved = "training_examples_saved"
        case turnsUsed = "turns_used"
        case usage
        case notesAdded = "notes_added"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        reviewId = try c.decodeIfPresent(String.self, forKey: .reviewId)
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt)
        durationSeconds = try c.decodeIfPresent(Double.self, forKey: .durationSeconds)
        userInstructions = try c.decodeIfPresent(String.self, forKey: .userInstructions)
        savedLogPath = try c.decodeIfPresent(String.self, forKey: .savedLogPath)
        savedMarkdownPath = try c.decodeIfPresent(String.self, forKey: .savedMarkdownPath)
        assistantMessagesCount = try c.decodeIfPresent(Int.self, forKey: .assistantMessagesCount)
        toolCallsCount = try c.decodeIfPresent(Int.self, forKey: .toolCallsCount)
        hasReasoning = try c.decodeIfPresent(Bool.self, forKey: .hasReasoning)
        modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        let rawVerdict = try c.decodeIfPresent(String.self, forKey: .verdict) ?? "approved"
        verdict = ReviewVerdict(rawValue: rawVerdict) ?? .approved
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        highlights = try c.decodeIfPresent([String].self, forKey: .highlights) ?? []
        remainingRecommendations = try c.decodeIfPresent([String].self, forKey: .remainingRecommendations) ?? []
        scoreBefore = try c.decodeIfPresent(Double.self, forKey: .scoreBefore) ?? 0
        scoreAfter = try c.decodeIfPresent(Double.self, forKey: .scoreAfter) ?? 0
        scoreDelta = try c.decodeIfPresent(Double.self, forKey: .scoreDelta) ?? 0
        criticalBefore = try c.decodeIfPresent(Int.self, forKey: .criticalBefore) ?? 0
        criticalAfter = try c.decodeIfPresent(Int.self, forKey: .criticalAfter) ?? 0
        warningBefore = try c.decodeIfPresent(Int.self, forKey: .warningBefore) ?? 0
        warningAfter = try c.decodeIfPresent(Int.self, forKey: .warningAfter) ?? 0
        auditBefore = try c.decodeIfPresent(MixAuditData.self, forKey: .auditBefore) ?? MixAuditData()
        auditAfter = try c.decodeIfPresent(MixAuditData.self, forKey: .auditAfter) ?? MixAuditData()
        issuesBefore = try c.decodeIfPresent([AuditIssueData].self, forKey: .issuesBefore) ?? []
        issuesAfter = try c.decodeIfPresent([AuditIssueData].self, forKey: .issuesAfter) ?? []
        changes = try c.decodeIfPresent([ReviewChangeData].self, forKey: .changes) ?? []
        trainingExamplesSaved = try c.decodeIfPresent(Int.self, forKey: .trainingExamplesSaved)
        turnsUsed = try c.decodeIfPresent(Int.self, forKey: .turnsUsed) ?? 0
        usage = try c.decodeIfPresent(TokenUsage.self, forKey: .usage) ?? TokenUsage()
        notesAdded = try c.decodeIfPresent([String].self, forKey: .notesAdded) ?? []
    }
}

public struct PendingReviewData: Codable, Hashable, Sendable {
    public var review: ReviewReportData
    public var createdAt: Double?
    public var userChanges: [String]

    private enum CodingKeys: String, CodingKey {
        case review
        case createdAt = "created_at"
        case userChanges = "user_changes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        review = try c.decode(ReviewReportData.self, forKey: .review)
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt)
        userChanges = try c.decodeIfPresent([String].self, forKey: .userChanges) ?? []
    }
}

public enum LlmTranscriptPart: Codable, Hashable, Sendable {
    case text(kind: String, text: String)
    case toolCall(
        kind: String,
        toolCallId: String,
        toolName: String,
        toolArgs: AnyCodable,
        toolArgsRaw: String?
    )
    case toolResult(
        kind: String,
        toolCallId: String,
        toolName: String,
        isError: Bool,
        result: AnyCodable
    )
    case file(
        mediaType: String,
        filename: String?,
        sizeBytes: Int
    )

    private enum CodingKeys: String, CodingKey {
        case kind
        case text
        case toolCallId = "tool_call_id"
        case toolName = "tool_name"
        case toolArgs = "tool_args"
        case toolArgsRaw = "tool_args_raw"
        case isError = "is_error"
        case result
        case mediaType = "media_type"
        case filename
        case sizeBytes = "size_bytes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "text"
        switch kind {
        case "text", "reasoning":
            let text = try c.decodeIfPresent(String.self, forKey: .text) ?? ""
            self = .text(kind: kind, text: text)
        case "tool_call", "builtin_tool_call":
            let callId = try c.decodeIfPresent(String.self, forKey: .toolCallId) ?? ""
            let name = try c.decodeIfPresent(String.self, forKey: .toolName) ?? ""
            let args = try c.decodeIfPresent(AnyCodable.self, forKey: .toolArgs) ?? .null
            let raw = try c.decodeIfPresent(String.self, forKey: .toolArgsRaw)
            self = .toolCall(kind: kind, toolCallId: callId, toolName: name, toolArgs: args, toolArgsRaw: raw)
        case "tool_result", "builtin_tool_return":
            let callId = try c.decodeIfPresent(String.self, forKey: .toolCallId) ?? ""
            let name = try c.decodeIfPresent(String.self, forKey: .toolName) ?? ""
            let isError = try c.decodeIfPresent(Bool.self, forKey: .isError) ?? false
            let res = try c.decodeIfPresent(AnyCodable.self, forKey: .result) ?? .null
            self = .toolResult(kind: kind, toolCallId: callId, toolName: name, isError: isError, result: res)
        case "file":
            let mediaType = try c.decodeIfPresent(String.self, forKey: .mediaType) ?? "application/octet-stream"
            let filename = try c.decodeIfPresent(String.self, forKey: .filename)
            let sizeBytes = try c.decodeIfPresent(Int.self, forKey: .sizeBytes) ?? 0
            self = .file(mediaType: mediaType, filename: filename, sizeBytes: sizeBytes)
        default:
            let text = try c.decodeIfPresent(String.self, forKey: .text) ?? ""
            self = .text(kind: kind, text: text)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .text(let kind, let text):
            try c.encode(kind, forKey: .kind)
            try c.encode(text, forKey: .text)
        case .toolCall(let kind, let callId, let name, let args, let raw):
            try c.encode(kind, forKey: .kind)
            try c.encode(callId, forKey: .toolCallId)
            try c.encode(name, forKey: .toolName)
            try c.encode(args, forKey: .toolArgs)
            try c.encodeIfPresent(raw, forKey: .toolArgsRaw)
        case .toolResult(let kind, let callId, let name, let isError, let res):
            try c.encode(kind, forKey: .kind)
            try c.encode(callId, forKey: .toolCallId)
            try c.encode(name, forKey: .toolName)
            try c.encode(isError, forKey: .isError)
            try c.encode(res, forKey: .result)
        case .file(let mediaType, let filename, let sizeBytes):
            try c.encode("file", forKey: .kind)
            try c.encode(mediaType, forKey: .mediaType)
            try c.encodeIfPresent(filename, forKey: .filename)
            try c.encode(sizeBytes, forKey: .sizeBytes)
        }
    }

    public var kindName: String {
        switch self {
        case .text(let kind, _), .toolCall(let kind, _, _, _, _), .toolResult(let kind, _, _, _, _):
            return kind
        case .file:
            return "file"
        }
    }
}

public enum LlmTranscriptRole: String, Codable, Hashable, Sendable {
    case system
    case user
    case assistant
    case tool
    case `internal`
}

public struct LlmTranscriptMessage: Codable, Hashable, Sendable, Identifiable {
    public var index: Int
    public var messageId: String?
    public var role: LlmTranscriptRole
    public var phase: String
    public var turn: Int
    public var parts: [LlmTranscriptPart]
    public var usage: TokenUsage?

    public var id: String { messageId ?? "\(index)-\(role.rawValue)-\(turn)" }

    private enum CodingKeys: String, CodingKey {
        case index
        case messageId = "id"
        case role
        case phase
        case turn
        case parts
        case usage
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decodeIfPresent(Int.self, forKey: .index) ?? 0
        messageId = try c.decodeIfPresent(String.self, forKey: .messageId)
        let rawRole = try c.decodeIfPresent(String.self, forKey: .role) ?? "internal"
        role = LlmTranscriptRole(rawValue: rawRole) ?? .internal
        phase = try c.decodeIfPresent(String.self, forKey: .phase) ?? ""
        turn = try c.decodeIfPresent(Int.self, forKey: .turn) ?? 0
        parts = try c.decodeIfPresent([LlmTranscriptPart].self, forKey: .parts) ?? []
        usage = try c.decodeIfPresent(TokenUsage.self, forKey: .usage)
    }
}

public struct SavedReviewSummary: Codable, Hashable, Sendable, Identifiable {
    public var reviewId: String
    public var createdAt: Double
    public var durationSeconds: Double
    public var modelId: String
    public var verdict: ReviewVerdict
    public var summary: String
    public var scoreBefore: Double
    public var scoreAfter: Double
    public var scoreDelta: Double
    public var criticalBefore: Int
    public var criticalAfter: Int
    public var warningBefore: Int
    public var warningAfter: Int
    public var changesCount: Int
    public var turnsUsed: Int
    public var usage: TokenUsage?
    public var userInstructions: String?
    public var assistantMessagesCount: Int
    public var toolCallsCount: Int
    public var hasReasoning: Bool
    public var conflict: Bool
    public var savedLogPath: String?
    public var savedMarkdownPath: String?

    public var id: String { reviewId }

    private enum CodingKeys: String, CodingKey {
        case reviewId = "review_id"
        case createdAt = "created_at"
        case durationSeconds = "duration_seconds"
        case modelId = "model_id"
        case verdict
        case summary
        case scoreBefore = "score_before"
        case scoreAfter = "score_after"
        case scoreDelta = "score_delta"
        case criticalBefore = "critical_before"
        case criticalAfter = "critical_after"
        case warningBefore = "warning_before"
        case warningAfter = "warning_after"
        case changesCount = "changes_count"
        case turnsUsed = "turns_used"
        case usage
        case userInstructions = "user_instructions"
        case assistantMessagesCount = "assistant_messages_count"
        case toolCallsCount = "tool_calls_count"
        case hasReasoning = "has_reasoning"
        case conflict
        case savedLogPath = "saved_log_path"
        case savedMarkdownPath = "saved_markdown_path"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        reviewId = try c.decode(String.self, forKey: .reviewId)
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt) ?? 0
        durationSeconds = try c.decodeIfPresent(Double.self, forKey: .durationSeconds) ?? 0
        modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        let rawVerdict = try c.decodeIfPresent(String.self, forKey: .verdict) ?? "approved"
        verdict = ReviewVerdict(rawValue: rawVerdict) ?? .approved
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        scoreBefore = try c.decodeIfPresent(Double.self, forKey: .scoreBefore) ?? 0
        scoreAfter = try c.decodeIfPresent(Double.self, forKey: .scoreAfter) ?? 0
        scoreDelta = try c.decodeIfPresent(Double.self, forKey: .scoreDelta) ?? 0
        criticalBefore = try c.decodeIfPresent(Int.self, forKey: .criticalBefore) ?? 0
        criticalAfter = try c.decodeIfPresent(Int.self, forKey: .criticalAfter) ?? 0
        warningBefore = try c.decodeIfPresent(Int.self, forKey: .warningBefore) ?? 0
        warningAfter = try c.decodeIfPresent(Int.self, forKey: .warningAfter) ?? 0
        changesCount = try c.decodeIfPresent(Int.self, forKey: .changesCount) ?? 0
        turnsUsed = try c.decodeIfPresent(Int.self, forKey: .turnsUsed) ?? 0
        usage = try c.decodeIfPresent(TokenUsage.self, forKey: .usage)
        userInstructions = try c.decodeIfPresent(String.self, forKey: .userInstructions)
        assistantMessagesCount = try c.decodeIfPresent(Int.self, forKey: .assistantMessagesCount) ?? 0
        toolCallsCount = try c.decodeIfPresent(Int.self, forKey: .toolCallsCount) ?? 0
        hasReasoning = try c.decodeIfPresent(Bool.self, forKey: .hasReasoning) ?? false
        conflict = try c.decodeIfPresent(Bool.self, forKey: .conflict) ?? false
        savedLogPath = try c.decodeIfPresent(String.self, forKey: .savedLogPath)
        savedMarkdownPath = try c.decodeIfPresent(String.self, forKey: .savedMarkdownPath)
    }
}

public struct SavedReviewDetail: Codable, Hashable, Sendable, Identifiable {
    public var report: ReviewReportData
    public var reviewId: String
    public var createdAt: Double
    public var durationSeconds: Double
    public var conflict: Bool?
    public var projectId: String?
    public var projectName: String?
    public var planPath: String?
    public var transcript: [LlmTranscriptMessage]
    public var progressLogs: [String]

    public var id: String { reviewId }

    private enum CodingKeys: String, CodingKey {
        case reviewId = "review_id"
        case createdAt = "created_at"
        case durationSeconds = "duration_seconds"
        case conflict
        case projectId = "project_id"
        case projectName = "project_name"
        case planPath = "plan_path"
        case transcript
        case progressLogs = "progress_logs"
    }

    public init(from decoder: Decoder) throws {
        report = try ReviewReportData(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        reviewId = try c.decodeIfPresent(String.self, forKey: .reviewId) ?? report.reviewId ?? UUID().uuidString
        createdAt = try c.decodeIfPresent(Double.self, forKey: .createdAt) ?? report.createdAt ?? 0
        durationSeconds = try c.decodeIfPresent(Double.self, forKey: .durationSeconds) ?? report.durationSeconds ?? 0
        conflict = try c.decodeIfPresent(Bool.self, forKey: .conflict)
        projectId = try c.decodeIfPresent(String.self, forKey: .projectId)
        projectName = try c.decodeIfPresent(String.self, forKey: .projectName)
        planPath = try c.decodeIfPresent(String.self, forKey: .planPath)
        transcript = try c.decodeIfPresent([LlmTranscriptMessage].self, forKey: .transcript) ?? []
        progressLogs = try c.decodeIfPresent([String].self, forKey: .progressLogs) ?? []
    }

    public func encode(to encoder: Encoder) throws {
        try report.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(reviewId, forKey: .reviewId)
        try c.encode(createdAt, forKey: .createdAt)
        try c.encode(durationSeconds, forKey: .durationSeconds)
        try c.encodeIfPresent(conflict, forKey: .conflict)
        try c.encodeIfPresent(projectId, forKey: .projectId)
        try c.encodeIfPresent(projectName, forKey: .projectName)
        try c.encodeIfPresent(planPath, forKey: .planPath)
        try c.encode(transcript, forKey: .transcript)
        try c.encode(progressLogs, forKey: .progressLogs)
    }
}

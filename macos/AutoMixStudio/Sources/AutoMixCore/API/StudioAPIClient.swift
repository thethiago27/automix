import Foundation

// MARK: - Erros & Conflito de Plano

public struct APIError: LocalizedError, Sendable, Equatable {
    public let message: String
    public let status: Int
    public let data: [String: AnyCodable]?

    public init(message: String, status: Int, data: [String: AnyCodable]? = nil) {
        self.message = message
        self.status = status
        self.data = data
    }

    public var errorDescription: String? { message }
}

/// 412: o mix mudou desde que a tela foi carregada. 409: mudou enquanto a mudança era calculada.
public func isPlanConflict(_ error: Error) -> Bool {
    guard let apiError = error as? APIError else { return false }
    return apiError.status == 412 || apiError.status == 409
}

// MARK: - Payloads & Respostas

public struct JobRefResponse: Codable, Hashable, Sendable {
    public let jobId: String
    private enum CodingKeys: String, CodingKey { case jobId = "job_id" }
}

public struct ImportTracksResponse: Codable, Hashable, Sendable {
    public let jobId: String
    public let count: Int
    private enum CodingKeys: String, CodingKey {
        case jobId = "job_id"
        case count
    }
}

public struct ProjectsListResponse: Codable, Hashable, Sendable {
    public let studioRoot: String
    public let activeProjectId: String
    public let projects: [ProjectSummary]
    private enum CodingKeys: String, CodingKey {
        case studioRoot = "studio_root"
        case activeProjectId = "active_project_id"
        case projects
    }
}

public struct UpdateProjectPayload: Encodable, Hashable, Sendable {
    public var name: String?
    public var description: String?
    public var activeModelPath: String?
    public var clearActiveModel: Bool?
    public var uiState: ProjectUiState?

    private enum CodingKeys: String, CodingKey {
        case name
        case description
        case activeModelPath = "active_model_path"
        case clearActiveModel = "clear_active_model"
        case uiState = "ui_state"
    }

    public init(
        name: String? = nil,
        description: String? = nil,
        activeModelPath: String? = nil,
        clearActiveModel: Bool? = nil,
        uiState: ProjectUiState? = nil
    ) {
        self.name = name
        self.description = description
        self.activeModelPath = activeModelPath
        self.clearActiveModel = clearActiveModel
        self.uiState = uiState
    }
}

public struct UpdateProjectResponse: Codable, Hashable, Sendable {
    public let project: ProjectSummary
    public let projects: [ProjectSummary]
}

public struct DismissMissingResponse: Codable, Hashable, Sendable {
    public let missingFiles: [String]
    private enum CodingKeys: String, CodingKey { case missingFiles = "missing_files" }
}

public struct RemoveTrackResponse: Codable, Hashable, Sendable {
    public let removed: String
}

public struct AutoPlanRequestPayload: Encodable, Hashable, Sendable {
    public var trackIds: [String]?
    public var energyArc: EnergyArc
    public var mixMode: MixMode
    public var creativity: CreativityLevel
    public var targetLufs: Double
    public var truePeakDb: Double?
    public var transitionBeats: Int?
    public var allowPitchShift: Bool
    public var useStems: Bool
    public var addTrackFx: Bool
    public var allowLoops: Bool
    public var allowCuts: Bool
    public var ddspSteps: Int
    public var modelPath: String?
    public var autoReview: Bool
    public var reviewModel: String?
    public var reviewApiKey: String?
    public var saveReviewApiKey: Bool
    public var reviewInstructions: String?
    public var reviewAllowReorder: Bool
    public var reviewAudioAudit: Bool
    public var reviewMaxTurns: Int?

    private enum CodingKeys: String, CodingKey {
        case trackIds = "track_ids"
        case energyArc = "energy_arc"
        case mixMode = "mix_mode"
        case creativity
        case targetLufs = "target_lufs"
        case truePeakDb = "true_peak_db"
        case transitionBeats = "transition_beats"
        case allowPitchShift = "allow_pitch_shift"
        case useStems = "use_stems"
        case addTrackFx = "add_track_fx"
        case allowLoops = "allow_loops"
        case allowCuts = "allow_cuts"
        case ddspSteps = "ddsp_steps"
        case modelPath = "model_path"
        case autoReview = "auto_review"
        case reviewModel = "review_model"
        case reviewApiKey = "review_api_key"
        case saveReviewApiKey = "save_review_api_key"
        case reviewInstructions = "review_instructions"
        case reviewAllowReorder = "review_allow_reorder"
        case reviewAudioAudit = "review_audio_audit"
        case reviewMaxTurns = "review_max_turns"
    }

    public init(
        trackIds: [String]? = nil,
        energyArc: EnergyArc = .warmup_peak_cooldown,
        mixMode: MixMode = .club,
        creativity: CreativityLevel = .club,
        targetLufs: Double = -14.0,
        truePeakDb: Double? = -1.0,
        transitionBeats: Int? = nil,
        allowPitchShift: Bool = true,
        useStems: Bool = false,
        addTrackFx: Bool = true,
        allowLoops: Bool = true,
        allowCuts: Bool = true,
        ddspSteps: Int = 110,
        modelPath: String? = nil,
        autoReview: Bool = false,
        reviewModel: String? = nil,
        reviewApiKey: String? = nil,
        saveReviewApiKey: Bool = false,
        reviewInstructions: String? = nil,
        reviewAllowReorder: Bool = true,
        reviewAudioAudit: Bool = false,
        reviewMaxTurns: Int? = nil
    ) {
        self.trackIds = trackIds
        self.energyArc = energyArc
        self.mixMode = mixMode
        self.creativity = creativity
        self.targetLufs = targetLufs
        self.truePeakDb = truePeakDb
        self.transitionBeats = transitionBeats
        self.allowPitchShift = allowPitchShift
        self.useStems = useStems
        self.addTrackFx = addTrackFx
        self.allowLoops = allowLoops
        self.allowCuts = allowCuts
        self.ddspSteps = ddspSteps
        self.modelPath = modelPath
        self.autoReview = autoReview
        self.reviewModel = reviewModel
        self.reviewApiKey = reviewApiKey
        self.saveReviewApiKey = saveReviewApiKey
        self.reviewInstructions = reviewInstructions
        self.reviewAllowReorder = reviewAllowReorder
        self.reviewAudioAudit = reviewAudioAudit
        self.reviewMaxTurns = reviewMaxTurns
    }
}

public struct ReviewPlanRequestPayload: Encodable, Hashable, Sendable {
    public var modelId: String?
    public var apiKey: String?
    public var saveApiKey: Bool
    public var maxTurns: Int
    public var ddspSteps: Int
    public var allowReorder: Bool
    public var allowAudioAudit: Bool
    public var includeDiagnosticImage: Bool
    public var userInstructions: String?

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case apiKey = "api_key"
        case saveApiKey = "save_api_key"
        case maxTurns = "max_turns"
        case ddspSteps = "ddsp_steps"
        case allowReorder = "allow_reorder"
        case allowAudioAudit = "allow_audio_audit"
        case includeDiagnosticImage = "include_diagnostic_image"
        case userInstructions = "user_instructions"
    }

    public init(
        modelId: String? = nil,
        apiKey: String? = nil,
        saveApiKey: Bool = false,
        maxTurns: Int = 10,
        ddspSteps: Int = 120,
        allowReorder: Bool = true,
        allowAudioAudit: Bool = true,
        includeDiagnosticImage: Bool = false,
        userInstructions: String? = nil
    ) {
        self.modelId = modelId
        self.apiKey = apiKey
        self.saveApiKey = saveApiKey
        self.maxTurns = maxTurns
        self.ddspSteps = ddspSteps
        self.allowReorder = allowReorder
        self.allowAudioAudit = allowAudioAudit
        self.includeDiagnosticImage = includeDiagnosticImage
        self.userInstructions = userInstructions
    }
}

public struct LlmReviewHealthResponse: Codable, Hashable, Sendable {
    public let llmReview: LlmReviewHealth
    private enum CodingKeys: String, CodingKey { case llmReview = "llm_review" }
}

public struct ListReviewsResponse: Codable, Hashable, Sendable {
    public let reviewsDir: String
    public let reviews: [SavedReviewSummary]
    private enum CodingKeys: String, CodingKey {
        case reviewsDir = "reviews_dir"
        case reviews
    }
}

public struct DeleteReviewResponse: Codable, Hashable, Sendable {
    public let deleted: String
}

public struct LoadPlanResponse: Codable, Hashable, Sendable {
    public let plan: MixPlanData
    public let jobId: String?
    private enum CodingKeys: String, CodingKey {
        case plan
        case jobId = "job_id"
    }
}

public struct SavePlanResponse: Codable, Hashable, Sendable {
    public let savedPath: String
    public let yaml: String
    private enum CodingKeys: String, CodingKey {
        case savedPath = "saved_path"
        case yaml
    }
}

public struct PlanResponse: Codable, Hashable, Sendable {
    public let plan: MixPlanData
}

public struct PlanHistoryActionResponse: Codable, Hashable, Sendable {
    public let plan: MixPlanData
    public let label: String
}

public struct UpdatePlanTrackPatch: Encodable, Hashable, Sendable {
    public var cueIn: Int?
    public var cueOut: Int?
    public var pitchShiftSemitones: Int?
    public var gainDb: Double?
    public var fx: [EffectSpec]?
    public var loops: [LoopSpec]?
    public var cuts: [BeatCut]?

    private enum CodingKeys: String, CodingKey {
        case cueIn = "cue_in"
        case cueOut = "cue_out"
        case pitchShiftSemitones = "pitch_shift_semitones"
        case gainDb = "gain_db"
        case fx
        case loops
        case cuts
    }

    public init(
        cueIn: Int? = nil,
        cueOut: Int? = nil,
        pitchShiftSemitones: Int? = nil,
        gainDb: Double? = nil,
        fx: [EffectSpec]? = nil,
        loops: [LoopSpec]? = nil,
        cuts: [BeatCut]? = nil
    ) {
        self.cueIn = cueIn
        self.cueOut = cueOut
        self.pitchShiftSemitones = pitchShiftSemitones
        self.gainDb = gainDb
        self.fx = fx
        self.loops = loops
        self.cuts = cuts
    }
}

public enum TransitionTemplate: String, Codable, Hashable, Sendable {
    case equal_power
    case bass_swap
}

public struct UpdateTransitionPatch: Encodable, Hashable, Sendable {
    public var style: TransitionStyle?
    public var beats: Int?
    public var tempoRamp: RampCurve?
    public var useStems: Bool?
    public var stemMode: StemMode?
    public var fxOut: EffectSpec?
    public var fxIn: EffectSpec?
    public var loopA: LoopSpec?
    public var loopB: LoopSpec?
    public var clearFxOut: Bool?
    public var clearFxIn: Bool?
    public var clearLoopA: Bool?
    public var clearLoopB: Bool?
    public var curves: AutomationCurves?
    public var template: TransitionTemplate?

    private enum CodingKeys: String, CodingKey {
        case style
        case beats
        case tempoRamp = "tempo_ramp"
        case useStems = "use_stems"
        case stemMode = "stem_mode"
        case fxOut = "fx_out"
        case fxIn = "fx_in"
        case loopA = "loop_a"
        case loopB = "loop_b"
        case clearFxOut = "clear_fx_out"
        case clearFxIn = "clear_fx_in"
        case clearLoopA = "clear_loop_a"
        case clearLoopB = "clear_loop_b"
        case curves
        case template
    }

    public init(
        style: TransitionStyle? = nil,
        beats: Int? = nil,
        tempoRamp: RampCurve? = nil,
        useStems: Bool? = nil,
        stemMode: StemMode? = nil,
        fxOut: EffectSpec? = nil,
        fxIn: EffectSpec? = nil,
        loopA: LoopSpec? = nil,
        loopB: LoopSpec? = nil,
        clearFxOut: Bool? = nil,
        clearFxIn: Bool? = nil,
        clearLoopA: Bool? = nil,
        clearLoopB: Bool? = nil,
        curves: AutomationCurves? = nil,
        template: TransitionTemplate? = nil
    ) {
        self.style = style
        self.beats = beats
        self.tempoRamp = tempoRamp
        self.useStems = useStems
        self.stemMode = stemMode
        self.fxOut = fxOut
        self.fxIn = fxIn
        self.loopA = loopA
        self.loopB = loopB
        self.clearFxOut = clearFxOut
        self.clearFxIn = clearFxIn
        self.clearLoopA = clearLoopA
        self.clearLoopB = clearLoopB
        self.curves = curves
        self.template = template
    }
}

public struct OptimizeTransitionResponse: Codable, Hashable, Sendable {
    public let plan: MixPlanData
    public let ddspMetrics: [String: Double]
    private enum CodingKeys: String, CodingKey {
        case plan
        case ddspMetrics = "ddsp_metrics"
    }
}

public struct ApplyPendingReviewResponse: Codable, Hashable, Sendable {
    public let plan: MixPlanData
    public let review: ReviewReportData
    public let pendingReview: PendingReviewData?
    private enum CodingKeys: String, CodingKey {
        case plan
        case review
        case pendingReview = "pending_review"
    }
}

public struct DiscardPendingReviewResponse: Codable, Hashable, Sendable {
    public let pendingReview: PendingReviewData?
    private enum CodingKeys: String, CodingKey { case pendingReview = "pending_review" }
}

public struct RenderMixRequestPayload: Encodable, Hashable, Sendable {
    public var outputPath: String?
    public var format: String
    public var includePreview: Bool
    public var targetLufs: Double?
    public var truePeakDb: Double?

    private enum CodingKeys: String, CodingKey {
        case outputPath = "output_path"
        case format
        case includePreview = "include_preview"
        case targetLufs = "target_lufs"
        case truePeakDb = "true_peak_db"
    }

    public init(
        outputPath: String? = nil,
        format: String = "wav",
        includePreview: Bool = true,
        targetLufs: Double? = nil,
        truePeakDb: Double? = nil
    ) {
        self.outputPath = outputPath
        self.format = format
        self.includePreview = includePreview
        self.targetLufs = targetLufs
        self.truePeakDb = truePeakDb
    }
}

public struct RenderMixResponse: Codable, Hashable, Sendable {
    public let jobId: String
    public let plan: MixPlanData?
    private enum CodingKeys: String, CodingKey {
        case jobId = "job_id"
        case plan
    }
}

public struct FxPreviewRequestPayload: Encodable, Hashable, Sendable {
    public var trackId: String
    public var kind: EffectKind
    public var atBeat: Double
    public var durationBeats: Double
    public var params: [String: AnyCodable]
    public var marginBeats: Double?

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case kind
        case atBeat = "at_beat"
        case durationBeats = "duration_beats"
        case params
        case marginBeats = "margin_beats"
    }

    public init(
        trackId: String,
        kind: EffectKind,
        atBeat: Double,
        durationBeats: Double,
        params: [String: AnyCodable] = [:],
        marginBeats: Double? = nil
    ) {
        self.trackId = trackId
        self.kind = kind
        self.atBeat = atBeat
        self.durationBeats = durationBeats
        self.params = params
        self.marginBeats = marginBeats
    }
}

public struct FxApplyRequestPayload: Encodable, Hashable, Sendable {
    public var trackId: String
    public var kind: EffectKind
    public var atBeat: Double
    public var durationBeats: Double
    public var params: [String: AnyCodable]

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case kind
        case atBeat = "at_beat"
        case durationBeats = "duration_beats"
        case params
    }

    public init(
        trackId: String,
        kind: EffectKind,
        atBeat: Double,
        durationBeats: Double,
        params: [String: AnyCodable] = [:]
    ) {
        self.trackId = trackId
        self.kind = kind
        self.atBeat = atBeat
        self.durationBeats = durationBeats
        self.params = params
    }
}

public struct FxExportRequestPayload: Encodable, Hashable, Sendable {
    public var trackId: String
    public var kind: EffectKind
    public var atBeat: Double
    public var durationBeats: Double
    public var params: [String: AnyCodable]
    public var outputPath: String?
    public var lufs: Double?

    private enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case kind
        case atBeat = "at_beat"
        case durationBeats = "duration_beats"
        case params
        case outputPath = "output_path"
        case lufs
    }

    public init(
        trackId: String,
        kind: EffectKind,
        atBeat: Double,
        durationBeats: Double,
        params: [String: AnyCodable] = [:],
        outputPath: String? = nil,
        lufs: Double? = nil
    ) {
        self.trackId = trackId
        self.kind = kind
        self.atBeat = atBeat
        self.durationBeats = durationBeats
        self.params = params
        self.outputPath = outputPath
        self.lufs = lufs
    }
}

public struct FxExportResponse: Codable, Hashable, Sendable {
    public let exportedPath: String
    private enum CodingKeys: String, CodingKey { case exportedPath = "exported_path" }
}

public struct TrainRequestPayload: Encodable, Hashable, Sendable {
    public var trackIds: [String]?
    public var outputName: String
    public var epochs: Int
    public var nPairs: Int
    public var batchSize: Int
    public var lr: Double
    public var device: String
    public var useReviewed: Bool?
    public var includeFlagForced: Bool?

    private enum CodingKeys: String, CodingKey {
        case trackIds = "track_ids"
        case outputName = "output_name"
        case epochs
        case nPairs = "n_pairs"
        case batchSize = "batch_size"
        case lr
        case device
        case useReviewed = "use_reviewed"
        case includeFlagForced = "include_flag_forced"
    }

    public init(
        trackIds: [String]? = nil,
        outputName: String = "automix_policy.pt",
        epochs: Int = 24,
        nPairs: Int = 192,
        batchSize: Int = 32,
        lr: Double = 0.002,
        device: String = "auto",
        useReviewed: Bool? = true,
        includeFlagForced: Bool? = false
    ) {
        self.trackIds = trackIds
        self.outputName = outputName
        self.epochs = epochs
        self.nPairs = nPairs
        self.batchSize = batchSize
        self.lr = lr
        self.device = device
        self.useReviewed = useReviewed
        self.includeFlagForced = includeFlagForced
    }
}

// MARK: - Cliente HTTP da API FastAPI

@MainActor
public final class StudioAPIClient {
    public private(set) var baseURL: URL
    public private(set) var planEtag: String?
    private let session: URLSession
    private let decoder: JSONDecoder
    private let encoder: JSONEncoder

    public init(
        baseURL: URL = URL(string: "http://127.0.0.1:8000")!,
        session: URLSession = .shared
    ) {
        self.baseURL = baseURL
        self.session = session
        self.decoder = JSONDecoder()
        self.encoder = JSONEncoder()
    }

    public func setBaseURL(_ url: URL) {
        self.baseURL = url
    }

    public func clearPlanEtag() {
        self.planEtag = nil
    }

    public func resolveURL(_ pathOrURL: String) -> URL? {
        let trimmed = pathOrURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if let direct = URL(string: trimmed), let scheme = direct.scheme?.lowercased(), scheme == "http" || scheme == "https" || scheme == "file" {
            return direct
        }
        return URL(string: trimmed, relativeTo: baseURL)?.absoluteURL
    }

    public func trackAudioURL(trackId: String) -> URL {
        let encoded = encodePathSegment(trackId)
        return resolveURL("/api/audio/track/\(encoded)") ?? baseURL
    }

    public func artifactAudioURL(relPath: String, projectId: String? = nil) -> URL {
        let clean = relPath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        var comps = URLComponents(url: baseURL, resolvingAgainstBaseURL: true)!
        comps.path = "/api/audio/artifact/\(clean)"
        if let projectId, !projectId.isEmpty {
            comps.queryItems = [URLQueryItem(name: "p", value: projectId)]
        }
        return comps.url ?? baseURL
    }

    public func pathAudioURL(path: String) -> URL {
        var comps = URLComponents(url: baseURL, resolvingAgainstBaseURL: true)!
        comps.path = "/api/audio/path"
        comps.queryItems = [URLQueryItem(name: "path", value: path)]
        return comps.url ?? baseURL
    }

    // MARK: - Core Request & ETag Tracking

    /// Atualiza `planEtag` a partir de qualquer payload JSON que traga a chave `plan` (espêlho de `rememberPlan` em `client.ts`).
    public func rememberPlan(from data: Data) {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              obj.keys.contains("plan") else {
            return
        }
        if obj["plan"] is NSNull {
            planEtag = nil
        } else if let planDict = obj["plan"] as? [String: Any],
                  let etag = planDict["etag"] as? String {
            planEtag = etag
        }
    }

    private func buildRequest(
        path: String,
        method: String = "GET",
        ifMatch: Bool = false,
        body: Data? = nil,
        contentType: String? = "application/json"
    ) throws -> URLRequest {
        guard let url = resolveURL(path) else {
            throw APIError(message: "URL inválida: \(path)", status: -1, data: nil)
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let contentType {
            req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        if ifMatch, let etag = planEtag, !etag.isEmpty {
            req.setValue(etag, forHTTPHeaderField: "If-Match")
        }
        req.httpBody = body
        return req
    }

    private func request<T: Decodable>(
        _ path: String,
        method: String = "GET",
        ifMatch: Bool = false,
        bodyData: Data? = nil,
        contentType: String? = "application/json"
    ) async throws -> T {
        let req = try buildRequest(
            path: path,
            method: method,
            ifMatch: ifMatch,
            body: bodyData,
            contentType: contentType
        )
        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw APIError(message: "Resposta inválida do servidor", status: -1, data: nil)
        }
        guard (200...299).contains(http.statusCode) else {
            throw parseError(status: http.statusCode, data: data)
        }
        rememberPlan(from: data)
        if let headerEtag = http.value(forHTTPHeaderField: "ETag"), !headerEtag.isEmpty {
            planEtag = headerEtag
        }
        return try decoder.decode(T.self, from: data)
    }

    private func requestJSON<Body: Encodable, T: Decodable>(
        _ path: String,
        method: String,
        ifMatch: Bool = false,
        payload: Body
    ) async throws -> T {
        let encoded = try encoder.encode(payload)
        return try await request(path, method: method, ifMatch: ifMatch, bodyData: encoded)
    }

    private func requestRawJSON<T: Decodable>(
        _ path: String,
        method: String,
        ifMatch: Bool = false,
        jsonObject: [String: Any]
    ) async throws -> T {
        let encoded = try JSONSerialization.data(withJSONObject: jsonObject)
        return try await request(path, method: method, ifMatch: ifMatch, bodyData: encoded)
    }

    private func parseError(status: Int, data: Data) -> APIError {
        var detail = "Erro HTTP \(status)"
        var parsedData: [String: AnyCodable]?
        if let decoded = try? decoder.decode([String: AnyCodable].self, from: data),
           let rawDetail = decoded["detail"] {
            if let str = rawDetail.stringValue {
                detail = str
            } else if let obj = rawDetail.objectValue {
                parsedData = obj
                detail = obj["message"]?.stringValue ?? rawDetail.prettyJSONString()
            }
        }
        return APIError(message: detail, status: status, data: parsedData)
    }

    private func encodePathSegment(_ value: String) -> String {
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "/?&=#+")
        return value.addingPercentEncoding(withAllowedCharacters: allowed) ?? value
    }

    // MARK: - Endpoints de Status, Estado, Jobs & Projetos

    public func health() async throws -> HealthInfo {
        try await request("/api/health")
    }

    public func state() async throws -> StudioSnapshot {
        try await request("/api/state")
    }

    public func job(_ id: String) async throws -> JobStatus {
        try await request("/api/jobs/\(encodePathSegment(id))")
    }

    public func cancelJob(_ id: String) async throws -> JobStatus {
        try await request("/api/jobs/\(encodePathSegment(id))/cancel", method: "POST")
    }

    public func listProjects() async throws -> ProjectsListResponse {
        try await request("/api/projects")
    }

    public func createProject(
        name: String,
        directory: String? = nil,
        description: String = ""
    ) async throws -> ProjectSnapshotResponse {
        var payload: [String: Any] = [
            "name": name,
            "description": description,
        ]
        if let directory {
            payload["directory"] = directory
        } else {
            payload["directory"] = NSNull()
        }
        return try await requestRawJSON("/api/projects", method: "POST", jsonObject: payload)
    }

    public func openProject(_ projectId: String) async throws -> ProjectSnapshotResponse {
        try await request("/api/projects/\(encodePathSegment(projectId))/open", method: "POST")
    }

    public func openProjectPath(_ path: String, name: String? = nil) async throws -> ProjectSnapshotResponse {
        var payload: [String: Any] = ["path": path]
        payload["name"] = name ?? NSNull()
        return try await requestRawJSON("/api/projects/open-path", method: "POST", jsonObject: payload)
    }

    public func updateProject(_ projectId: String, payload: UpdateProjectPayload) async throws -> UpdateProjectResponse {
        try await requestJSON("/api/projects/\(encodePathSegment(projectId))", method: "PATCH", payload: payload)
    }

    public func duplicateProject(
        _ projectId: String,
        name: String? = nil,
        switchToNew: Bool = true
    ) async throws -> ProjectSnapshotResponse {
        var payload: [String: Any] = ["switch": switchToNew]
        payload["name"] = name ?? NSNull()
        return try await requestRawJSON(
            "/api/projects/\(encodePathSegment(projectId))/duplicate",
            method: "POST",
            jsonObject: payload
        )
    }

    public func deleteProject(_ projectId: String, deleteFiles: Bool = false) async throws -> ProjectSnapshotResponse {
        let flag = deleteFiles ? "true" : "false"
        return try await request(
            "/api/projects/\(encodePathSegment(projectId))?delete_files=\(flag)",
            method: "DELETE"
        )
    }

    public func dismissMissingFiles() async throws -> DismissMissingResponse {
        try await request("/api/projects/active/dismiss-missing", method: "POST")
    }

    // MARK: - Biblioteca & Análise

    public func importPaths(
        _ paths: [String],
        reanalyze: Bool = false,
        useStems: Bool = false,
        noNeural: Bool = true
    ) async throws -> ImportTracksResponse {
        try await requestRawJSON("/api/tracks/import", method: "POST", jsonObject: [
            "paths": paths,
            "reanalyze": reanalyze,
            "use_stems": useStems,
            "no_neural": noNeural,
        ])
    }

    public func uploadFiles(_ fileURLs: [URL]) async throws -> ImportTracksResponse {
        let boundary = "AutoMixBoundary-\(UUID().uuidString)"
        var body = Data()
        for url in fileURLs {
            let fileData = try Data(contentsOf: url)
            let filename = url.lastPathComponent.replacingOccurrences(of: "\"", with: "_")
            body.append(Data("--\(boundary)\r\n".utf8))
            body.append(Data("Content-Disposition: form-data; name=\"files\"; filename=\"\(filename)\"\r\n".utf8))
            body.append(Data("Content-Type: application/octet-stream\r\n\r\n".utf8))
            body.append(fileData)
            body.append(Data("\r\n".utf8))
        }
        body.append(Data("--\(boundary)--\r\n".utf8))
        return try await request(
            "/api/tracks/upload",
            method: "POST",
            bodyData: body,
            contentType: "multipart/form-data; boundary=\(boundary)"
        )
    }

    public func loadDemoPack() async throws -> JobRefResponse {
        try await request("/api/tracks/demo", method: "POST")
    }

    public func deleteTrack(_ trackId: String) async throws -> RemoveTrackResponse {
        try await request("/api/tracks/\(encodePathSegment(trackId))", method: "DELETE")
    }

    public func trackWaveform(_ trackId: String) async throws -> TrackWaveformData {
        try await request("/api/tracks/\(encodePathSegment(trackId))/waveform")
    }

    // MARK: - Planejamento, Auditoria & Revisão por IA

    public func createAutoPlan(_ payload: AutoPlanRequestPayload) async throws -> JobRefResponse {
        try await requestJSON("/api/plan/auto", method: "POST", payload: payload)
    }

    public func getPlan() async throws -> PlanResponse {
        try await request("/api/plan")
    }

    public func auditPlan() async throws -> MixAuditData {
        try await request("/api/plan/audit")
    }

    public func reviewPlan(_ payload: ReviewPlanRequestPayload) async throws -> JobRefResponse {
        try await requestJSON("/api/plan/review", method: "POST", ifMatch: true, payload: payload)
    }

    public func saveAiGatewayKey(_ apiKey: String) async throws -> LlmReviewHealthResponse {
        try await requestRawJSON("/api/settings/ai-gateway-key", method: "PUT", jsonObject: ["api_key": apiKey])
    }

    public func deleteAiGatewayKey() async throws -> LlmReviewHealthResponse {
        try await request("/api/settings/ai-gateway-key", method: "DELETE")
    }

    public func listReviews() async throws -> ListReviewsResponse {
        try await request("/api/reviews")
    }

    public func getReview(_ reviewId: String) async throws -> SavedReviewDetail {
        try await request("/api/reviews/\(encodePathSegment(reviewId))")
    }

    public func deleteReview(_ reviewId: String) async throws -> DeleteReviewResponse {
        try await request("/api/reviews/\(encodePathSegment(reviewId))", method: "DELETE")
    }

    public func applyPendingReview(overwrite: Bool = false) async throws -> ApplyPendingReviewResponse {
        try await requestRawJSON(
            "/api/plan/review/pending/apply",
            method: "POST",
            ifMatch: true,
            jsonObject: ["overwrite": overwrite]
        )
    }

    public func discardPendingReview() async throws -> DiscardPendingReviewResponse {
        try await request("/api/plan/review/pending/discard", method: "POST")
    }

    // MARK: - Edição de Plano, YAML & Undo/Redo

    public func loadPlan(path: String) async throws -> LoadPlanResponse {
        try await requestRawJSON("/api/plan/load", method: "POST", jsonObject: ["path": path])
    }

    public func savePlan(path: String? = nil) async throws -> SavePlanResponse {
        let payload: [String: Any] = ["path": path ?? NSNull()]
        return try await requestRawJSON("/api/plan/save", method: "POST", jsonObject: payload)
    }

    public func updateYaml(_ yamlText: String) async throws -> PlanResponse {
        try await requestRawJSON("/api/plan/yaml", method: "PUT", ifMatch: true, jsonObject: ["yaml_text": yamlText])
    }

    public func undoPlan() async throws -> PlanHistoryActionResponse {
        try await request("/api/plan/undo", method: "POST", ifMatch: true)
    }

    public func redoPlan() async throws -> PlanHistoryActionResponse {
        try await request("/api/plan/redo", method: "POST", ifMatch: true)
    }

    public func updatePlanTrack(_ trackIndex: Int, patch: UpdatePlanTrackPatch) async throws -> PlanResponse {
        try await requestJSON("/api/plan/tracks/\(trackIndex)", method: "PUT", ifMatch: true, payload: patch)
    }

    public func reorderPlanTracks(_ order: [String]) async throws -> PlanResponse {
        try await requestRawJSON("/api/plan/reorder", method: "POST", ifMatch: true, jsonObject: ["order": order])
    }

    public func updateTransition(_ idx: Int, patch: UpdateTransitionPatch) async throws -> PlanResponse {
        try await requestJSON("/api/plan/transitions/\(idx)", method: "PUT", ifMatch: true, payload: patch)
    }

    public func optimizeTransition(
        _ idx: Int,
        steps: Int = 120,
        style: TransitionStyle? = nil
    ) async throws -> OptimizeTransitionResponse {
        var payload: [String: Any] = ["steps": steps]
        payload["style"] = style?.rawValue ?? NSNull()
        return try await requestRawJSON(
            "/api/plan/transitions/\(idx)/optimize",
            method: "POST",
            ifMatch: true,
            jsonObject: payload
        )
    }

    public func auditionTransition(_ idx: Int) async throws -> TransitionAudition {
        try await request("/api/plan/transitions/\(idx)/audition", method: "POST")
    }

    public func startAbTest(_ idx: Int) async throws -> JobRefResponse {
        try await request("/api/plan/transitions/\(idx)/ab-test", method: "POST")
    }

    public func voteAbTest(_ testId: String, choice: AbVoteChoice) async throws -> AbVoteResult {
        try await requestRawJSON(
            "/api/ab-tests/\(encodePathSegment(testId))/vote",
            method: "POST",
            jsonObject: ["choice": choice.rawValue]
        )
    }

    // MARK: - Renderização, FX Lab, Camelot & Treino

    public func renderMix(_ payload: RenderMixRequestPayload) async throws -> RenderMixResponse {
        try await requestJSON("/api/render", method: "POST", ifMatch: true, payload: payload)
    }

    public func fxPreview(_ payload: FxPreviewRequestPayload) async throws -> FxPreviewData {
        try await requestJSON("/api/fx/preview", method: "POST", payload: payload)
    }

    public func fxApplyToPlan(_ payload: FxApplyRequestPayload) async throws -> PlanResponse {
        try await requestJSON("/api/fx/apply-to-plan", method: "POST", ifMatch: true, payload: payload)
    }

    public func fxExport(_ payload: FxExportRequestPayload) async throws -> FxExportResponse {
        try await requestJSON("/api/fx/export", method: "POST", payload: payload)
    }

    public func camelotMatrix() async throws -> CamelotMatrixData {
        try await request("/api/camelot/matrix")
    }

    public func startTraining(_ payload: TrainRequestPayload) async throws -> JobRefResponse {
        try await requestJSON("/api/train", method: "POST", payload: payload)
    }

    // MARK: - Polling de Tarefas

    public func pollJob(
        _ jobId: String,
        intervalMs: UInt64 = 280,
        onUpdate: @MainActor (JobStatus) -> Void
    ) async throws -> JobStatus {
        while true {
            try Task.checkCancellation()
            let current = try await job(jobId)
            onUpdate(current)
            switch current.status {
            case .done, .error, .cancelled:
                return current
            case .queued, .running:
                try await Task.sleep(nanoseconds: intervalMs * 1_000_000)
            }
        }
    }
}

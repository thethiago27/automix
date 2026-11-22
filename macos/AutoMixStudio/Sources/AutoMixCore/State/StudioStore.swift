import Foundation
import Observation

public struct ToastItem: Identifiable, Hashable, Sendable {
    public enum Kind: String, Hashable, Sendable {
        case ok
        case err
    }

    public let id: UUID
    public let message: String
    public let kind: Kind

    public init(id: UUID = UUID(), message: String, kind: Kind = .ok) {
        self.id = id
        self.message = message
        self.kind = kind
    }
}

/// Estado central reativo do AutoMix Studio no macOS (equivalente ao `App.tsx` + `client.ts`).
@MainActor
@Observable
public final class StudioStore {
    // MARK: - Navegação & Conexão

    public var tab: StudioTab = .library {
        didSet {
            if !isApplyingSnapshot {
                scheduleUiPersist()
            }
        }
    }

    public private(set) var isHydrating: Bool = false
    public private(set) var hasHydratedInitialTab: Bool = false
    public private(set) var backendConnected: Bool = false
    public var errorMessage: String?

    // MARK: - Estado do Servidor & Projeto

    public private(set) var health: HealthInfo?
    public private(set) var studioRoot: String?
    public private(set) var project: ProjectSummary?
    public private(set) var projects: [ProjectSummary] = []
    public private(set) var missingFiles: [String] = []

    public private(set) var tracks: [TrackSummary] = []
    public private(set) var plan: MixPlanData? {
        didSet {
            let newYaml = plan?.yaml
            if newYaml != lastScheduledAuditYaml {
                lastScheduledAuditYaml = newYaml
                scheduleAuditRefresh()
            }
        }
    }
    public private(set) var lastRender: RenderResultData?
    public private(set) var lastReview: ReviewReportData?
    public private(set) var pendingReview: PendingReviewData?
    public private(set) var listening: ListeningSummary?
    public private(set) var audit: MixAuditData?
    public private(set) var models: [ModelInfo] = []
    public var activeModelPath: String?

    // MARK: - Seleção & Cache

    public var selectedTrackId: String? {
        didSet {
            if !isApplyingSnapshot {
                scheduleUiPersist()
            }
            if let tid = selectedTrackId, waveformCache[tid] == nil, backendConnected {
                Task { [weak self] in
                    _ = await self?.loadWaveform(tid)
                }
            }
        }
    }

    public var mixSelection: MixSelection = .transition(index: 0) {
        didSet {
            if !isApplyingSnapshot {
                scheduleUiPersist()
            }
            syncSelectedTrackFromMixSelection()
        }
    }

    public private(set) var waveformCache: [String: TrackWaveformData] = [:]
    public private(set) var camelotMatrixData: CamelotMatrixData?

    // MARK: - Tarefas, Treino, FX & UI

    public private(set) var activeJob: JobStatus?
    public private(set) var trainHistory: [TrainEpochPoint] = []
    public private(set) var lastTrain: TrainReportData?
    public private(set) var trainingData: TrainingDataSummary = TrainingDataSummary()
    public private(set) var fxPreview: FxPreviewData?
    public private(set) var toasts: [ToastItem] = []

    public var reviewOpen: Bool = false
    public var projectsOpen: Bool = false
    public var projectsStartCreating: Bool = false
    public var diagnosticUrl: String?

    // MARK: - Serviços & Motores de Áudio

    public let api: StudioAPIClient
    public let fileCache: AudioFileCache
    public let backendManager: BackendProcessManager
    public let audioEngine: StudioAudioEngine
    public let djConsole: DJConsoleEngine

    // MARK: - Controle Interno

    private var isApplyingSnapshot = false
    private var auditSupported = true
    private var hydratedProjectId: String?
    private var lastPersistedUiSignature: String = ""
    private var lastScheduledAuditYaml: String?
    private var uiPersistTask: Task<Void, Never>?
    private var auditTask: Task<Void, Never>?
    private var activeJobPollTask: Task<Void, Never>?

    public init(
        api: StudioAPIClient? = nil,
        fileCache: AudioFileCache = .shared,
        backendManager: BackendProcessManager? = nil,
        audioEngine: StudioAudioEngine? = nil,
        djConsole: DJConsoleEngine? = nil
    ) {
        self.fileCache = fileCache
        self.api = api ?? StudioAPIClient()
        self.backendManager = backendManager ?? BackendProcessManager()
        self.audioEngine = audioEngine ?? StudioAudioEngine(fileCache: fileCache)
        self.djConsole = djConsole ?? DJConsoleEngine(fileCache: fileCache)

        self.audioEngine.onPlaybackStarted = { [weak self] in
            self?.djConsole.pauseAllDecks()
        }
        self.djConsole.onPlaybackStarted = { [weak self] in
            self?.audioEngine.pause()
        }
    }

    // MARK: - Propriedades Computadas

    public var selectedTrack: TrackSummary? {
        if let selectedTrackId, let found = tracks.first(where: { $0.trackId == selectedTrackId }) {
            return found
        }
        return tracks.first
    }

    public var selectedWaveform: TrackWaveformData? {
        guard let selectedTrack else { return nil }
        return waveformCache[selectedTrack.trackId]
    }

    public var isBusy: Bool {
        activeJob?.isActive == true
    }

    public var isTraining: Bool {
        isBusy && activeJob?.kind == "train"
    }

    public var isRendering: Bool {
        isBusy && activeJob?.kind == "render"
    }

    public var playingUrl: String? {
        audioEngine.meta?.url
    }

    public var otherProjectsCount: Int {
        projects.filter { $0.id != project?.id && $0.exists }.count
    }

    public var windowTitle: String {
        if let project {
            return "\(project.name) — AutoMix Studio"
        }
        return "AutoMix Studio"
    }

    // MARK: - Bootstrap & Sincronização

    public func bootstrap(
        arguments: [String] = CommandLine.arguments,
        workspaceHint: URL? = nil
    ) async {
        isHydrating = true
        errorMessage = nil
        defer { isHydrating = false }

        do {
            let url = try await backendManager.ensureRunning(arguments: arguments, workspaceHint: workspaceHint)
            api.setBaseURL(url)
            await fileCache.setBaseURL(url)
            backendConnected = true

            async let healthFetch: Void = refreshHealth()
            async let stateFetch: Void = refreshState(restoreUi: true)
            _ = await (healthFetch, stateFetch)
        } catch {
            backendConnected = false
            let msg = error.localizedDescription
            errorMessage = msg
            pushToast(msg, kind: .err)
        }
    }

    public func configureExternalBackend(url: URL) async {
        api.setBaseURL(url)
        await fileCache.setBaseURL(url)
        backendConnected = true
        errorMessage = nil
        await refreshHealth()
        await refreshState(restoreUi: true)
    }

    public func refreshHealth() async {
        do {
            health = try await api.health()
            backendConnected = true
        } catch {
            // Falha silenciosa em atualização secundária de status
        }
    }

    public func refreshState(restoreUi: Bool = false) async {
        do {
            let snap = try await api.state()
            backendConnected = true
            errorMessage = nil
            applySnapshot(snap, restoreUi: restoreUi)
        } catch {
            let msg = error.localizedDescription.isEmpty ? "Falha ao sincronizar estado" : error.localizedDescription
            errorMessage = msg
            pushToast(msg, kind: .err)
            if !hasHydratedInitialTab {
                tab = .library
                hasHydratedInitialTab = true
            }
        }
    }

    public func applySnapshot(_ snap: StudioSnapshot, restoreUi: Bool = false) {
        isApplyingSnapshot = true
        defer { isApplyingSnapshot = false }

        studioRoot = snap.studioRoot
        project = snap.project
        projects = snap.projects
        missingFiles = snap.missingFiles
        tracks = snap.tracks
        plan = snap.plan
        lastRender = snap.lastRender
        lastReview = snap.lastReview
        pendingReview = snap.pendingReview
        listening = snap.listeningTests
        fxPreview = snap.fxPreview
        models = snap.models
        activeModelPath = snap.activeModelPath
        trainHistory = snap.trainHistory
        lastTrain = snap.lastTrain
        trainingData = snap.trainingData

        let ui = snap.uiState
        if restoreUi {
            let nextTrackId: String?
            if let wanted = ui.selectedTrackId, snap.tracks.contains(where: { $0.trackId == wanted }) {
                nextTrackId = wanted
            } else {
                nextTrackId = snap.tracks.first?.trackId
            }
            selectedTrackId = nextTrackId

            let nextMixSel = ui.mixSelection ?? .transition(index: 0)
            mixSelection = nextMixSel

            let preferredTab = ui.activeTab ?? (snap.plan != nil ? .mix : .library)
            tab = preferredTab
            hasHydratedInitialTab = true

            hydratedProjectId = snap.project.id
            lastPersistedUiSignature = Self.uiSignature(
                tab: preferredTab,
                selectedTrackId: nextTrackId,
                mixSelection: nextMixSel
            )
        } else {
            if let current = selectedTrackId, snap.tracks.contains(where: { $0.trackId == current }) {
                // mantém
            } else {
                selectedTrackId = snap.tracks.first?.trackId
            }
            if !hasHydratedInitialTab {
                tab = snap.plan != nil ? .mix : .library
                hasHydratedInitialTab = true
            }
        }

        syncSelectedTrackFromMixSelection()
        if let tid = selectedTrackId, waveformCache[tid] == nil {
            Task { [weak self] in
                _ = await self?.loadWaveform(tid)
            }
        }
    }

    public func updateLlmHealth(_ next: LlmReviewHealth) {
        if var current = health {
            current.llmReview = next
            health = current
        }
    }

    public func setTab(_ next: StudioTab) {
        tab = next
        if next == .mix {
            syncSelectedTrackFromMixSelection()
        }
    }

    public func selectInMix(_ sel: MixSelection) {
        mixSelection = sel
        if case .track(let idx) = sel, let plan, plan.tracks.indices.contains(idx), let tid = plan.tracks[idx].trackId {
            selectedTrackId = tid
        }
    }

    public func openFxForTrack(_ trackId: String) {
        selectedTrackId = trackId
        setTab(.fxlab)
    }

    // MARK: - Gestão de Projetos

    private func resetForProjectSwitch() {
        audioEngine.pause()
        djConsole.clearCache()
        waveformCache.removeAll()
        camelotMatrixData = nil
        audit = nil
        reviewOpen = false
        diagnosticUrl = nil
    }

    @discardableResult
    public func createProject(
        name: String,
        directory: String? = nil,
        description: String = ""
    ) async -> Bool {
        do {
            let res = try await api.createProject(name: name, directory: directory, description: description)
            resetForProjectSwitch()
            applySnapshot(res.snapshot, restoreUi: true)
            pushToast("Projeto criado: \(res.snapshot.project.name)")
            if let jobId = res.jobId {
                startTrackingJob(jobId)
            }
            return true
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return false
        }
    }

    public func openProject(_ projectId: String) async {
        guard projectId != project?.id else { return }
        do {
            let res = try await api.openProject(projectId)
            resetForProjectSwitch()
            applySnapshot(res.snapshot, restoreUi: true)
            pushToast("Projeto aberto: \(res.snapshot.project.name)")
            if let jobId = res.jobId {
                startTrackingJob(jobId)
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    @discardableResult
    public func openProjectPath(_ path: String, name: String? = nil) async -> Bool {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        do {
            let res = try await api.openProjectPath(trimmed, name: name)
            resetForProjectSwitch()
            applySnapshot(res.snapshot, restoreUi: true)
            projectsOpen = false
            pushToast("Projeto aberto: \(res.snapshot.project.name)")
            if let jobId = res.jobId {
                startTrackingJob(jobId)
            }
            return true
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return false
        }
    }

    @discardableResult
    public func updateProject(
        projectId: String,
        name: String? = nil,
        description: String? = nil,
        activeModelPath: String? = nil,
        clearActiveModel: Bool = false
    ) async -> Bool {
        do {
            let payload = UpdateProjectPayload(
                name: name,
                description: description,
                activeModelPath: activeModelPath,
                clearActiveModel: clearActiveModel ? true : nil
            )
            let res = try await api.updateProject(projectId, payload: payload)
            projects = res.projects
            if res.project.id == project?.id {
                project = res.project
            }
            return true
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return false
        }
    }

    @discardableResult
    public func renameProject(_ projectId: String, name: String, description: String? = nil) async -> Bool {
        let ok = await updateProject(projectId: projectId, name: name, description: description)
        if ok, let updated = projects.first(where: { $0.id == projectId }) {
            pushToast("Projeto renomeado para \"\(updated.name)\"")
        }
        return ok
    }

    public func duplicateProject(_ projectId: String, name: String? = nil, switchToNew: Bool = true) async {
        do {
            let res = try await api.duplicateProject(projectId, name: name, switchToNew: switchToNew)
            if switchToNew {
                resetForProjectSwitch()
                applySnapshot(res.snapshot, restoreUi: true)
            } else {
                projects = res.snapshot.projects
            }
            pushToast("Projeto duplicado: \(res.snapshot.project.name)")
            if let jobId = res.jobId {
                startTrackingJob(jobId)
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func deleteProject(_ projectId: String, deleteFiles: Bool = false) async {
        let wasActive = projectId == project?.id
        do {
            let res = try await api.deleteProject(projectId, deleteFiles: deleteFiles)
            if wasActive {
                resetForProjectSwitch()
            }
            applySnapshot(res.snapshot, restoreUi: wasActive)
            pushToast(deleteFiles ? "Projeto e pasta apagados" : "Projeto removido da lista")
            if let jobId = res.jobId {
                startTrackingJob(jobId)
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func dismissMissingFiles() async {
        missingFiles = []
        _ = try? await api.dismissMissingFiles()
    }

    public func selectActiveModel(_ modelPath: String?) async {
        activeModelPath = modelPath
        if let projectId = project?.id {
            let payload = UpdateProjectPayload(
                activeModelPath: modelPath,
                clearActiveModel: modelPath == nil ? true : nil
            )
            if let _ = try? await api.updateProject(projectId, payload: payload) {
                await refreshState()
            }
        }
        pushToast(modelPath != nil ? "Modelo treinado ativado para este projeto" : "Voltando ao modelo padrão")
    }

    // MARK: - Biblioteca & Importação

    public func importPaths(
        _ paths: [String],
        reanalyze: Bool = false,
        useStems: Bool = false,
        noNeural: Bool = true
    ) async {
        guard !paths.isEmpty else { return }
        do {
            let res = try await api.importPaths(paths, reanalyze: reanalyze, useStems: useStems, noNeural: noNeural)
            await pollJob(res.jobId)
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func uploadFileURLs(_ fileURLs: [URL]) async {
        guard !fileURLs.isEmpty else { return }
        do {
            let res = try await api.uploadFiles(fileURLs)
            await pollJob(res.jobId)
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func loadDemoPack() async {
        do {
            let res = try await api.loadDemoPack()
            await pollJob(res.jobId)
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func deleteTrack(_ trackId: String) async {
        do {
            _ = try await api.deleteTrack(trackId)
            tracks.removeAll { $0.trackId == trackId }
            waveformCache.removeValue(forKey: trackId)
            if selectedTrackId == trackId {
                selectedTrackId = tracks.first?.trackId
            }
            pushToast("Música removida")
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    @discardableResult
    public func loadWaveform(_ trackId: String) async -> TrackWaveformData? {
        if let cached = waveformCache[trackId] {
            return cached
        }
        do {
            let wf = try await api.trackWaveform(trackId)
            waveformCache[trackId] = wf
            return wf
        } catch {
            return nil
        }
    }

    public func pickAndImportAudioFiles() async {
        let paths = await NativeDialogs.pickAudioFiles()
        await importPaths(paths)
    }

    public func pickAndImportAudioFolder() async {
        let dirs = await NativeDialogs.pickAudioFolder()
        await importPaths(dirs)
    }

    @discardableResult
    public func pickAndOpenProjectFolder() async -> Bool {
        guard let picked = await NativeDialogs.pickProjectFolder() else { return false }
        return await openProjectPath(picked)
    }

    public func pickAndLoadPlan() async {
        guard let path = await NativeDialogs.pickMixPlan() else { return }
        await loadPlan(path: path)
    }

    public func pickAndSavePlan(defaultName: String = "mix.yaml") async {
        guard let dest = await NativeDialogs.saveMixPlanDialog(defaultName: defaultName) else { return }
        await savePlan(path: dest)
    }

    // MARK: - Reprodução & Console DJ

    public func playSource(_ meta: AudioSourceMeta, startSec: Double = 0) {
        djConsole.pauseAllDecks()
        var resolvedMeta = meta
        if let abs = api.resolveURL(meta.url) {
            resolvedMeta.url = abs.absoluteString
        }
        Task {
            await audioEngine.loadAndPlay(meta: resolvedMeta, startAtSec: startSec)
        }
    }

    public func playTrack(_ track: TrackSummary, at sec: Double? = nil) {
        let url = api.trackAudioURL(trackId: track.trackId).absoluteString
        if sec == nil, audioEngine.meta?.url == url, audioEngine.playing {
            audioEngine.pause()
            return
        }
        let cachedWf = waveformCache[track.trackId]
        let meta = AudioSourceMeta(
            id: "track-\(track.trackId)",
            title: track.name,
            subtitle: String(format: "%.1f BPM · %@ (%@)", track.bpm, track.key, track.keyName),
            url: url,
            resolvedPath: track.path,
            badge: "Música",
            accent: .cyan,
            bpm: track.bpm,
            musicalKey: track.key,
            trackId: track.trackId,
            deckLabel: "DECK",
            waveform: cachedWf?.waveform
        )
        playSource(meta, startSec: sec ?? 0)
        if cachedWf == nil {
            Task { [weak self] in
                guard let self else { return }
                if let wf = await self.loadWaveform(track.trackId) {
                    self.audioEngine.updateMeta(waveform: wf.waveform, forURL: url)
                }
            }
        }
    }

    public func playFullMix(startSec: Double = 0) {
        guard let lastRender else { return }
        let url = api.resolveURL(lastRender.audioUrl)?.absoluteString ?? lastRender.audioUrl
        let localPath = FileManager.default.fileExists(atPath: lastRender.exportedPath) ? lastRender.exportedPath : nil
        let meta = AudioSourceMeta(
            id: "master-\(lastRender.audioUrl)",
            title: "Master do Set",
            subtitle: String(format: "%.1f LUFS · pico %.1f dBTP", lastRender.lufs, lastRender.truePeakDb),
            url: url,
            resolvedPath: localPath,
            badge: "Mix",
            accent: .mint,
            deckLabel: "MASTER",
            waveform: lastRender.waveform,
            transitionSpans: lastRender.transitionSpansSec
        )
        playSource(meta, startSec: startSec)
    }

    public func playTransitionsPreview() {
        guard let previewUrl = lastRender?.previewUrl else { return }
        let url = api.resolveURL(previewUrl)?.absoluteString ?? previewUrl
        let meta = AudioSourceMeta(
            id: "preview-\(previewUrl)",
            title: "Só as transições",
            subtitle: "Trechos costurados das transições do mix exportado",
            url: url,
            badge: "Prévia",
            accent: .violet,
            deckLabel: "PRÉVIA"
        )
        playSource(meta, startSec: 0)
    }

    public func playAbClip(slot: AbVoteChoice, clip: AbTestClip, transitionIndex idx: Int) {
        let tr = plan?.transitions.indices.contains(idx) == true ? plan?.transitions[idx] : nil
        let label = slot == .a ? "A" : "B"
        let url = api.resolveURL(clip.audioUrl)?.absoluteString ?? clip.audioUrl
        let meta = AudioSourceMeta(
            id: "ab-\(slot.rawValue)-\(clip.audioUrl)",
            title: "Versão \(label)",
            subtitle: tr.map { "\($0.fromName) → \($0.toName) · comparação às cegas" } ?? "Comparação às cegas",
            url: url,
            badge: "Às cegas",
            accent: .violet,
            highlightStart: clip.transitionStartSec,
            highlightEnd: clip.transitionEndSec,
            deckLabel: label
        )
        playSource(meta, startSec: 0)
    }

    public func openConsoleWithTrack(_ trackId: String) {
        guard let trk = tracks.first(where: { $0.trackId == trackId }) else { return }
        let planEntry = plan?.tracks.first(where: { $0.trackId == trackId })
        let startSec = planEntry?.cueInSec ?? 0
        let wf = waveformCache[trackId]
        Task { [weak self] in
            guard let self else { return }
            await self.djConsole.loadTrack(.A, track: trk, waveform: wf, startSec: startSec, cueSec: startSec)
            if wf == nil, let loaded = await self.loadWaveform(trackId) {
                self.djConsole.updateDeckWaveform(.A, trackId: trackId, waveform: loaded)
            }
        }
        setTab(.console)
    }

    public func openConsoleWithTransition(_ idx: Int) {
        guard let plan, plan.transitions.indices.contains(idx) else {
            setTab(.console)
            return
        }
        let tr = plan.transitions[idx]
        let entryA = plan.tracks.first(where: { $0.id == tr.fromId })
        let entryB = plan.tracks.first(where: { $0.id == tr.toId })
        if let tidA = entryA?.trackId,
           let tidB = entryB?.trackId,
           let trackA = tracks.first(where: { $0.trackId == tidA }),
           let trackB = tracks.first(where: { $0.trackId == tidB }) {
            let preRollSec = max(6.0, Double(tr.beats + 8) * (60.0 / max(60.0, trackA.bpm)))
            let startA = max(0.0, (entryA?.cueOutSec ?? trackA.duration * 0.75) - preRollSec)
            let startB = max(0.0, entryB?.cueInSec ?? 0)
            djConsole.pauseAllDecks()
            djConsole.setCrossfader(-1)
            djConsole.setMasterDeck(.A)

            let wfA = waveformCache[trackA.trackId]
            let wfB = waveformCache[trackB.trackId]
            Task { [weak self] in
                guard let self else { return }
                async let loadA: Void = self.djConsole.loadTrack(.A, track: trackA, waveform: wfA, startSec: startA, cueSec: startA)
                async let loadB: Void = self.djConsole.loadTrack(.B, track: trackB, waveform: wfB, startSec: startB, cueSec: startB)
                _ = await (loadA, loadB)
                self.djConsole.syncDeckToOther(.B)
                if wfA == nil, let loaded = await self.loadWaveform(trackA.trackId) {
                    self.djConsole.updateDeckWaveform(.A, trackId: trackA.trackId, waveform: loaded)
                }
                if wfB == nil, let loaded = await self.loadWaveform(trackB.trackId) {
                    self.djConsole.updateDeckWaveform(.B, trackId: trackB.trackId, waveform: loaded)
                }
            }
        }
        setTab(.console)
    }

    // MARK: - Planejamento, MixPlan, Otimização & Histórico

    public func createAutoPlan(_ payload: AutoPlanRequestPayload) async {
        do {
            let res = try await api.createAutoPlan(payload)
            if payload.autoReview, payload.saveReviewApiKey, let key = payload.reviewApiKey, !key.isEmpty {
                Task { await self.refreshHealth() }
            }
            await pollJob(res.jobId) { [weak self] doneJob in
                guard let self else { return }
                self.mixSelection = .transition(index: 0)
                self.setTab(.mix)
                if doneJob.result?.objectValue?["conflict"]?.boolValue == true {
                    self.reviewOpen = true
                }
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func loadPlan(path: String) async {
        do {
            let res = try await api.loadPlan(path: path)
            plan = res.plan
            mixSelection = .transition(index: 0)
            pushToast("mix.yaml importado para o projeto")
            if let jobId = res.jobId {
                await pollJob(jobId)
            } else {
                await refreshState()
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    public func savePlan(path: String? = nil) async {
        do {
            let res = try await api.savePlan(path: path)
            pushToast("mix.yaml salvo em \(res.savedPath)")
            await refreshState()
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    @discardableResult
    public func updateYaml(_ yamlText: String) async -> Bool {
        do {
            let res = try await api.updateYaml(yamlText)
            plan = res.plan
            pushToast("Alterações do mix.yaml aplicadas")
            return true
        } catch {
            handlePlanError(error, fallback: "mix.yaml inválido")
            return false
        }
    }

    public func undoPlan() async {
        do {
            let res = try await api.undoPlan()
            plan = res.plan
            pushToast("Desfeito: \(res.label)")
        } catch {
            handlePlanError(error, fallback: "Não foi possível desfazer")
        }
    }

    public func redoPlan() async {
        do {
            let res = try await api.redoPlan()
            plan = res.plan
            pushToast("Refeito: \(res.label)")
        } catch {
            handlePlanError(error, fallback: "Não foi possível refazer")
        }
    }

    public func updatePlanTrack(_ trackIndex: Int, patch: UpdatePlanTrackPatch) async {
        do {
            let res = try await api.updatePlanTrack(trackIndex, patch: patch)
            plan = res.plan
        } catch {
            handlePlanError(error, fallback: "Erro ao atualizar a música")
        }
    }

    public func reorderPlanTracks(_ order: [String]) async {
        do {
            let res = try await api.reorderPlanTracks(order)
            plan = res.plan
        } catch {
            handlePlanError(error, fallback: "Erro ao reordenar")
        }
    }

    public func updateTransition(_ idx: Int, patch: UpdateTransitionPatch) async {
        do {
            let res = try await api.updateTransition(idx, patch: patch)
            plan = res.plan
        } catch {
            handlePlanError(error, fallback: "Erro ao atualizar a transição")
        }
    }

    public func optimizeTransition(_ idx: Int, steps: Int = 120, style: TransitionStyle? = nil) async {
        do {
            let res = try await api.optimizeTransition(idx, steps: steps, style: style)
            plan = res.plan
            let imp = res.ddspMetrics["improvement_pct"] ?? 0
            let sign = imp >= 0 ? "+" : ""
            pushToast(String(format: "Transição otimizada: %@%.0f%% melhor que um crossfade simples", sign, imp))
        } catch {
            handlePlanError(error, fallback: "Erro ao otimizar a transição")
        }
    }

    @discardableResult
    public func auditionTransition(_ idx: Int) async -> TransitionAudition? {
        do {
            let aud = try await api.auditionTransition(idx)
            let tr = plan?.transitions.indices.contains(idx) == true ? plan?.transitions[idx] : nil
            await refreshState()
            let title = tr.map { "\($0.fromName) → \($0.toName)" } ?? "Transição \(idx + 1)"
            let subtitle: String
            if let tr {
                let styleTitle = MusicMetadata.transitionStyleMeta[tr.style]?.title ?? tr.style.rawValue
                subtitle = "\(styleTitle) · \(tr.beats) batidas"
            } else {
                subtitle = "Prévia da transição"
            }
            let url = api.resolveURL(aud.audioUrl)?.absoluteString ?? aud.audioUrl
            playSource(
                AudioSourceMeta(
                    id: "tr-\(idx)-\(aud.audioUrl)",
                    title: title,
                    subtitle: subtitle,
                    url: url,
                    badge: "Transição",
                    accent: .violet,
                    highlightStart: aud.transitionStartSec,
                    highlightEnd: aud.transitionEndSec,
                    bpm: tr?.bpmA,
                    musicalKey: tr.map { "\($0.keyA) → \($0.keyB)" },
                    deckLabel: "A → B",
                    fromTitle: tr?.fromName,
                    toTitle: tr?.toName
                ),
                startSec: 0
            )
            return aud
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    public func startAbTest(_ idx: Int) async -> AbTestData? {
        do {
            let res = try await api.startAbTest(idx)
            var result: AbTestData?
            await pollJob(res.jobId) { doneJob in
                result = doneJob.result?.decode(AbTestData.self)
            }
            return result
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    public func voteAbTest(_ testId: String, choice: AbVoteChoice) async -> AbVoteResult? {
        do {
            let res = try await api.voteAbTest(testId, choice: choice)
            listening = res.listeningTests
            return res
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    // MARK: - Auditoria & Revisão por IA

    public func refreshAudit() async {
        guard plan != nil, auditSupported else {
            audit = nil
            return
        }
        do {
            audit = try await api.auditPlan()
        } catch {
            audit = nil
            if let apiErr = error as? APIError, apiErr.status == 404 || apiErr.status == 405 {
                auditSupported = false
            }
        }
    }

    public func reviewPlan(_ payload: ReviewPlanRequestPayload) async {
        do {
            let res = try await api.reviewPlan(payload)
            if payload.saveApiKey, let key = payload.apiKey, !key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Task { await self.refreshHealth() }
            }
            await pollJob(res.jobId) { [weak self] _ in
                self?.reviewOpen = true
            }
        } catch {
            handlePlanError(error, fallback: "Erro ao iniciar a revisão com IA")
        }
    }

    public func applyPendingReview(overwrite: Bool = false) async {
        do {
            let res = try await api.applyPendingReview(overwrite: overwrite)
            plan = res.plan
            lastReview = res.review
            pendingReview = nil
            pushToast("Revisão da IA aplicada ao mix")
            await refreshState()
        } catch {
            handlePlanError(error, fallback: "Não foi possível aplicar a revisão")
        }
    }

    public func discardPendingReview() async {
        do {
            _ = try await api.discardPendingReview()
            pendingReview = nil
            pushToast("Revisão descartada; o mix continua como está")
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    @discardableResult
    public func saveAiGatewayKey(_ apiKey: String) async -> LlmReviewHealth? {
        do {
            let res = try await api.saveAiGatewayKey(apiKey)
            updateLlmHealth(res.llmReview)
            pushToast("Chave da Vercel AI Gateway salva")
            return res.llmReview
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    @discardableResult
    public func deleteAiGatewayKey() async -> LlmReviewHealth? {
        do {
            let res = try await api.deleteAiGatewayKey()
            updateLlmHealth(res.llmReview)
            pushToast("Chave salva removida")
            return res.llmReview
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    public func listReviews() async throws -> ListReviewsResponse {
        try await api.listReviews()
    }

    public func getReview(_ reviewId: String) async throws -> SavedReviewDetail {
        try await api.getReview(reviewId)
    }

    @discardableResult
    public func deleteReview(_ reviewId: String) async -> Bool {
        do {
            _ = try await api.deleteReview(reviewId)
            pushToast("Revisão removida")
            return true
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return false
        }
    }

    // MARK: - FX Lab, Camelot, Export & Treino

    public func fxPreviewAction(_ payload: FxPreviewRequestPayload) async -> FxPreviewData? {
        do {
            let res = try await api.fxPreview(payload)
            fxPreview = res
            return res
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    @discardableResult
    public func fxApplyToPlan(_ payload: FxApplyRequestPayload) async -> Bool {
        do {
            let res = try await api.fxApplyToPlan(payload)
            plan = res.plan
            pushToast("Efeito aplicado à música no mix")
            return true
        } catch {
            handlePlanError(error, fallback: "Erro ao aplicar efeito no mix")
            return false
        }
    }

    public func fxExport(_ payload: FxExportRequestPayload) async -> String? {
        do {
            let res = try await api.fxExport(payload)
            pushToast("Áudio com efeito salvo em \(res.exportedPath)")
            return res.exportedPath
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    @discardableResult
    public func camelotMatrix() async -> CamelotMatrixData? {
        do {
            let res = try await api.camelotMatrix()
            camelotMatrixData = res
            return res
        } catch {
            pushToast(error.localizedDescription, kind: .err)
            return nil
        }
    }

    public func renderMix(_ payload: RenderMixRequestPayload) async {
        do {
            let res = try await api.renderMix(payload)
            if let updatedPlan = res.plan {
                plan = updatedPlan
            }
            await pollJob(res.jobId)
        } catch {
            handlePlanError(error, fallback: "Erro ao exportar o mix")
        }
    }

    public func startTraining(_ payload: TrainRequestPayload) async {
        do {
            trainHistory = []
            let res = try await api.startTraining(payload)
            await pollJob(res.jobId) { [weak self] doneJob in
                guard let self else { return }
                if let ckpt = doneJob.result?.objectValue?["checkpoint_path"]?.stringValue {
                    self.activeModelPath = ckpt
                    if let projectId = self.project?.id {
                        Task {
                            _ = try? await self.api.updateProject(
                                projectId,
                                payload: UpdateProjectPayload(activeModelPath: ckpt)
                            )
                        }
                    }
                }
            }
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    // MARK: - Polling & Cancelamento de Tarefas

    public func startTrackingJob(_ jobId: String, onDone: (@MainActor (JobStatus) -> Void)? = nil) {
        activeJobPollTask?.cancel()
        activeJobPollTask = Task { [weak self] in
            await self?.pollJob(jobId, onDone: onDone)
        }
    }

    public func pollJob(_ jobId: String, onDone: (@MainActor (JobStatus) -> Void)? = nil) async {
        do {
            let finalJob = try await api.pollJob(jobId) { [weak self] job in
                guard let self else { return }
                self.activeJob = job
                if job.kind == "train", let histVal = job.extra["history"],
                   let decodedHist = histVal.decode([TrainEpochPoint].self) {
                    self.trainHistory = decodedHist
                }
            }

            switch finalJob.status {
            case .error:
                pushToast(finalJob.error ?? "Erro no processamento", kind: .err)
            case .cancelled:
                pushToast(finalJob.message.isEmpty ? "Tarefa cancelada" : finalJob.message, kind: .ok)
            case .done:
                if finalJob.result?.objectValue?["conflict"]?.boolValue == true {
                    pushToast(
                        finalJob.message.isEmpty ? "O mix mudou durante a revisão" : finalJob.message,
                        kind: .err
                    )
                    onDone?(finalJob)
                } else {
                    pushToast(finalJob.message.isEmpty ? "Concluído" : finalJob.message, kind: .ok)
                    onDone?(finalJob)
                }
            case .queued, .running:
                break
            }
            await refreshState()
        } catch is CancellationError {
            // Polling substituído ou cancelado
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }

        try? await Task.sleep(nanoseconds: 1_400_000_000)
        if activeJob?.id == jobId {
            activeJob = nil
        }
    }

    public func cancelActiveJob() async {
        guard let job = activeJob else { return }
        do {
            activeJob = try await api.cancelJob(job.id)
        } catch {
            pushToast(error.localizedDescription, kind: .err)
        }
    }

    // MARK: - Conflito Otimista (409 / 412) & Avisos

    public func handlePlanError(_ error: Error, fallback: String) {
        let message: String
        if let apiErr = error as? APIError {
            message = apiErr.message
        } else if !error.localizedDescription.isEmpty {
            message = error.localizedDescription
        } else {
            message = fallback
        }

        errorMessage = message
        pushToast(message, kind: .err)

        if isPlanConflict(error) {
            Task { [weak self] in
                guard let self else { return }
                await self.refreshState()
                self.errorMessage = nil
            }
        }
    }

    public func pushToast(_ message: String, kind: ToastItem.Kind = .ok) {
        let item = ToastItem(message: message, kind: kind)
        var next = Array(toasts.suffix(3))
        next.append(item)
        toasts = next

        let ttlNs: UInt64 = kind == .err ? 7_000_000_000 : 4_500_000_000
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: ttlNs)
            self?.dismissToast(id: item.id)
        }
    }

    public func dismissToast(id: UUID) {
        toasts.removeAll { $0.id == id }
    }

    public func clearError() {
        errorMessage = nil
    }

    // MARK: - Efeitos Colaterais Debounced

    private func syncSelectedTrackFromMixSelection() {
        guard tab == .mix, case .track(let index) = mixSelection, let plan else { return }
        if plan.tracks.indices.contains(index), let tid = plan.tracks[index].trackId {
            if selectedTrackId != tid {
                selectedTrackId = tid
            }
        }
    }

    private func scheduleUiPersist() {
        guard let activeProjectId = project?.id,
              hydratedProjectId == activeProjectId,
              hasHydratedInitialTab,
              backendConnected else {
            return
        }
        let payload = ProjectUiState(
            activeTab: tab,
            selectedTrackId: selectedTrackId,
            mixSelection: mixSelection
        )
        let sig = Self.uiSignature(tab: tab, selectedTrackId: selectedTrackId, mixSelection: mixSelection)
        guard sig != lastPersistedUiSignature else { return }

        uiPersistTask?.cancel()
        uiPersistTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 600_000_000)
            guard !Task.isCancelled, let self else { return }
            self.lastPersistedUiSignature = sig
            _ = try? await self.api.updateProject(
                activeProjectId,
                payload: UpdateProjectPayload(uiState: payload)
            )
        }
    }

    private func scheduleAuditRefresh() {
        auditTask?.cancel()
        guard plan != nil, auditSupported else {
            audit = nil
            return
        }
        auditTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 300_000_000)
            guard !Task.isCancelled, let self else { return }
            await self.refreshAudit()
        }
    }

    private static func uiSignature(tab: StudioTab, selectedTrackId: String?, mixSelection: MixSelection) -> String {
        let sel: String
        switch mixSelection {
        case .track(let idx): sel = "track:\(idx)"
        case .transition(let idx): sel = "transition:\(idx)"
        }
        return "\(tab.rawValue)|\(selectedTrackId ?? "")|\(sel)"
    }
}

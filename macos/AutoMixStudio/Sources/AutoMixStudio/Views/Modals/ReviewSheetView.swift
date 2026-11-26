import AppKit
import AutoMixCore
import SwiftUI

/// Folha de revisão do mix com IA (paridade completa com `ReviewModal.tsx`):
/// - Chave Google Gemini (`PUT`/`DELETE`), modelo sugerido/personalizado e opções avançadas
/// - Progresso ao vivo com logs
/// - Conflito pendente (`PendingReviewData`) com Aplicar / Descartar
/// - Relatório da última revisão (`ReviewReportData`)
/// - Aba "Outputs salvos" com histórico, cópia de texto/JSON, revelar no Finder, exclusão e visualizador completo da transcrição LLM (`reasoning`, `text`, `tool_call`, `tool_result`, `file`)
public struct ReviewSheetView: View {
    private enum ModalTab: String, CaseIterable, Identifiable {
        case review
        case outputs
        var id: String { rawValue }
    }

    @Bindable private var store: StudioStore
    @Environment(\.dismiss) private var dismiss

    @State private var modalTab: ModalTab = .review
    @State private var modelId: String = "gemini-4-hydrogen"
    @State private var customModel: String = ""
    @State private var apiKey: String = ""
    @State private var saveKey: Bool = true
    @State private var savingKey: Bool = false
    @State private var removingKey: Bool = false
    @State private var keyError: String?
    @State private var showKeyInput: Bool = false

    @State private var instructions: String = ""
    @State private var allowReorder: Bool = true
    @State private var allowAudioAudit: Bool = true
    @State private var includeDiagImg: Bool = false
    @State private var includeTransitionAudio: Bool = false
    @State private var maxTurns: Int = 10
    @State private var ddspSteps: Int = 120
    @State private var showAdvanced: Bool = false

    @State private var loadingAudit: Bool = false
    @State private var pendingAction: String?

    @State private var savedReviews: [SavedReviewSummary] = []
    @State private var reviewsDir: String?
    @State private var loadingList: Bool = false
    @State private var selectedReviewId: String?
    @State private var selectedDetail: SavedReviewDetail?
    @State private var loadingDetail: Bool = false
    @State private var deletingId: String?
    @State private var copiedMode: String?

    public init(store: StudioStore) {
        self.store = store
    }

    private var llmHealth: LlmReviewHealth? {
        store.health?.llmReview
    }

    private var defaultModel: String {
        llmHealth?.defaultModel ?? "gemini-4-hydrogen"
    }

    private var isConfigured: Bool {
        (llmHealth?.configured == true) || !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var customTrimmed: String {
        customModel.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var customModelInvalid: Bool {
        modelId == "__custom__" && !customTrimmed.isEmpty && !Self.isAllowedLlmModel(customTrimmed)
    }

    private var activeModel: String {
        if modelId == "__custom__" {
            return customTrimmed.isEmpty ? defaultModel : customTrimmed
        }
        return modelId
    }

    private var openIssues: [PlainIssue] {
        guard let audit = store.audit else { return [] }
        return audit.issues
            .filter { !$0.resolved && $0.severity != .info }
            .map(AuditTranslator.toPlainIssue)
    }

    private var reviewListSelection: Binding<String?> {
        Binding(
            get: { selectedReviewId },
            set: { next in
                guard let next, next != selectedReviewId else { return }
                Task { await loadReviewDetail(next) }
            }
        )
    }

    public var body: some View {
        VStack(spacing: 0) {
            headerView

            Divider()

            if modalTab == .review {
                reviewTabContent
                Divider()
                reviewFooter
            } else {
                outputsTabContent
                Divider()
                outputsFooter
            }
        }
        .frame(width: 820, height: 700)
        .task {
            modelId = defaultModel
            await refreshAudit()
            await refreshSavedReviews(preferId: store.lastReview?.reviewId)
        }
    }

    // MARK: - Cabeçalho

    private var headerView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.shield.fill")
                            .foregroundStyle(Color.studioFX)
                        Text("Revisar mix com IA")
                            .font(.title2.weight(.semibold))
                            .foregroundStyle(Color.studioFG)
                    }
                    Text("Um modelo de linguagem ouve, confere e corrige o mix: pontos de entrada e saída, graves, vozes e estilos.")
                        .font(.subheadline)
                        .foregroundStyle(Color.studioMuted)
                }

                Spacer()

                statusBadge
            }

            Picker("Modo", selection: $modalTab) {
                Text("Revisão").tag(ModalTab.review)
                Text(savedReviews.isEmpty ? "Outputs salvos" : "Outputs salvos (\(savedReviews.count))")
                    .tag(ModalTab.outputs)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 320)
            .onChange(of: modalTab) { _, next in
                if next == .outputs && savedReviews.isEmpty {
                    Task { await refreshSavedReviews() }
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.top, 18)
        .padding(.bottom, 12)
    }

    @ViewBuilder
    private var statusBadge: some View {
        if store.pendingReview != nil {
            BadgePill("Revisão pendente", color: .studioWarn, icon: "exclamationmark.triangle.fill")
        } else if let job = store.activeJob, job.isActive, (job.kind == "review" || job.kind == "auto_plan") {
            BadgePill("Revisando \(Int((job.progress * 100).rounded()))%", color: .studioFX, icon: "sparkles")
        } else if let audit = store.audit {
            BadgePill("Nota \(Int(audit.overallScore.rounded()))", color: openIssues.isEmpty ? .studioOK : .studioAccent)
        } else if isConfigured {
            BadgePill("Pronto", color: .studioOK, icon: "checkmark.circle.fill")
        } else {
            BadgePill("Chave pendente", color: .studioWarn, icon: "key.fill")
        }
    }

    // MARK: - Aba Revisão

    private var reviewTabContent: some View {
        Form {
            if let job = store.activeJob, job.isActive, (job.kind == "review" || job.kind == "auto_plan") {
                Section("Progresso da revisão") {
                    liveReviewProgressCard(job)
                }
            }

            if let pending = store.pendingReview {
                Section("Conflito pendente") {
                    pendingReviewCard(pending)
                }
            }

            Section("Situação atual") {
                currentAuditSection
            }

            Section("Configuração da IA") {
                configurationSection
            }

            if let lastReview = store.lastReview {
                Section("Última revisão") {
                    lastReviewSection(lastReview)
                }
            }
        }
        .formStyle(.grouped)
        .studioScrollEdgeEffect()
    }

    private func liveReviewProgressCard(_ job: JobStatus) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                ProgressView()
                    .controlSize(.small)
                Text(job.message.isEmpty ? "Revisão com IA em andamento…" : job.message)
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("\(Int((job.progress * 100).rounded()))%")
                    .studioNumericFont(.callout, weight: .semibold)
                    .foregroundStyle(Color.studioAccent)
                Button("Cancelar") {
                    Task { await store.cancelActiveJob() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(job.cancelRequested == true)
            }

            ProgressView(value: max(0.03, min(1.0, job.progress)))
                .tint(Color.studioFX)

            if !job.logs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(job.logs.suffix(20).enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .studioNumericFont(.caption2)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
                .frame(maxHeight: 96)
                .padding(8)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color.studioEditorBackground)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.studioLine, lineWidth: 1)
                )
            }
        }
        .padding(.vertical, 4)
    }

    private func pendingReviewCard(_ pending: PendingReviewData) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(Color.studioWarn)
                Text("Revisão guardada sem aplicar")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
            }

            Text(
                "A IA terminou depois que o mix mudou, então nada foi sobrescrito. A revisão levaria a nota de \(Int(pending.review.scoreBefore.rounded())) para \(Int(pending.review.scoreAfter.rounded()))."
            )
            .font(.callout)
            .foregroundStyle(Color.studioMuted)

            if !pending.userChanges.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("O que mudou no mix depois que a revisão começou:")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(pending.userChanges, id: \.self) { item in
                        Text("• \(item)")
                            .font(.caption)
                            .foregroundStyle(Color.studioFG)
                    }
                }
            } else {
                Text("O mix voltou a ficar igual ao que a IA revisou: dá para usar a revisão sem perder nada.")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            }

            if !pending.review.summary.isEmpty {
                Text(pending.review.summary)
                    .font(.callout)
                    .foregroundStyle(Color.studioMuted)
            }

            if !pending.review.changes.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text(
                        "O que a revisão da IA alteraria (\(pending.review.changes.count) \(pending.review.changes.count == 1 ? "mudança" : "mudanças")):"
                    )
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                    ForEach(pending.review.changes) { ch in
                        VStack(alignment: .leading, spacing: 1) {
                            Text("\(ch.step). \(ch.summary)")
                                .font(.callout.weight(.medium))
                                .foregroundStyle(Color.studioFG)
                            if !ch.reason.isEmpty {
                                Text(ch.reason)
                                    .font(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                Button(
                    pending.userChanges.isEmpty
                        ? "Usar a revisão"
                        : "Usar a revisão e descartar essas mudanças"
                ) {
                    Task {
                        pendingAction = "apply"
                        defer { pendingAction = nil }
                        await store.applyPendingReview(overwrite: !pending.userChanges.isEmpty)
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(store.isBusy || pendingAction != nil)

                Button("Manter o mix como está") {
                    Task {
                        pendingAction = "discard"
                        defer { pendingAction = nil }
                        await store.discardPendingReview()
                    }
                }
                .buttonStyle(.bordered)
                .disabled(pendingAction != nil)

                if let reviewId = pending.review.reviewId {
                    Button {
                        openSavedOutput(reviewId)
                    } label: {
                        Label("Ver output completo", systemImage: "doc.text")
                    }
                    .buttonStyle(.borderless)
                }
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color.studioWarn.opacity(0.09))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.studioWarn.opacity(0.40), lineWidth: 1)
        )
    }

    @ViewBuilder
    private var currentAuditSection: some View {
        HStack {
            if let audit = store.audit {
                Text("Nota atual: \(Int(audit.overallScore.rounded()))")
                    .studioNumericFont(.callout, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
            } else {
                Text("Conferência automática")
                    .font(.callout.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
            }

            Spacer()

            Button {
                Task { await refreshAudit() }
            } label: {
                Label("Atualizar", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(loadingAudit)
        }

        if store.audit != nil {
            if openIssues.isEmpty {
                Label(
                    "Nenhum problema encontrado. A IA ainda pode refinar detalhes.",
                    systemImage: "checkmark.circle.fill"
                )
                .font(.callout)
                .foregroundStyle(Color.studioOK)
            } else {
                ForEach(openIssues) { issue in
                    ReviewIssueRowView(issue: issue)
                }
            }
        } else {
            Text(loadingAudit ? "Conferindo o mix…" : "Conferência automática indisponível neste servidor.")
                .font(.callout)
                .foregroundStyle(Color.studioSubtle)
        }
    }

    @ViewBuilder
    private var configurationSection: some View {
        let envVar = llmHealth?.envVar ?? "GEMINI_API_KEY"

        if llmHealth?.configured == true {
            HStack(spacing: 10) {
                Image(systemName: "key.fill")
                    .foregroundStyle(Color.studioOK)

                Text(keySourceDescription(envVar: envVar))
                    .font(.callout)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(1)

                Spacer()

                Button(showKeyInput ? "Cancelar" : "Trocar chave") {
                    showKeyInput.toggle()
                    keyError = nil
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                if llmHealth?.hasSavedKey == true {
                    Button("Remover chave salva", role: .destructive) {
                        Task { await deleteSavedKey() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(removingKey)
                }
            }
        } else {
            Label(
                "Falta a chave \(envVar). Cole abaixo e salve no aplicativo ou defina no terminal.",
                systemImage: "key.fill"
            )
            .font(.callout)
            .foregroundStyle(Color.studioWarn)
        }

        if llmHealth?.configured != true || showKeyInput {
            VStack(alignment: .leading, spacing: 8) {
                LabeledContent("Chave \(envVar)") {
                    HStack(spacing: 8) {
                        SecureField("Chave \(envVar)", text: $apiKey, prompt: Text("AIza…"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            .studioNumericFont(.callout)

                        Button("Salvar chave") {
                            Task { await saveGeminiKey() }
                        }
                        .buttonStyle(.bordered)
                        .disabled(apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || savingKey)
                    }
                }

                Toggle("Salvar chave no aplicativo para próximas sessões", isOn: $saveKey)
                    .toggleStyle(.checkbox)

                if let keyError {
                    Text(keyError)
                        .font(.caption)
                        .foregroundStyle(Color.studioBad)
                }
            }
        }

        Picker("Modelo", selection: $modelId) {
            ForEach(llmHealth?.suggestedModels ?? []) { m in
                Text(m.label).tag(m.id)
            }
            Text("Outro (Google Gemini)…").tag("__custom__")
        }

        if modelId != "__custom__",
           let note = llmHealth?.suggestedModels.first(where: { $0.id == modelId })?.note {
            Text(note)
                .font(.caption)
                .foregroundStyle(Color.studioMuted)
        }

        if modelId == "__custom__" {
            VStack(alignment: .leading, spacing: 4) {
                TextField(
                    "Modelo personalizado",
                    text: $customModel,
                    prompt: Text("ex.: gemini-4-neon ou gemini-3.8-flash")
                )
                .textFieldStyle(.roundedBorder)
                .studioNumericFont(.callout)

                if customModelInvalid {
                    Text("Apenas modelos Google Gemini (gemini-…) são permitidos.")
                        .font(.caption)
                        .foregroundStyle(Color.studioWarn)
                }
            }
        }

        LabeledContent("Pedido (opcional)") {
            TextField(
                "Pedido",
                text: $instructions,
                prompt: Text("Ex.: transições mais longas e suaves, sem freio de vinil"),
                axis: .vertical
            )
            .labelsHidden()
            .textFieldStyle(.roundedBorder)
            .lineLimit(2...4)
        }

        Toggle(isOn: $includeTransitionAudio) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Escuta real das transições")
                Text("Envia o áudio renderizado das viradas para o Gemini ouvir diretamente (batida, graves, vozes e FX).")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            }
        }
        .toggleStyle(.switch)

        DisclosureGroup("Opções avançadas", isExpanded: $showAdvanced) {
            Toggle(isOn: $allowAudioAudit) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Conferir o áudio real")
                    Text("Renderiza e mede volume, bumbo e graves de cada transição.")
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
            }
            .toggleStyle(.switch)

            Toggle("Pode mudar a ordem das músicas", isOn: $allowReorder)
                .toggleStyle(.switch)

            Toggle(isOn: $includeDiagImg) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Enviar imagem do espectro")
                    Text("A IA também analisa o relatório visual.")
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
            }
            .toggleStyle(.switch)

            Stepper(value: $maxTurns, in: 3...16, step: 1) {
                HStack {
                    Text("Máximo de rodadas")
                    Spacer()
                    Text("\(maxTurns)")
                        .studioNumericFont(.callout, weight: .medium)
                        .foregroundStyle(Color.studioMuted)
                }
            }

            Stepper(value: $ddspSteps, in: 40...240, step: 20) {
                HStack {
                    Text("Passos DDSP nas otimizações")
                    Spacer()
                    Text("\(ddspSteps) passos")
                        .studioNumericFont(.callout, weight: .medium)
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    @ViewBuilder
    private func lastReviewSection(_ report: ReviewReportData) -> some View {
        let vInfo = Self.verdictStyle(report.verdict)

        HStack {
            Text(vInfo.label)
                .font(.headline)
                .foregroundStyle(vInfo.color)

            Spacer()

            HStack(spacing: 6) {
                Text("nota \(Int(report.scoreBefore.rounded()))")
                    .studioNumericFont(.callout)
                    .foregroundStyle(Color.studioMuted)
                Image(systemName: "arrow.right")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
                Text("\(Int(report.scoreAfter.rounded()))")
                    .studioNumericFont(.callout, weight: .bold)
                    .foregroundStyle(Color.studioFG)
            }
        }

        if !report.summary.isEmpty {
            Text(report.summary)
                .font(.callout)
                .foregroundStyle(Color.studioMuted)
        }

        if !report.changes.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text("\(report.changes.count) \(report.changes.count == 1 ? "correção feita" : "correções feitas")")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                ForEach(report.changes) { ch in
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(ch.step). \(ch.summary)")
                            .font(.callout.weight(.medium))
                            .foregroundStyle(Color.studioFG)
                        if !ch.reason.isEmpty {
                            Text(ch.reason)
                                .font(.caption)
                                .foregroundStyle(Color.studioSubtle)
                        }
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .studioCard(cornerRadius: 6)
                }
            }
        }

        if !report.remainingRecommendations.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                Text("Sugestões opcionais")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)
                ForEach(report.remainingRecommendations, id: \.self) { rec in
                    Text("• \(rec)")
                        .font(.callout)
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }

        if let savedCount = report.trainingExamplesSaved, savedCount > 0 {
            Text(
                (savedCount == 1
                    ? "1 transição aprovada foi guardada"
                    : "\(savedCount) transições aprovadas foram guardadas")
                    + " para treinar o modelo (aba Treinador IA)."
            )
            .font(.caption)
            .foregroundStyle(Color.studioMuted)
        }

        HStack {
            Text(
                "\(report.modelId) · \(report.turnsUsed) \(report.turnsUsed == 1 ? "rodada" : "rodadas")"
                    + (report.usage.totalTokens.map { " · \($0) tokens" } ?? "")
            )
            .studioNumericFont(.caption)
            .foregroundStyle(Color.studioSubtle)

            Spacer()

            if let reviewId = report.reviewId {
                Button {
                    openSavedOutput(reviewId)
                } label: {
                    Label("Ver output completo do LLM", systemImage: "doc.text")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
    }

    private var reviewFooter: some View {
        HStack {
            if store.plan == nil {
                Text("Crie um mix primeiro para revisar com IA.")
                    .font(.callout)
                    .foregroundStyle(Color.studioMuted)
            } else if !isConfigured {
                Text("Informe ou salve uma chave de API para continuar.")
                    .font(.callout)
                    .foregroundStyle(Color.studioWarn)
            }

            Spacer()

            Button("Fechar") {
                dismiss()
            }
            .buttonStyle(.bordered)
            .keyboardShortcut(.cancelAction)

            Button {
                runReview()
            } label: {
                Label("Revisar agora", systemImage: "checkmark.shield")
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
            .disabled(!isConfigured || customModelInvalid || store.isBusy || store.plan == nil)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Aba Outputs Salvos

    private var outputsTabContent: some View {
        HSplitView {
            // Lista lateral nativa
            VStack(spacing: 0) {
                HStack {
                    Text("Histórico (\(savedReviews.count))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.studioMuted)
                    Spacer()
                    Button {
                        Task { await refreshSavedReviews() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                    .disabled(loadingList)
                    .help("Atualizar outputs salvos")
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)

                Divider()

                if savedReviews.isEmpty {
                    if loadingList {
                        ProgressView("Carregando outputs…")
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        ContentUnavailableView(
                            "Nenhuma revisão salva",
                            systemImage: "doc.text.magnifyingglass",
                            description: Text("As revisões concluídas neste projeto aparecerão aqui.")
                        )
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                } else {
                    List(savedReviews, selection: reviewListSelection) { item in
                        savedReviewRow(item)
                            .tag(item.reviewId)
                    }
                    .listStyle(.inset)
                    .studioScrollEdgeEffect()
                }
            }
            .frame(minWidth: 225, idealWidth: 255, maxWidth: 320, maxHeight: .infinity)

            // Detalhe & Transcrição
            Group {
                if loadingDetail {
                    ProgressView("Carregando transcrição completa…")
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else if let detail = selectedDetail {
                    ScrollView {
                        savedDetailView(detail)
                            .padding(20)
                    }
                    .studioScrollEdgeEffect()
                } else if savedReviews.isEmpty && !loadingList {
                    ContentUnavailableView(
                        "Nenhum output disponível",
                        systemImage: "doc.plaintext",
                        description: Text("Execute uma revisão com IA para inspecionar o raciocínio e as chamadas de ferramenta.")
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ContentUnavailableView {
                        Label("Selecione uma revisão", systemImage: "doc.text")
                    } description: {
                        VStack(spacing: 6) {
                            Text("Escolha um item do histórico para inspecionar o output completo do LLM.")
                            if let reviewsDir {
                                Text("Pasta: \(reviewsDir)")
                                    .studioNumericFont(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                                    .textSelection(.enabled)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func savedReviewRow(_ item: SavedReviewSummary) -> some View {
        let vInfo = Self.verdictStyle(item.verdict)

        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(vInfo.label)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(vInfo.color)
                Spacer()
                Text("\(Int(item.scoreBefore.rounded()))→\(Int(item.scoreAfter.rounded()))")
                    .studioNumericFont(.caption, weight: .semibold)
            }

            Text(item.modelId)
                .studioNumericFont(.caption2)
                .foregroundStyle(Color.studioMuted)
                .lineLimit(1)

            HStack {
                Text(Self.formatDateTime(item.createdAt))
                Spacer()
                Text("\(item.changesCount) \(item.changesCount == 1 ? "ajuste" : "ajustes")")
            }
            .font(.caption2)
            .foregroundStyle(Color.studioSubtle)

            if item.conflict {
                BadgePill("Pendente (conflito)", color: .studioWarn)
            }
        }
        .padding(.vertical, 4)
    }

    private func savedDetailView(_ detail: SavedReviewDetail) -> some View {
        let vInfo = Self.verdictStyle(detail.report.verdict)
        let promptMsgs = detail.transcript.filter { $0.role == .system || $0.role == .user }
        let execMsgs = detail.transcript.filter { $0.role != .system && $0.role != .user }

        return VStack(alignment: .leading, spacing: 14) {
            // Metadados & Ações
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(vInfo.label)
                            .font(.headline)
                            .foregroundStyle(vInfo.color)

                        Text(String(format: "nota %.1f → %.1f", detail.report.scoreBefore, detail.report.scoreAfter))
                            .studioNumericFont(.callout, weight: .medium)
                            .foregroundStyle(Color.studioFG)

                        if detail.conflict == true {
                            BadgePill("Guardada por conflito", color: .studioWarn)
                        }
                    }

                    Text(
                        "\(detail.report.modelId) · \(Self.formatDateTime(detail.createdAt)) · \(detail.report.turnsUsed) \(detail.report.turnsUsed == 1 ? "turno" : "turnos") · \(String(format: "%.2fs", detail.durationSeconds))"
                    )
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)

                    if let total = detail.report.usage.totalTokens, total > 0 {
                        let rTok = detail.report.usage.reasoningTokens.map { ", \($0) reasoning" } ?? ""
                        let cTok = detail.report.usage.cacheReadTokens.map { ", \($0) cache" } ?? ""
                        Text(
                            "Tokens: \(detail.report.usage.inputTokens ?? 0) in / \(detail.report.usage.outputTokens ?? 0) out (\(total) total\(rTok)\(cTok))"
                        )
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                    }
                }

                Spacer()

                HStack(spacing: 6) {
                    Button {
                        copyText(Self.formatDetailAsText(detail), mode: "text")
                    } label: {
                        Label(
                            copiedMode == "text" ? "Copiado!" : "Copiar texto",
                            systemImage: copiedMode == "text" ? "checkmark" : "doc.on.doc"
                        )
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        copyJson(detail)
                    } label: {
                        Label(
                            copiedMode == "json" ? "Copiado!" : "Copiar JSON",
                            systemImage: copiedMode == "json" ? "checkmark" : "curlybraces"
                        )
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    if let logPath = detail.report.savedLogPath {
                        Button {
                            NativeDialogs.revealInFinder(logPath)
                        } label: {
                            Label("Finder", systemImage: "folder")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }

                    Button(role: .destructive) {
                        Task { await deleteSavedReview(detail.reviewId) }
                    } label: {
                        Label("Excluir", systemImage: "trash")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(deletingId == detail.reviewId)
                }
            }

            if let instr = detail.report.userInstructions, !instr.isEmpty {
                HStack(spacing: 4) {
                    Text("Pedido do usuário:")
                        .foregroundStyle(Color.studioMuted)
                    Text(instr)
                        .foregroundStyle(Color.studioFG)
                }
                .font(.callout)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Resumo")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)
                Text(detail.report.summary)
                    .font(.body)
                    .foregroundStyle(Color.studioFG)
                    .textSelection(.enabled)
            }

            if !detail.report.highlights.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Destaques")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(detail.report.highlights, id: \.self) { h in
                        Text("• \(h)")
                            .font(.callout)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
            }

            if !detail.report.changes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Correções aplicadas (\(detail.report.changes.count))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(detail.report.changes) { ch in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text(ch.summary)
                                    .font(.callout.weight(.medium))
                                    .foregroundStyle(Color.studioFG)
                                Spacer()
                                Text(String(format: "%.1f→%.1f", ch.scoreBefore, ch.scoreAfter))
                                    .studioNumericFont(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            if !ch.reason.isEmpty {
                                Text(ch.reason)
                                    .font(.caption)
                                    .foregroundStyle(Color.studioMuted)
                            }
                        }
                        .padding(10)
                        .studioCard(cornerRadius: 8)
                    }
                }
            }

            Divider()

            // Transcrição completa do LLM
            VStack(alignment: .leading, spacing: 10) {
                Text("Transcrição completa do LLM")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                if !promptMsgs.isEmpty {
                    DisclosureGroup("Prompt inicial enviado ao LLM (\(promptMsgs.count) msg)") {
                        VStack(spacing: 8) {
                            ForEach(promptMsgs) { msg in
                                transcriptMessageCard(msg)
                            }
                        }
                        .padding(.top, 6)
                    }
                    .padding(10)
                    .studioPanel(cornerRadius: 8)
                }

                if execMsgs.isEmpty {
                    Text("Nenhuma resposta registrada nesta execução.")
                        .font(.callout)
                        .foregroundStyle(Color.studioSubtle)
                } else {
                    ForEach(execMsgs) { msg in
                        transcriptMessageCard(msg)
                    }
                }

                if !detail.progressLogs.isEmpty {
                    DisclosureGroup("Logs de execução (\(detail.progressLogs.count))") {
                        Text(detail.progressLogs.joined(separator: "\n"))
                            .studioNumericFont(.caption2)
                            .foregroundStyle(Color.studioMuted)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                            .padding(8)
                            .background(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .fill(Color.studioEditorBackground)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(Color.studioLine, lineWidth: 1)
                            )
                            .padding(.top, 4)
                    }
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    private func transcriptMessageCard(_ msg: LlmTranscriptMessage) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("\(Self.roleLabel(msg.role)) · turno \(msg.turn) · fase \(msg.phase)")
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                if let total = msg.usage?.totalTokens, total > 0 {
                    Text("\(msg.usage?.inputTokens ?? 0) in / \(msg.usage?.outputTokens ?? 0) out")
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                }
            }

            ForEach(Array(msg.parts.enumerated()), id: \.offset) { _, part in
                transcriptPartView(part)
            }
        }
        .padding(10)
        .studioPanel(
            cornerRadius: 8,
            borderColor: msg.role == .assistant ? Color.studioLineStrong : Color.studioLine
        )
    }

    @ViewBuilder
    private func transcriptPartView(_ part: LlmTranscriptPart) -> some View {
        switch part {
        case .text(let kind, let text):
            if kind == "reasoning" {
                VStack(alignment: .leading, spacing: 4) {
                    Label("Raciocínio", systemImage: "brain")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(Color.studioFX)
                    Text(text)
                        .font(.callout)
                        .foregroundStyle(Color.studioMuted)
                        .textSelection(.enabled)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Color.studioFX.opacity(0.08)))
                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Color.studioFX.opacity(0.28), lineWidth: 1))
            } else {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Resposta")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(Color.studioSubtle)
                    Text(text)
                        .font(.callout)
                        .foregroundStyle(Color.studioFG)
                        .textSelection(.enabled)
                }
            }

        case .toolCall(_, _, let toolName, let toolArgs, let raw):
            VStack(alignment: .leading, spacing: 4) {
                Text("→ \(toolName)")
                    .studioNumericFont(.caption, weight: .semibold)
                    .foregroundStyle(Color.studioAccent)
                Text(raw ?? toolArgs.prettyJSONString())
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioMuted)
                    .textSelection(.enabled)
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color.studioEditorBackground)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )

        case .toolResult(_, _, let toolName, let isError, let result):
            DisclosureGroup("← Resultado de \(toolName)\(isError ? " (Erro)" : "")") {
                Text(result.prettyJSONString())
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioMuted)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(.top, 4)
            }
            .studioNumericFont(.caption, weight: .medium)
            .foregroundStyle(isError ? Color.studioBad : Color.studioMuted)
            .padding(8)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color.studioEditorBackground)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )

        case .file(let mediaType, let filename, let sizeBytes):
            Text("Anexo: \(filename ?? "arquivo") (\(mediaType), \(sizeBytes) bytes)")
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioAccent)
        }
    }

    private var outputsFooter: some View {
        HStack {
            if let reviewsDir {
                Text(reviewsDir)
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioSubtle)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
            }

            Spacer()

            Button("Fechar") {
                dismiss()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Actions & Helpers

    private func refreshAudit() async {
        loadingAudit = true
        defer { loadingAudit = false }
        await store.refreshAudit()
    }

    private func refreshSavedReviews(preferId: String? = nil) async {
        loadingList = true
        defer { loadingList = false }
        do {
            let res = try await store.listReviews()
            savedReviews = res.reviews
            reviewsDir = res.reviewsDir
            let target = (preferId.flatMap { id in res.reviews.contains(where: { $0.reviewId == id }) ? id : nil })
                ?? (selectedReviewId.flatMap { id in res.reviews.contains(where: { $0.reviewId == id }) ? id : nil })
                ?? res.reviews.first?.reviewId
            if let target {
                await loadReviewDetail(target)
            } else {
                selectedReviewId = nil
                selectedDetail = nil
            }
        } catch {
            savedReviews = []
        }
    }

    private func loadReviewDetail(_ reviewId: String) async {
        selectedReviewId = reviewId
        loadingDetail = true
        defer { loadingDetail = false }
        do {
            selectedDetail = try await store.getReview(reviewId)
        } catch {
            selectedDetail = nil
        }
    }

    private func deleteSavedReview(_ reviewId: String) async {
        deletingId = reviewId
        defer { deletingId = nil }
        let ok = await store.deleteReview(reviewId)
        if ok {
            savedReviews.removeAll { $0.reviewId == reviewId }
            if selectedReviewId == reviewId {
                if let nextId = savedReviews.first?.reviewId {
                    await loadReviewDetail(nextId)
                } else {
                    selectedReviewId = nil
                    selectedDetail = nil
                }
            }
        }
    }

    private func openSavedOutput(_ reviewId: String) {
        modalTab = .outputs
        Task { await loadReviewDetail(reviewId) }
    }

    private func saveGeminiKey() async {
        let trimmed = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        savingKey = true
        keyError = nil
        defer { savingKey = false }
        if await store.saveGeminiKey(trimmed) != nil {
            apiKey = ""
            showKeyInput = false
        } else {
            keyError = "Não foi possível salvar a chave."
        }
    }

    private func deleteSavedKey() async {
        removingKey = true
        keyError = nil
        defer { removingKey = false }
        _ = await store.deleteGeminiKey()
        showKeyInput = false
    }

    private func runReview() {
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedInstr = instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        let payload = ReviewPlanRequestPayload(
            modelId: activeModel,
            apiKey: trimmedKey.isEmpty ? nil : trimmedKey,
            saveApiKey: !trimmedKey.isEmpty && saveKey,
            maxTurns: maxTurns,
            ddspSteps: ddspSteps,
            allowReorder: allowReorder,
            allowAudioAudit: allowAudioAudit,
            includeDiagnosticImage: includeDiagImg,
            includeTransitionAudio: includeTransitionAudio,
            userInstructions: trimmedInstr.isEmpty ? nil : trimmedInstr
        )
        Task {
            await store.reviewPlan(payload)
            await refreshSavedReviews(preferId: store.lastReview?.reviewId)
        }
    }

    private func keySourceDescription(envVar: String) -> String {
        guard let llmHealth else { return "Google Gemini autenticado" }
        let hint = llmHealth.keyHint.map { " · \($0)" } ?? ""
        switch llmHealth.keySource {
        case .saved:
            return "Chave salva no aplicativo\(hint)"
        case .env:
            return "Variável \(envVar)\(hint)"
        case .vertex:
            return "Vertex AI autenticado (ADC)"
        default:
            return "Google Gemini autenticado (\(llmHealth.keySource?.rawValue ?? "ativo"))"
        }
    }

    private func copyText(_ text: String, mode: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        copiedMode = mode
        Task {
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            if copiedMode == mode {
                copiedMode = nil
            }
        }
    }

    private func copyJson(_ detail: SavedReviewDetail) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(detail),
           let str = String(data: data, encoding: .utf8) {
            copyText(str, mode: "json")
        }
    }

    static func isAllowedLlmModel(_ id: String) -> Bool {
        var clean = id.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawLower = clean.lowercased()
        for prefix in ["google/", "models/"] {
            if rawLower.hasPrefix(prefix), rawLower.dropFirst(prefix.count).hasPrefix("gemini-") {
                clean = String(clean.dropFirst(prefix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
                break
            }
        }
        let lower = clean.lowercased()
        if lower.contains("/") || lower.contains(":") {
            return false
        }
        return lower.hasPrefix("gemini-") && lower.count > "gemini-".count
    }

    static func formatDateTime(_ ts: Double?) -> String {
        guard let ts, ts > 0 else { return "—" }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "pt_BR")
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        return formatter.string(from: Date(timeIntervalSince1970: ts))
    }

    static func verdictStyle(_ verdict: ReviewVerdict) -> (label: String, color: Color) {
        switch verdict {
        case .impeccable: return ("Impecável", .studioOK)
        case .improved: return ("Melhorado", .studioAccent)
        case .approved: return ("Aprovado", .studioOK)
        case .needs_attention: return ("Precisa de atenção", .studioWarn)
        }
    }

    static func roleLabel(_ role: LlmTranscriptRole) -> String {
        switch role {
        case .system: return "Sistema"
        case .user: return "Prompt"
        case .assistant: return "LLM"
        case .tool: return "Ferramentas"
        case .internal: return "Interno"
        }
    }

    static func formatDetailAsText(_ detail: SavedReviewDetail) -> String {
        var lines: [String] = [
            "Revisão \(detail.reviewId) · \(formatDateTime(detail.createdAt))",
            String(
                format: "Modelo: %@ | Veredito: %@ | Nota: %.1f -> %.1f",
                detail.report.modelId,
                detail.report.verdict.rawValue,
                detail.report.scoreBefore,
                detail.report.scoreAfter
            ),
            String(format: "Turnos: %d | Duração: %.2fs", detail.report.turnsUsed, detail.durationSeconds),
        ]
        if let instr = detail.report.userInstructions, !instr.isEmpty {
            lines.append("Pedido: \(instr)")
        }
        lines.append("")
        lines.append("Resumo:")
        lines.append(detail.report.summary.isEmpty ? "(sem resumo)" : detail.report.summary)
        if !detail.report.changes.isEmpty {
            lines.append("")
            lines.append("Correções aplicadas:")
            for ch in detail.report.changes {
                lines.append("\(ch.step). [\(ch.target)] \(ch.summary) — \(ch.reason)")
            }
        }
        if !detail.transcript.isEmpty {
            lines.append("")
            lines.append("Transcrição completa do LLM:")
            for msg in detail.transcript {
                lines.append("\n[\(msg.index)] \(msg.role.rawValue) (fase=\(msg.phase), turno=\(msg.turn))")
                for part in msg.parts {
                    switch part {
                    case .text(let kind, let text):
                        lines.append(kind == "reasoning" ? "[Raciocínio]\n\(text)" : "[Texto]\n\(text)")
                    case .toolCall(_, _, let toolName, let toolArgs, let raw):
                        lines.append("[Tool Call: \(toolName)]\n\(raw ?? toolArgs.prettyJSONString())")
                    case .toolResult(_, _, let toolName, let isError, let result):
                        lines.append("[Tool Result: \(toolName)\(isError ? " ERRO" : "")]\n\(result.prettyJSONString())")
                    case .file(let mediaType, let filename, let sizeBytes):
                        lines.append("[Arquivo: \(filename ?? "anexo") (\(mediaType), \(sizeBytes) bytes)]")
                    }
                }
            }
        }
        return lines.joined(separator: "\n")
    }
}

private struct ReviewIssueRowView: View {
    let issue: PlainIssue
    @State private var showTech = false

    var body: some View {
        let color = issue.level.studioColor
        let levelText = AuditTranslator.levelLabel[issue.level] ?? issue.level.rawValue

        HStack(alignment: .top, spacing: 10) {
            Image(systemName: issue.level == .info ? "info.circle.fill" : "exclamationmark.triangle.fill")
                .foregroundStyle(color)
                .padding(.top, 2)

            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    BadgePill(levelText, color: color)
                    Text(issue.title)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(Color.studioFG)
                }

                if !issue.fix.isEmpty {
                    Text(issue.fix)
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }

                DisclosureGroup("Detalhe técnico", isExpanded: $showTech) {
                    Text(issue.technical)
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(color.opacity(0.07)))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(color.opacity(0.25), lineWidth: 1))
    }
}

import AppKit
import AutoMixCore
import SwiftUI

/// Folha de revisão do mix com IA (paridade completa com `ReviewModal.tsx`):
/// - Chave Vercel AI Gateway (`PUT`/`DELETE`), modelo sugerido/personalizado e opções avançadas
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
    @State private var modelId: String = "anthropic/claude-sonnet-5.5"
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
        llmHealth?.defaultModel ?? "anthropic/claude-sonnet-5.5"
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

    public var body: some View {
        VStack(spacing: 0) {
            headerView

            if modalTab == .review {
                reviewTabContent
                reviewFooter
            } else {
                outputsTabContent
                outputsFooter
            }
        }
        .frame(width: 820, height: 700)
        .preferredColorScheme(.dark)
        .task {
            modelId = defaultModel
            await refreshAudit()
            await refreshSavedReviews(preferId: store.lastReview?.reviewId)
        }
    }

    // MARK: - Cabeçalho

    private var headerView: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.shield.fill")
                            .foregroundStyle(Color.studioFX)
                        Text("Revisar mix com IA")
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(Color.studioFG)
                    }
                    Text("Um modelo de linguagem ouve, confere e corrige o mix: pontos de entrada e saída, graves, vozes e estilos.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Color.studioMuted)
                }

                Spacer()

                Button {
                    dismiss()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Color.studioMuted)
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
            }

            HStack(spacing: 8) {
                tabButton(title: "Revisar", tab: .review, badge: nil)
                tabButton(
                    title: "Outputs salvos",
                    tab: .outputs,
                    badge: savedReviews.isEmpty ? nil : "\(savedReviews.count)"
                )
                Spacer()
            }
        }
        .padding(18)
        .background(Color.studioPanel)
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color.studioLine).frame(height: 1)
        }
    }

    private func tabButton(title: String, tab: ModalTab, badge: String?) -> some View {
        let active = modalTab == tab
        return Button {
            modalTab = tab
            if tab == .outputs && savedReviews.isEmpty {
                Task { await refreshSavedReviews() }
            }
        } label: {
            HStack(spacing: 6) {
                if tab == .outputs {
                    Image(systemName: "doc.text")
                        .font(.system(size: 11))
                }
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                if let badge {
                    BadgePill(badge, color: .studioAccent)
                }
            }
            .foregroundStyle(active ? Color.studioFG : Color.studioMuted)
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(active ? Color.studioRaised : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(active ? Color.studioLineStrong : Color.clear, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Aba Revisar

    private var reviewTabContent: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if let job = store.activeJob, job.isActive, (job.kind == "review" || job.kind == "auto_plan") {
                    liveReviewProgressCard(job)
                }

                if let pending = store.pendingReview {
                    pendingReviewCard(pending)
                }

                currentAuditSection

                configurationSection

                if let lastReview = store.lastReview {
                    lastReviewSection(lastReview)
                }
            }
            .padding(20)
        }
        .background(Color.studioBase)
    }

    private func liveReviewProgressCard(_ job: JobStatus) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(job.message.isEmpty ? "Revisão com IA em andamento…" : job.message)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("\(Int((job.progress * 100).rounded()))%")
                    .studioMono(size: 12, weight: .bold)
                    .foregroundStyle(Color.studioAccent)
                Button("Cancelar") {
                    Task { await store.cancelActiveJob() }
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                .disabled(job.cancelRequested == true)
            }

            ProgressView(value: max(0.03, min(1.0, job.progress)))
                .tint(Color.studioFX)

            if !job.logs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(job.logs.suffix(20).enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .studioMono(size: 10.5)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
                .frame(maxHeight: 96)
                .padding(8)
                .studioWell()
            }
        }
        .padding(14)
        .studioCard(cornerRadius: 10, borderColor: Color.studioFX.opacity(0.45))
    }

    private func pendingReviewCard(_ pending: PendingReviewData) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(Color.studioWarn)
                Text("Revisão guardada sem aplicar")
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
            }

            Text(
                "A IA terminou depois que o mix mudou, então nada foi sobrescrito. A revisão levaria a nota de \(Int(pending.review.scoreBefore.rounded())) para \(Int(pending.review.scoreAfter.rounded()))."
            )
            .font(.system(size: 12.5))
            .foregroundStyle(Color.studioMuted)

            if !pending.userChanges.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("O que mudou no mix depois que a revisão começou:")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(pending.userChanges, id: \.self) { item in
                        Text("• \(item)")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Color.studioFG)
                    }
                }
            } else {
                Text("O mix voltou a ficar igual ao que a IA revisou: dá para usar a revisão sem perder nada.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioMuted)
            }

            if !pending.review.summary.isEmpty {
                Text(pending.review.summary)
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioMuted)
            }

            if !pending.review.changes.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text(
                        "O que a revisão da IA alteraria (\(pending.review.changes.count) \(pending.review.changes.count == 1 ? "mudança" : "mudanças")):"
                    )
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

                    ForEach(pending.review.changes) { ch in
                        VStack(alignment: .leading, spacing: 1) {
                            Text("\(ch.step). \(ch.summary)")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                            if !ch.reason.isEmpty {
                                Text(ch.reason)
                                    .font(.system(size: 11))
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
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
                .disabled(store.isBusy || pendingAction != nil)

                Button("Manter o mix como está") {
                    Task {
                        pendingAction = "discard"
                        defer { pendingAction = nil }
                        await store.discardPendingReview()
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                .disabled(pendingAction != nil)

                if let reviewId = pending.review.reviewId {
                    Button {
                        openSavedOutput(reviewId)
                    } label: {
                        Label("Ver output completo", systemImage: "doc.text")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                }
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.studioWarn.opacity(0.08)))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.studioWarn.opacity(0.40), lineWidth: 1))
    }

    private var currentAuditSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                HStack(spacing: 6) {
                    Text("Situação atual")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(Color.studioFG)
                    if let audit = store.audit {
                        Text("· nota \(Int(audit.overallScore.rounded()))")
                            .studioMono(size: 12.5)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                Spacer()
                Button {
                    Task { await refreshAudit() }
                } label: {
                    Label("Atualizar", systemImage: "arrow.clockwise")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                .disabled(loadingAudit)
            }

            if store.audit != nil {
                if openIssues.isEmpty {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(Color.studioOK)
                        Text("Nenhum problema encontrado. A IA ainda pode refinar detalhes.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Color.studioOK)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.studioOK.opacity(0.08)))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.studioOK.opacity(0.25), lineWidth: 1))
                } else {
                    VStack(spacing: 8) {
                        ForEach(openIssues) { issue in
                            ReviewIssueRowView(issue: issue)
                        }
                    }
                }
            } else {
                Text(loadingAudit ? "Conferindo o mix…" : "Conferência automática indisponível neste servidor.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(Color.studioSubtle)
            }
        }
    }

    private var configurationSection: some View {
        let envVar = llmHealth?.envVar ?? "AI_GATEWAY_API_KEY"

        return VStack(alignment: .leading, spacing: 14) {
            // Chave Vercel AI Gateway
            if llmHealth?.configured == true {
                HStack(spacing: 10) {
                    Image(systemName: "key.fill")
                        .foregroundStyle(Color.studioOK)

                    Text(keySourceDescription(envVar: envVar))
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(1)

                    Spacer()

                    Button(showKeyInput ? "Cancelar" : "Trocar chave") {
                        showKeyInput.toggle()
                        keyError = nil
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))

                    if llmHealth?.hasSavedKey == true {
                        Button("Remover chave salva") {
                            Task { await deleteSavedKey() }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .danger, size: .sm))
                        .disabled(removingKey)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .studioWell(cornerRadius: 8)
            } else {
                HStack(spacing: 8) {
                    Image(systemName: "key.fill")
                        .foregroundStyle(Color.studioWarn)
                    Text("Falta a chave \(envVar). Cole abaixo e salve no aplicativo ou defina no terminal.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Color.studioWarn)
                }
            }

            if llmHealth?.configured != true || showKeyInput {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Chave \(envVar)")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.studioMuted)

                    HStack(spacing: 8) {
                        SecureField("vck_…", text: $apiKey)
                            .textFieldStyle(.plain)
                            .studioMono(size: 12)
                            .studioFieldChrome()

                        Button("Salvar chave") {
                            Task { await saveGatewayKey() }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                        .disabled(apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || savingKey)
                    }

                    Toggle("Salvar chave no aplicativo para próximas sessões", isOn: $saveKey)
                        .toggleStyle(.checkbox)
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioMuted)

                    if let keyError {
                        Text(keyError)
                            .font(.system(size: 11.5))
                            .foregroundStyle(Color.studioBad)
                    }
                }
                .padding(12)
                .studioCard(cornerRadius: 8)
            }

            // Seletor de Modelo
            VStack(alignment: .leading, spacing: 6) {
                Text("Modelo")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

                Picker("Modelo", selection: $modelId) {
                    ForEach(llmHealth?.suggestedModels ?? []) { m in
                        Text(m.label).tag(m.id)
                    }
                    Text("Outro (Anthropic ou Google Gemini)…").tag("__custom__")
                }
                .labelsHidden()

                if modelId != "__custom__",
                   let note = llmHealth?.suggestedModels.first(where: { $0.id == modelId })?.note {
                    Text(note)
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color.studioSubtle)
                }

                if modelId == "__custom__" {
                    TextField("ex.: anthropic/claude-sonnet-5.5 ou google/gemini-4-neon", text: $customModel)
                        .textFieldStyle(.plain)
                        .studioMono(size: 12)
                        .studioFieldChrome()

                    if customModelInvalid {
                        Text("Apenas modelos Anthropic (anthropic/…) ou Google Gemini (google/gemini-…) são permitidos.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Color.studioWarn)
                    }
                }
            }

            // Pedido / Instruções
            VStack(alignment: .leading, spacing: 6) {
                Text("Pedido (opcional)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)

                TextEditor(text: $instructions)
                    .font(.system(size: 12.5))
                    .scrollContentBackground(.hidden)
                    .frame(height: 54)
                    .padding(6)
                    .studioWell(cornerRadius: 8)
                    .overlay(alignment: .topLeading) {
                        if instructions.isEmpty {
                            Text("Ex.: transições mais longas e suaves, sem freio de vinil")
                                .font(.system(size: 12.5))
                                .foregroundStyle(Color.studioSubtle)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 10)
                                .allowsHitTesting(false)
                        }
                    }
            }

            // Opções avançadas
            DisclosureGroup("Opções avançadas", isExpanded: $showAdvanced) {
                VStack(alignment: .leading, spacing: 12) {
                    Toggle(isOn: $allowAudioAudit) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Conferir o áudio real")
                                .font(.system(size: 12.5, weight: .medium))
                            Text("Renderiza e mede volume, bumbo e graves de cada transição.")
                                .font(.system(size: 11))
                                .foregroundStyle(Color.studioSubtle)
                        }
                    }
                    .toggleStyle(.switch)

                    Toggle("Pode mudar a ordem das músicas", isOn: $allowReorder)
                        .toggleStyle(.switch)
                        .font(.system(size: 12.5, weight: .medium))

                    Toggle(isOn: $includeDiagImg) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Enviar imagem do espectro")
                                .font(.system(size: 12.5, weight: .medium))
                            Text("A IA também analisa o relatório visual.")
                                .font(.system(size: 11))
                                .foregroundStyle(Color.studioSubtle)
                        }
                    }
                    .toggleStyle(.switch)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Máximo de rodadas")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Text("\(maxTurns)")
                                .studioMono(size: 12, weight: .semibold)
                        }
                        Slider(
                            value: Binding(
                                get: { Double(maxTurns) },
                                set: { maxTurns = Int($0.rounded()) }
                            ),
                            in: 3...16,
                            step: 1
                        )
                        .tint(Color.studioAccent)
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Passos DDSP nas otimizações")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Text("\(ddspSteps)")
                                .studioMono(size: 12, weight: .semibold)
                        }
                        Slider(
                            value: Binding(
                                get: { Double(ddspSteps) },
                                set: { ddspSteps = Int($0.rounded()) }
                            ),
                            in: 40...240,
                            step: 20
                        )
                        .tint(Color.studioFX)
                    }
                }
                .padding(.top, 8)
            }
            .padding(12)
            .studioCard(cornerRadius: 10)
        }
    }

    private func lastReviewSection(_ report: ReviewReportData) -> some View {
        let vInfo = Self.verdictStyle(report.verdict)

        return VStack(alignment: .leading, spacing: 10) {
            Divider().overlay(Color.studioLine)

            HStack {
                HStack(spacing: 6) {
                    Text("Última revisão:")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(Color.studioFG)
                    Text(vInfo.label)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(vInfo.color)
                }
                Spacer()
                HStack(spacing: 6) {
                    Text("nota \(Int(report.scoreBefore.rounded()))")
                        .studioMono(size: 12.5)
                        .foregroundStyle(Color.studioMuted)
                    Image(systemName: "arrow.right")
                        .font(.system(size: 10))
                        .foregroundStyle(Color.studioMuted)
                    Text("\(Int(report.scoreAfter.rounded()))")
                        .studioMono(size: 12.5, weight: .bold)
                        .foregroundStyle(Color.studioFG)
                }
            }

            if !report.summary.isEmpty {
                Text(report.summary)
                    .font(.system(size: 12.5))
                    .foregroundStyle(Color.studioMuted)
            }

            if !report.changes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("\(report.changes.count) \(report.changes.count == 1 ? "correção feita" : "correções feitas")")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(Color.studioMuted)

                    ForEach(report.changes) { ch in
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(ch.step). \(ch.summary)")
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                            if !ch.reason.isEmpty {
                                Text(ch.reason)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(Color.studioSubtle)
                            }
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .studioWell(cornerRadius: 6)
                    }
                }
            }

            if !report.remainingRecommendations.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Sugestões opcionais")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(report.remainingRecommendations, id: \.self) { rec in
                        Text("• \(rec)")
                            .font(.system(size: 12))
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
                .font(.system(size: 11.5))
                .foregroundStyle(Color.studioMuted)
            }

            HStack {
                Text(
                    "\(report.modelId) · \(report.turnsUsed) \(report.turnsUsed == 1 ? "rodada" : "rodadas")"
                        + (report.usage.totalTokens.map { " · \($0) tokens" } ?? "")
                )
                .studioMono(size: 11)
                .foregroundStyle(Color.studioSubtle)

                Spacer()

                if let reviewId = report.reviewId {
                    Button {
                        openSavedOutput(reviewId)
                    } label: {
                        Label("Ver output completo do LLM", systemImage: "doc.text")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                }
            }
        }
    }

    private var reviewFooter: some View {
        HStack {
            Spacer()
            Button("Fechar") {
                dismiss()
            }
            .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))

            Button {
                runReview()
            } label: {
                Label("Revisar agora", systemImage: "checkmark.shield")
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
            .disabled(!isConfigured || customModelInvalid || store.isBusy || store.plan == nil)
        }
        .padding(16)
        .background(Color.studioPanel)
        .overlay(alignment: .top) {
            Rectangle().fill(Color.studioLine).frame(height: 1)
        }
    }

    // MARK: - Aba Outputs Salvos

    private var outputsTabContent: some View {
        HStack(spacing: 0) {
            // Lista lateral
            VStack(spacing: 0) {
                HStack {
                    Text("HISTÓRICO (\(savedReviews.count))")
                        .studioMono(size: 10.5, weight: .semibold)
                        .foregroundStyle(Color.studioMuted)
                    Spacer()
                    Button {
                        Task { await refreshSavedReviews() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 11))
                            .foregroundStyle(Color.studioMuted)
                    }
                    .buttonStyle(.plain)
                    .help("Atualizar outputs salvos")
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .background(Color.studioWell.opacity(0.4))
                .overlay(alignment: .bottom) {
                    Rectangle().fill(Color.studioLine).frame(height: 1)
                }

                ScrollView {
                    if savedReviews.isEmpty {
                        Text(loadingList ? "Carregando outputs…" : "Nenhuma revisão salva neste projeto ainda.")
                            .font(.system(size: 12))
                            .foregroundStyle(Color.studioSubtle)
                            .multilineTextAlignment(.center)
                            .padding(20)
                            .frame(maxWidth: .infinity)
                    } else {
                        VStack(spacing: 6) {
                            ForEach(savedReviews) { item in
                                savedReviewRow(item)
                            }
                        }
                        .padding(8)
                    }
                }
            }
            .frame(width: 245)
            .background(Color.studioBase)
            .overlay(alignment: .trailing) {
                Rectangle().fill(Color.studioLine).frame(width: 1)
            }

            // Detalhe & Transcrição
            ScrollView {
                if loadingDetail {
                    ProgressView("Carregando transcrição completa…")
                        .padding(40)
                        .frame(maxWidth: .infinity)
                } else if let detail = selectedDetail {
                    savedDetailView(detail)
                        .padding(18)
                } else {
                    VStack(spacing: 8) {
                        Text("Selecione uma revisão para inspecionar o output completo do LLM.")
                            .font(.system(size: 13))
                            .foregroundStyle(Color.studioMuted)
                        if let reviewsDir {
                            Text("Pasta: \(reviewsDir)")
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioSubtle)
                                .textSelection(.enabled)
                        }
                    }
                    .padding(40)
                    .frame(maxWidth: .infinity)
                }
            }
            .background(Color.studioBase)
        }
    }

    private func savedReviewRow(_ item: SavedReviewSummary) -> some View {
        let active = item.reviewId == selectedReviewId
        let vInfo = Self.verdictStyle(item.verdict)

        return Button {
            Task { await loadReviewDetail(item.reviewId) }
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(vInfo.label)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(vInfo.color)
                    Spacer()
                    Text("\(Int(item.scoreBefore.rounded()))→\(Int(item.scoreAfter.rounded()))")
                        .studioMono(size: 11, weight: .medium)
                        .foregroundStyle(Color.studioFG)
                }

                Text(item.modelId)
                    .studioMono(size: 10.5)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(1)

                HStack {
                    Text(Self.formatDateTime(item.createdAt))
                    Spacer()
                    Text("\(item.changesCount) \(item.changesCount == 1 ? "ajuste" : "ajustes")")
                }
                .font(.system(size: 10))
                .foregroundStyle(Color.studioSubtle)

                if item.conflict {
                    BadgePill("Pendente (conflito)", color: .studioWarn)
                }
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(active ? Color.studioRaised : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(active ? Color.studioAccent.opacity(0.5) : Color.studioLine.opacity(0.6), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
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
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(vInfo.color)

                        Text(String(format: "nota %.1f → %.1f", detail.report.scoreBefore, detail.report.scoreAfter))
                            .studioMono(size: 12)
                            .foregroundStyle(Color.studioFG)

                        if detail.conflict == true {
                            BadgePill("Guardada por conflito", color: .studioWarn)
                        }
                    }

                    Text(
                        "\(detail.report.modelId) · \(Self.formatDateTime(detail.createdAt)) · \(detail.report.turnsUsed) \(detail.report.turnsUsed == 1 ? "turno" : "turnos") · \(String(format: "%.2fs", detail.durationSeconds))"
                    )
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioMuted)

                    if let total = detail.report.usage.totalTokens, total > 0 {
                        let rTok = detail.report.usage.reasoningTokens.map { ", \($0) reasoning" } ?? ""
                        let cTok = detail.report.usage.cacheReadTokens.map { ", \($0) cache" } ?? ""
                        Text(
                            "Tokens: \(detail.report.usage.inputTokens ?? 0) in / \(detail.report.usage.outputTokens ?? 0) out (\(total) total\(rTok)\(cTok))"
                        )
                        .studioMono(size: 10.5)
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
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

                    Button {
                        copyJson(detail)
                    } label: {
                        Label(
                            copiedMode == "json" ? "Copiado!" : "Copiar JSON",
                            systemImage: copiedMode == "json" ? "checkmark" : "curlybraces"
                        )
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

                    if let logPath = detail.report.savedLogPath {
                        Button {
                            NativeDialogs.revealInFinder(logPath)
                        } label: {
                            Label("Finder", systemImage: "folder")
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                    }

                    Button {
                        Task { await deleteSavedReview(detail.reviewId) }
                    } label: {
                        Label("Excluir", systemImage: "trash")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .danger, size: .sm))
                    .disabled(deletingId == detail.reviewId)
                }
            }

            if let instr = detail.report.userInstructions, !instr.isEmpty {
                HStack(spacing: 4) {
                    Text("Pedido do usuário:")
                        .foregroundStyle(Color.studioSubtle)
                    Text(instr)
                        .foregroundStyle(Color.studioFG)
                }
                .font(.system(size: 12))
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioWell(cornerRadius: 8)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Resumo")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Color.studioMuted)
                Text(detail.report.summary)
                    .font(.system(size: 13))
                    .foregroundStyle(Color.studioFG)
                    .textSelection(.enabled)
            }

            if !detail.report.highlights.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Destaques")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(detail.report.highlights, id: \.self) { h in
                        Text("• \(h)")
                            .font(.system(size: 12))
                            .foregroundStyle(Color.studioMuted)
                    }
                }
            }

            if !detail.report.changes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Correções aplicadas (\(detail.report.changes.count))")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Color.studioMuted)
                    ForEach(detail.report.changes) { ch in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text(ch.summary)
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundStyle(Color.studioFG)
                                Spacer()
                                Text(String(format: "%.1f→%.1f", ch.scoreBefore, ch.scoreAfter))
                                    .studioMono(size: 11)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            if !ch.reason.isEmpty {
                                Text(ch.reason)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(Color.studioSubtle)
                            }
                        }
                        .padding(10)
                        .studioWell(cornerRadius: 8)
                    }
                }
            }

            Divider().overlay(Color.studioLine)

            // Transcrição completa do LLM
            VStack(alignment: .leading, spacing: 10) {
                Text("Transcrição completa do LLM")
                    .font(.system(size: 12.5, weight: .semibold))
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
                    .studioCard(cornerRadius: 8)
                }

                if execMsgs.isEmpty {
                    Text("Nenhuma resposta registrada nesta execução.")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioSubtle)
                } else {
                    ForEach(execMsgs) { msg in
                        transcriptMessageCard(msg)
                    }
                }

                if !detail.progressLogs.isEmpty {
                    DisclosureGroup("Logs de execução (\(detail.progressLogs.count))") {
                        Text(detail.progressLogs.joined(separator: "\n"))
                            .studioMono(size: 10.5)
                            .foregroundStyle(Color.studioSubtle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                            .padding(8)
                            .studioWell()
                    }
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    private func transcriptMessageCard(_ msg: LlmTranscriptMessage) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("\(Self.roleLabel(msg.role)) · turno \(msg.turn) · fase \(msg.phase)")
                    .studioMono(size: 10)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                if let total = msg.usage?.totalTokens, total > 0 {
                    Text("\(msg.usage?.inputTokens ?? 0) in / \(msg.usage?.outputTokens ?? 0) out")
                        .studioMono(size: 10)
                        .foregroundStyle(Color.studioSubtle)
                }
            }

            ForEach(Array(msg.parts.enumerated()), id: \.offset) { _, part in
                transcriptPartView(part)
            }
        }
        .padding(10)
        .studioCard(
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
                    Text("RACIOCÍNIO (THINKING)")
                        .studioMono(size: 9.5, weight: .bold)
                        .foregroundStyle(Color.studioFX)
                    Text(text)
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioMuted)
                        .textSelection(.enabled)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.studioFX.opacity(0.08)))
                .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(Color.studioFX.opacity(0.28), lineWidth: 1))
            } else {
                VStack(alignment: .leading, spacing: 3) {
                    Text("TEXTO EMITIDO")
                        .studioMono(size: 9.5, weight: .semibold)
                        .foregroundStyle(Color.studioSubtle)
                    Text(text)
                        .font(.system(size: 12.5))
                        .foregroundStyle(Color.studioFG)
                        .textSelection(.enabled)
                }
            }

        case .toolCall(_, _, let toolName, let toolArgs, let raw):
            VStack(alignment: .leading, spacing: 4) {
                Text("→ \(toolName)")
                    .studioMono(size: 11, weight: .semibold)
                    .foregroundStyle(Color.studioAccent)
                Text(raw ?? toolArgs.prettyJSONString())
                    .studioMono(size: 10.5)
                    .foregroundStyle(Color.studioMuted)
                    .textSelection(.enabled)
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .studioWell(cornerRadius: 6)

        case .toolResult(_, _, let toolName, let isError, let result):
            DisclosureGroup("← Resultado de \(toolName)\(isError ? " (ERRO)" : "")") {
                Text(result.prettyJSONString())
                    .studioMono(size: 10.5)
                    .foregroundStyle(Color.studioSubtle)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(.top, 4)
            }
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(isError ? Color.studioBad : Color.studioMuted)
            .padding(8)
            .studioWell(cornerRadius: 6)

        case .file(let mediaType, let filename, let sizeBytes):
            Text("Anexo: \(filename ?? "arquivo") (\(mediaType), \(sizeBytes) bytes)")
                .studioMono(size: 11)
                .foregroundStyle(Color.studioAccent)
        }
    }

    private var outputsFooter: some View {
        HStack {
            Spacer()
            Button("Fechar") {
                dismiss()
            }
            .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))
        }
        .padding(16)
        .background(Color.studioPanel)
        .overlay(alignment: .top) {
            Rectangle().fill(Color.studioLine).frame(height: 1)
        }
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

    private func saveGatewayKey() async {
        let trimmed = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        savingKey = true
        keyError = nil
        defer { savingKey = false }
        if await store.saveAiGatewayKey(trimmed) != nil {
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
        _ = await store.deleteAiGatewayKey()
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
            userInstructions: trimmedInstr.isEmpty ? nil : trimmedInstr
        )
        Task {
            await store.reviewPlan(payload)
            await refreshSavedReviews(preferId: store.lastReview?.reviewId)
        }
    }

    private func keySourceDescription(envVar: String) -> String {
        guard let llmHealth else { return "AI Gateway autenticado" }
        let hint = llmHealth.keyHint.map { " · \($0)" } ?? ""
        switch llmHealth.keySource {
        case .saved:
            return "Chave salva no aplicativo\(hint)"
        case .env:
            return "Variável \(envVar)\(hint)"
        default:
            return "AI Gateway autenticado (\(llmHealth.keySource?.rawValue ?? "ativo"))"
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
        if clean.lowercased().hasPrefix("gateway:") {
            clean = String(clean.dropFirst("gateway:".count)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let lower = clean.lowercased()
        return (lower.hasPrefix("anthropic/") && lower.count > "anthropic/".count)
            || (lower.hasPrefix("google/gemini-") && lower.count > "google/gemini-".count)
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
                Text("\(levelText): ")
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(color)
                    + Text(issue.title)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(Color.studioFG)

                if !issue.fix.isEmpty {
                    Text(issue.fix)
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioMuted)
                }

                DisclosureGroup("Detalhe técnico", isExpanded: $showTech) {
                    Text(issue.technical)
                        .studioMono(size: 11)
                        .foregroundStyle(Color.studioSubtle)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.system(size: 11))
                .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(color.opacity(0.07)))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(color.opacity(0.25), lineWidth: 1))
    }
}

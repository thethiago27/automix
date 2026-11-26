import AutoMixCore
import SwiftUI

/// Folha de criação / reconstrução do mix automático (paridade completa com `CreateMixPanel.tsx`).
public struct CreateMixSheetView: View {
    @Bindable private var store: StudioStore
    @Environment(\.dismiss) private var dismiss

    @State private var arc: EnergyArc = .warmup_peak_cooldown
    @State private var mixMode: MixMode = .club
    @State private var creativity: CreativityLevel = .club
    @State private var transitionBeats: Int? = nil
    @State private var targetLufs: Double = -14.0
    @State private var truePeakDb: Double = -1.0
    @State private var ddspSteps: Int = 110
    @State private var allowPitchShift: Bool = true
    @State private var useStems: Bool = false
    @State private var addTrackFx: Bool = true
    @State private var allowLoops: Bool = true
    @State private var allowCuts: Bool = true
    @State private var allowMashups: Bool = true

    @State private var autoReview: Bool = false
    @State private var reviewModel: String = "gemini-4-hydrogen"
    @State private var reviewApiKey: String = ""
    @State private var saveReviewApiKey: Bool = true
    @State private var savingKey: Bool = false
    @State private var keyError: String?
    @State private var reviewInstructions: String = ""
    @State private var reviewAudioListen: Bool = false

    @State private var excludedTrackIds: Set<String> = []
    @State private var showAdvanced: Bool = false
    @State private var showTrackSelection: Bool = false

    /// Quem monta o mix. Lembrado entre aberturas da folha (conveniência local, não vai para o projeto).
    @AppStorage("studio.createMix.planner") private var planner: MixPlannerKind = .engine

    public init(store: StudioStore) {
        self.store = store
    }

    private var llmHealth: LlmReviewHealth? {
        store.health?.llmReview
    }

    private var selectedTrackIds: [String] {
        store.tracks.filter { !excludedTrackIds.contains($0.trackId) }.map(\.trackId)
    }

    /// A IA entra no trabalho: montando o mix (modo IA) ou revisando o mix do motor.
    private var needsAI: Bool {
        planner == .llm || autoReview
    }

    private var reviewReady: Bool {
        !needsAI || (llmHealth?.configured == true) || !reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var canSubmit: Bool {
        selectedTrackIds.count >= 2 && !store.isBusy && reviewReady
    }

    public var body: some View {
        VStack(spacing: 0) {
            // Cabeçalho nativo
            VStack(alignment: .leading, spacing: 4) {
                Text(store.plan == nil ? "Criar Mix" : "Refazer Mix")
                    .font(.title2.weight(.semibold))
                    .foregroundStyle(Color.studioFG)

                Text(
                    planner == .llm
                        ? "A IA monta o set: a ordem, onde cada música entra e sai e o estilo de cada transição. O motor executa e ajusta o áudio."
                        : "Escolhe a sequência harmônica, pontos de entrada/saída e otimiza cada transição via DDSP."
                )
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 20)
            .padding(.top, 20)
            .padding(.bottom, 14)

            Divider()

            // Formulário agrupado nativo
            Form {
                plannerSection
                energyArcSection
                mixModeSection
                creativitySection
                transitionBeatsSection
                trackSubsetSection
                reviewAndAdvancedSection
            }
            .formStyle(.grouped)
            .studioScrollEdgeEffect()

            Divider()

            // Rodapé padrão macOS
            HStack(spacing: 12) {
                if selectedTrackIds.count < 2 {
                    Label("Selecione pelo menos 2 músicas.", systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(Color.studioWarn)
                } else if !reviewReady {
                    Label(
                        planner == .llm
                            ? "Informe a chave da IA para criar o mix com IA."
                            : "Informe a chave da IA para revisar automaticamente.",
                        systemImage: "key.fill"
                    )
                        .font(.callout)
                        .foregroundStyle(Color.studioWarn)
                } else if store.plan != nil {
                    Text("O mix atual será substituído.")
                        .font(.callout)
                        .foregroundStyle(Color.studioMuted)
                }

                Spacer()

                Button("Cancelar") {
                    dismiss()
                }
                .buttonStyle(.bordered)
                .keyboardShortcut(.cancelAction)

                Button {
                    submit()
                } label: {
                    let isSubset = selectedTrackIds.count < store.tracks.count
                    let noun = selectedTrackIds.count == 1 ? "música" : "músicas"
                    let countText = isSubset ? "\(selectedTrackIds.count) de \(store.tracks.count) músicas" : "\(selectedTrackIds.count) \(noun)"
                    let action = store.plan == nil ? "Criar Mix" : "Refazer Mix"
                    Label(
                        planner == .llm ? "\(action) com IA (\(countText))" : "\(action) (\(countText))",
                        systemImage: "sparkles"
                    )
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(!canSubmit)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
        .frame(width: 620, height: 720)
        .onAppear {
            if store.learning?.fitted != true {
                Task { await store.refreshLearning() }
            }
            if let defModel = store.health?.llmReview?.defaultModel, !defModel.isEmpty {
                reviewModel = defModel
            }
        }
    }

    // MARK: - Seções

    private var plannerSection: some View {
        Section("Quem monta o mix") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("Quem monta o mix", selection: $planner) {
                    Text("Motor AutoMix").tag(MixPlannerKind.engine)
                    Text("IA").tag(MixPlannerKind.llm)
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Text(
                    planner == .llm
                        ? "A IA escolhe a ordem, onde cada música entra e sai e o estilo de cada transição; o motor cuida do áudio. Precisa da chave da IA e leva alguns minutos."
                        : "O motor escolhe a ordem, os pontos e os estilos. Rápido e sem internet."
                )
                .font(.caption)
                .foregroundStyle(Color.studioMuted)
            }

            if planner == .llm {
                aiSettings
            }
        }
    }

    private var energyArcSection: some View {
        Section("Arco de Energia") {
            ForEach(MusicMetadata.energyArcs) { item in
                let active = arc == item.value
                Button {
                    arc = item.value
                } label: {
                    HStack(spacing: 12) {
                        EnergyCurveMiniView(curve: item.curve, active: active)
                            .frame(width: 50, height: 26)

                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.title)
                                .font(.body.weight(active ? .semibold : .medium))
                                .foregroundStyle(Color.studioFG)
                            Text(item.desc)
                                .font(.caption)
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(2)
                        }

                        Spacer()

                        Image(systemName: active ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(active ? Color.studioAccent : Color.studioSubtle)
                    }
                    .padding(.vertical, 2)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }

    private var mixModeSection: some View {
        Section("Estilo do Mix") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("Seleção de trechos", selection: $mixMode) {
                    ForEach(MusicMetadata.mixModes) { mode in
                        Text(mode.short).tag(mode.value)
                    }
                }
                .pickerStyle(.segmented)

                if let desc = MusicMetadata.mixModes.first(where: { $0.value == mixMode })?.desc {
                    Text(desc)
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    private var creativitySection: some View {
        Section("Criatividade") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("Criatividade DJ (FX & Loops)", selection: $creativity) {
                    ForEach(MusicMetadata.creativityLevels) { level in
                        Text(level.title).tag(level.value)
                    }
                }
                .pickerStyle(.segmented)

                if let desc = MusicMetadata.creativityLevels.first(where: { $0.value == creativity })?.desc {
                    Text(desc)
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    private var transitionBeatsSection: some View {
        Section("Duração das Transições") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("Batidas por transição", selection: $transitionBeats) {
                    Text("Auto").tag(Optional<Int>.none)
                    Text("8").tag(Optional<Int>.some(8))
                    Text("16").tag(Optional<Int>.some(16))
                    Text("24").tag(Optional<Int>.some(24))
                    Text("32").tag(Optional<Int>.some(32))
                }
                .pickerStyle(.segmented)

                Text("Em batidas. Auto escolhe o ideal para cada par.")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            }
        }
    }

    private var trackSubsetSection: some View {
        Section("Faixas Incluídas") {
            DisclosureGroup(isExpanded: $showTrackSelection) {
                HStack(spacing: 12) {
                    Button("Selecionar todas") {
                        excludedTrackIds.removeAll()
                    }
                    .buttonStyle(.borderless)

                    if let plan = store.plan {
                        let inPlan = Set(plan.tracks.compactMap(\.trackId))
                        if inPlan.count >= 2 {
                            Button("Apenas do mix atual") {
                                excludedTrackIds = Set(store.tracks.filter { !inPlan.contains($0.trackId) }.map(\.trackId))
                            }
                            .buttonStyle(.borderless)
                        }
                    }

                    Spacer()

                    Text("\(selectedTrackIds.count) de \(store.tracks.count) selecionadas")
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
                .padding(.vertical, 4)

                ForEach(store.tracks) { track in
                    let included = !excludedTrackIds.contains(track.trackId)
                    Toggle(isOn: Binding(
                        get: { included },
                        set: { checked in
                            if checked {
                                excludedTrackIds.remove(track.trackId)
                            } else {
                                excludedTrackIds.insert(track.trackId)
                            }
                        }
                    )) {
                        HStack(spacing: 8) {
                            Text(track.name)
                                .font(.callout)
                                .lineLimit(1)
                            Spacer()
                            Text(String(format: "%.1f BPM", track.bpm))
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioMuted)
                            CamelotBadgeView(musicalKey: track.key, compact: true)
                        }
                    }
                    .toggleStyle(.checkbox)
                }
            } label: {
                HStack {
                    Text("Faixas incluídas no set")
                    Spacer()
                    BadgePill("\(selectedTrackIds.count)/\(store.tracks.count)", color: .studioAccent)
                }
            }
        }
    }

    private var reviewAndAdvancedSection: some View {
        Section(planner == .llm ? "Opções Avançadas" : "Revisão com IA & Opções Avançadas") {
            if planner == .engine, llmHealth?.available == true {
                Toggle(isOn: $autoReview) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Revisar com IA ao terminar")
                        Text(
                            llmHealth?.configured == true
                                ? (llmHealth?.keySource == .saved
                                    ? "Chave salva no aplicativo (\(llmHealth?.keyHint ?? "configurada"))."
                                    : "Um modelo de linguagem confere e corrige o mix logo depois de criado.")
                                : "Cole a chave \(llmHealth?.envVar ?? "GEMINI_API_KEY") abaixo ou defina no terminal."
                        )
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                if autoReview {
                    aiSettings
                }
            }

            DisclosureGroup("Opções avançadas", isExpanded: $showAdvanced) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Volume final (Target LUFS)")
                        Spacer()
                        Text(String(format: "%.1f LUFS", targetLufs))
                            .studioNumericFont(.callout, weight: .medium)
                            .foregroundStyle(Color.studioMuted)
                    }
                    Slider(value: $targetLufs, in: -18.0 ... -8.0, step: 0.5)
                    Text("−14 é o padrão de streaming. Mais perto de 0 = mais alto.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Pico máximo (True Peak)")
                        Spacer()
                        Text(String(format: "%.1f dBTP", truePeakDb))
                            .studioNumericFont(.callout, weight: .medium)
                            .foregroundStyle(Color.studioMuted)
                    }
                    Slider(value: $truePeakDb, in: -3.0 ... -0.1, step: 0.1)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Stepper(value: $ddspSteps, in: 40...240, step: 20) {
                        HStack {
                            Text("Refinamento das transições (DDSP)")
                            Spacer()
                            Text("\(ddspSteps) passos")
                                .studioNumericFont(.callout, weight: .medium)
                                .foregroundStyle(Color.studioMuted)
                        }
                    }
                    Text("Mais passos deixam as transições mais limpas, mas demoram mais.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }

                Toggle(isOn: $allowPitchShift) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Ajustar o tom para combinar")
                        Text("Sobe ou desce até 1 semitom quando as tonalidades não combinam.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $addTrackFx) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Efeitos criativos nas faixas")
                        Text("Risers, rolls, sub drops, phaser e gates nos momentos ideais.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $allowLoops) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Loops e repetições automáticas")
                        Text("Usa Loop-Out em grooves instrumentais e repetições antes de drops.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $allowCuts) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Cortar trechos parados longos")
                        Text("Pula breakdowns mortos no meio da faixa alinhado ao compasso.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $useStems) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Separar voz e bateria (Stems)")
                        Text("Evita vozes atropeladas. Bem mais lento.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $allowMashups) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Mashups automáticos nas transições")
                        Text("Mantém a voz da música que sai sobre o instrumental da próxima (requer Demucs).")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
                .toggleStyle(.switch)

                if let learning = store.learning, !learning.isEmpty {
                    Text(
                        planner == .llm
                            ? "A IA vê o estilo que o AutoMix escolheria em cada transição, com o que ele aprendeu com você."
                            : "Os estilos seguem a regra fixa e o que o AutoMix já aprendeu com você."
                    )
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }
    }

    /// Modelo, chave e pedido da IA: usados ao montar o mix com IA ou ao revisar o mix do motor.
    @ViewBuilder
    private var aiSettings: some View {
        if planner == .llm, llmHealth?.configured == true {
            Text(
                llmHealth?.keySource == .saved
                    ? "Chave da IA salva no aplicativo (\(llmHealth?.keyHint ?? "configurada"))."
                    : "Chave da IA configurada."
            )
            .font(.caption)
            .foregroundStyle(Color.studioMuted)
        }

        Picker(planner == .llm ? "Modelo da IA" : "Modelo da revisão", selection: $reviewModel) {
            ForEach(llmHealth?.suggestedModels ?? []) { m in
                Text(m.label).tag(m.id)
            }
        }

        if let note = llmHealth?.suggestedModels.first(where: { $0.id == reviewModel })?.note {
            Text(note)
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)
        }

        if llmHealth?.configured != true {
            let envVar = llmHealth?.envVar ?? "GEMINI_API_KEY"
            LabeledContent("Chave \(envVar)") {
                HStack(spacing: 8) {
                    SecureField(
                        "Chave \(envVar)",
                        text: $reviewApiKey,
                        prompt: Text("AIza…")
                    )
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                    .studioNumericFont(.callout)

                    Button("Salvar") {
                        Task { await saveGeminiKey() }
                    }
                    .buttonStyle(.bordered)
                    .disabled(reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || savingKey)
                }
            }

            Toggle("Salvar chave no aplicativo", isOn: $saveReviewApiKey)
                .toggleStyle(.checkbox)

            if let keyError {
                Text(keyError)
                    .font(.caption)
                    .foregroundStyle(Color.studioBad)
            }
        }

        TextField(
            planner == .llm ? "Pedido para a IA" : "Pedido opcional",
            text: $reviewInstructions,
            prompt: Text(
                planner == .llm
                    ? "Ex.: começar calmo, terminar no pico, sem freio de vinil"
                    : "Ex.: transições mais suaves, sem freio de vinil"
            )
        )
        .textFieldStyle(.roundedBorder)

        Toggle(isOn: $reviewAudioListen) {
            VStack(alignment: .leading, spacing: 2) {
                Text(planner == .llm ? "Escuta real das músicas e transições" : "Escuta real das transições na revisão")
                Text(
                    planner == .llm
                        ? "O Gemini ouve trechos das músicas ao montar o set, pré-ouve viradas candidatas e confere o áudio final."
                        : "Envia o áudio das viradas para o Gemini ouvir e validar de ouvido."
                )
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            }
        }
        .toggleStyle(.switch)
    }

    // MARK: - Actions

    private func saveGeminiKey() async {
        let trimmed = reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        savingKey = true
        keyError = nil
        defer { savingKey = false }
        if await store.saveGeminiKey(trimmed) != nil {
            reviewApiKey = ""
        } else {
            keyError = "Não foi possível salvar a chave."
        }
    }

    private func submit() {
        let trimmedKey = reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedInstr = reviewInstructions.trimmingCharacters(in: .whitespacesAndNewlines)
        let subsetIds = selectedTrackIds.count < store.tracks.count ? selectedTrackIds : nil

        let payload = AutoPlanRequestPayload(
            trackIds: subsetIds,
            energyArc: arc,
            mixMode: mixMode,
            creativity: creativity,
            targetLufs: targetLufs,
            truePeakDb: truePeakDb,
            transitionBeats: transitionBeats,
            allowPitchShift: allowPitchShift,
            useStems: useStems,
            addTrackFx: addTrackFx,
            allowLoops: allowLoops,
            allowCuts: allowCuts,
            allowMashups: allowMashups,
            ddspSteps: ddspSteps,
            // No modo IA a revisão final é sempre feita pelo servidor; o toggle vale só para o motor
            autoReview: planner == .engine && autoReview,
            reviewModel: needsAI ? reviewModel : nil,
            reviewApiKey: (needsAI && !trimmedKey.isEmpty) ? trimmedKey : nil,
            saveReviewApiKey: needsAI && !trimmedKey.isEmpty && saveReviewApiKey,
            reviewInstructions: (needsAI && !trimmedInstr.isEmpty) ? trimmedInstr : nil,
            reviewAudioListen: needsAI && reviewAudioListen,
            planner: planner
        )
        dismiss()
        Task {
            await store.createAutoPlan(payload)
        }
    }
}

/// Mini prévia da curva de energia desenhada via `Canvas`.
private struct EnergyCurveMiniView: View {
    let curve: [Double]
    let active: Bool

    var body: some View {
        Canvas { context, size in
            guard curve.count >= 2 else { return }
            let w = size.width
            let h = size.height
            let pts: [CGPoint] = curve.enumerated().map { idx, val in
                let x = CGFloat(idx) / CGFloat(curve.count - 1) * (w - 4) + 2
                let y = h - 4 - CGFloat(val) * (h - 9)
                return CGPoint(x: x, y: y)
            }

            var area = Path()
            area.move(to: CGPoint(x: 2, y: h - 2))
            for pt in pts {
                area.addLine(to: pt)
            }
            area.addLine(to: CGPoint(x: w - 2, y: h - 2))
            area.closeSubpath()

            context.fill(
                area,
                with: .color(active ? Color.studioAccent.opacity(0.22) : Color.studioSubtle.opacity(0.10))
            )

            var line = Path()
            line.move(to: pts[0])
            for pt in pts.dropFirst() {
                line.addLine(to: pt)
            }
            context.stroke(
                line,
                with: .color(active ? Color.studioAccent : Color.studioSubtle),
                style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round)
            )
        }
    }
}

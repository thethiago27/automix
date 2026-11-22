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
    @State private var selectedModelPath: String? = nil

    @State private var autoReview: Bool = false
    @State private var reviewModel: String = "anthropic/claude-sonnet-5.5"
    @State private var reviewApiKey: String = ""
    @State private var saveReviewApiKey: Bool = true
    @State private var savingKey: Bool = false
    @State private var keyError: String?
    @State private var reviewInstructions: String = ""

    @State private var excludedTrackIds: Set<String> = []
    @State private var showAdvanced: Bool = false
    @State private var showTrackSelection: Bool = false

    public init(store: StudioStore) {
        self.store = store
    }

    private var llmHealth: LlmReviewHealth? {
        store.health?.llmReview
    }

    private var selectedTrackIds: [String] {
        store.tracks.filter { !excludedTrackIds.contains($0.trackId) }.map(\.trackId)
    }

    private var reviewReady: Bool {
        !autoReview || (llmHealth?.configured == true) || !reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var canSubmit: Bool {
        selectedTrackIds.count >= 2 && !store.isBusy && reviewReady
    }

    public var body: some View {
        VStack(spacing: 0) {
            // Cabeçalho
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("AUTO-PLANNER")
                        .studioMono(size: 10, weight: .bold)
                        .foregroundStyle(Color.studioAccent)
                    Text(store.plan == nil ? "Criar o mix" : "Refazer o mix")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(Color.studioFG)
                    Text("Escolhe a sequência harmônica, pontos de entrada/saída e otimiza cada transição via DDSP.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Color.studioMuted)
                }
                Spacer()
                Button {
                    dismiss()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(Color.studioMuted)
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
            }
            .padding(20)
            .background(Color.studioPanel)
            .overlay(alignment: .bottom) {
                Rectangle().fill(Color.studioLine).frame(height: 1)
            }

            // Corpo rolável
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    energyArcSection
                    mixModeSection
                    creativitySection
                    transitionBeatsSection
                    trackSubsetSection
                    advancedSection
                }
                .padding(20)
            }
            .background(Color.studioBase)

            // Rodapé com ação principal
            HStack(spacing: 10) {
                if selectedTrackIds.count < 2 {
                    Text("Selecione pelo menos 2 músicas.")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioWarn)
                } else if store.plan != nil {
                    Text("O mix atual será substituído.")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioSubtle)
                }

                Spacer()

                Button("Cancelar") {
                    dismiss()
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))

                Button {
                    submit()
                } label: {
                    let isSubset = selectedTrackIds.count < store.tracks.count
                    let noun = selectedTrackIds.count == 1 ? "música" : "músicas"
                    let countText = isSubset ? "\(selectedTrackIds.count) de \(store.tracks.count) músicas" : "\(selectedTrackIds.count) \(noun)"
                    Label(
                        store.plan == nil ? "Criar mix com \(countText)" : "Refazer com \(countText)",
                        systemImage: "sparkles"
                    )
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
                .disabled(!canSubmit)
            }
            .padding(16)
            .background(Color.studioPanel)
            .overlay(alignment: .top) {
                Rectangle().fill(Color.studioLine).frame(height: 1)
            }
        }
        .frame(width: 620, height: 740)
        .preferredColorScheme(.dark)
        .onAppear {
            selectedModelPath = store.activeModelPath
            if let defModel = store.health?.llmReview?.defaultModel, !defModel.isEmpty {
                reviewModel = defModel
            }
        }
    }

    // MARK: - Seções

    private var energyArcSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Curva de energia do set")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Color.studioMuted)

            VStack(spacing: 6) {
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
                                    .font(.system(size: 13, weight: .medium))
                                    .foregroundStyle(Color.studioFG)
                                Text(item.desc)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(Color.studioSubtle)
                                    .lineLimit(2)
                            }

                            Spacer()

                            if active {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(Color.studioAccent)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(active ? Color.studioAccentSoft : Color.studioWell.opacity(0.65))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(active ? Color.studioAccent.opacity(0.6) : Color.studioLine, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private var mixModeSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Seleção de trechos")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Color.studioMuted)

            Picker("Seleção de trechos", selection: $mixMode) {
                ForEach(MusicMetadata.mixModes) { mode in
                    Text(mode.short).tag(mode.value)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if let desc = MusicMetadata.mixModes.first(where: { $0.value == mixMode })?.desc {
                Text(desc)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioSubtle)
            }
        }
    }

    private var creativitySection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Criatividade DJ (FX & Loops)")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Color.studioMuted)

            Picker("Criatividade DJ", selection: $creativity) {
                ForEach(MusicMetadata.creativityLevels) { level in
                    Text(level.title).tag(level.value)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if let desc = MusicMetadata.creativityLevels.first(where: { $0.value == creativity })?.desc {
                Text(desc)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioSubtle)
            }
        }
    }

    private var transitionBeatsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Duração das transições")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Color.studioMuted)

            Picker("Duração das transições", selection: $transitionBeats) {
                Text("Auto").tag(Optional<Int>.none)
                Text("8").tag(Optional<Int>.some(8))
                Text("16").tag(Optional<Int>.some(16))
                Text("24").tag(Optional<Int>.some(24))
                Text("32").tag(Optional<Int>.some(32))
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Text("Em batidas. Auto escolhe o ideal para cada par.")
                .font(.system(size: 11.5))
                .foregroundStyle(Color.studioSubtle)
        }
    }

    private var trackSubsetSection: some View {
        DisclosureGroup(isExpanded: $showTrackSelection) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 12) {
                    Button("Selecionar todas") {
                        excludedTrackIds.removeAll()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.studioAccent)

                    if let plan = store.plan {
                        let inPlan = Set(plan.tracks.compactMap(\.trackId))
                        if inPlan.count >= 2 {
                            Button("Apenas do mix atual") {
                                excludedTrackIds = Set(store.tracks.filter { !inPlan.contains($0.trackId) }.map(\.trackId))
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        }
                    }

                    Spacer()

                    Text("\(selectedTrackIds.count) de \(store.tracks.count) selecionadas")
                        .studioMono(size: 11)
                        .foregroundStyle(Color.studioMuted)
                }

                VStack(spacing: 4) {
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
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(Color.studioFG)
                                    .lineLimit(1)
                                Spacer()
                                Text(String(format: "%.1f BPM", track.bpm))
                                    .studioMono(size: 11)
                                    .foregroundStyle(Color.studioMuted)
                                CamelotBadgeView(musicalKey: track.key, compact: true)
                            }
                        }
                        .toggleStyle(.checkbox)
                    }
                }
                .padding(10)
                .studioWell(cornerRadius: 8)
            }
            .padding(.top, 8)
        } label: {
            HStack {
                Text("Faixas incluídas no set")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                BadgePill("\(selectedTrackIds.count)/\(store.tracks.count)", color: .studioAccent)
            }
        }
        .padding(12)
        .studioCard(cornerRadius: 10)
    }

    private var advancedSection: some View {
        DisclosureGroup("Opções avançadas", isExpanded: $showAdvanced) {
            VStack(alignment: .leading, spacing: 16) {
                // Volume final (LUFS)
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Volume final (Target LUFS)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(String(format: "%.1f LUFS", targetLufs))
                            .studioMono(size: 12, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                    }
                    Slider(value: $targetLufs, in: -18.0 ... -8.0, step: 0.5)
                        .tint(Color.studioAccent)
                    Text("−14 é o padrão de streaming. Mais perto de 0 = mais alto.")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioSubtle)
                }

                // True Peak
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Pico máximo (True Peak)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(String(format: "%.1f dBTP", truePeakDb))
                            .studioMono(size: 12, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                    }
                    Slider(value: $truePeakDb, in: -3.0 ... -0.1, step: 0.1)
                        .tint(Color.studioAccent)
                }

                // Passos DDSP
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Refinamento das transições (DDSP)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text("\(ddspSteps) passos")
                            .studioMono(size: 12, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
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
                    Text("Mais passos deixam as transições mais limpas, mas demoram mais.")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioSubtle)
                }

                Divider().overlay(Color.studioLine)

                // Toggles booleanos
                VStack(alignment: .leading, spacing: 10) {
                    toggleRow(
                        isOn: $allowPitchShift,
                        title: "Ajustar o tom para combinar",
                        hint: "Sobe ou desce até 1 semitom quando as tonalidades não combinam."
                    )
                    toggleRow(
                        isOn: $addTrackFx,
                        title: "Efeitos criativos nas faixas",
                        hint: "Risers, rolls, sub drops, phaser e gates nos momentos ideais."
                    )
                    toggleRow(
                        isOn: $allowLoops,
                        title: "Loops e repetições automáticas",
                        hint: "Usa Loop-Out em grooves instrumentais e repetições antes de drops."
                    )
                    toggleRow(
                        isOn: $allowCuts,
                        title: "Cortar trechos parados longos",
                        hint: "Pula breakdowns mortos no meio da faixa alinhado ao compasso."
                    )
                    toggleRow(
                        isOn: $useStems,
                        title: "Separar voz e bateria (Stems)",
                        hint: "Evita vozes atropeladas. Bem mais lento."
                    )
                }

                Divider().overlay(Color.studioLine)

                // Modelo de Política
                VStack(alignment: .leading, spacing: 6) {
                    Text("Modelo de política DJ")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Color.studioMuted)

                    Picker("Modelo de política DJ", selection: $selectedModelPath) {
                        Text("Padrão (não precisa de treino)").tag(Optional<String>.none)
                        ForEach(store.models) { model in
                            Text(model.name).tag(Optional<String>.some(model.path))
                        }
                    }
                    .labelsHidden()
                }

                // Auto-revisão por IA opcional
                if llmHealth?.available == true {
                    Divider().overlay(Color.studioLine)

                    VStack(alignment: .leading, spacing: 10) {
                        toggleRow(
                            isOn: $autoReview,
                            title: "Revisar com IA ao terminar",
                            hint: llmHealth?.configured == true
                                ? (llmHealth?.keySource == .saved
                                    ? "Chave salva no aplicativo (\(llmHealth?.keyHint ?? "configurada"))."
                                    : "Um modelo de linguagem confere e corrige o mix logo depois de criado.")
                                : "Cole a chave \(llmHealth?.envVar ?? "AI_GATEWAY_API_KEY") abaixo ou defina no terminal."
                        )

                        if autoReview {
                            Picker("Modelo da revisão", selection: $reviewModel) {
                                ForEach(llmHealth?.suggestedModels ?? []) { m in
                                    Text(m.label).tag(m.id)
                                }
                            }
                            .labelsHidden()

                            if let note = llmHealth?.suggestedModels.first(where: { $0.id == reviewModel })?.note {
                                Text(note)
                                    .font(.system(size: 11))
                                    .foregroundStyle(Color.studioSubtle)
                            }

                            if llmHealth?.configured != true {
                                HStack(spacing: 8) {
                                    SecureField("Chave \(llmHealth?.envVar ?? "AI_GATEWAY_API_KEY") (vck_…)", text: $reviewApiKey)
                                        .textFieldStyle(.plain)
                                        .studioMono(size: 12)
                                        .studioFieldChrome()

                                    Button("Salvar") {
                                        Task { await saveGatewayKey() }
                                    }
                                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                                    .disabled(reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || savingKey)
                                }

                                Toggle("Salvar chave no aplicativo", isOn: $saveReviewApiKey)
                                    .toggleStyle(.checkbox)
                                    .font(.system(size: 12))
                                    .foregroundStyle(Color.studioMuted)

                                if let keyError {
                                    Text(keyError)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(Color.studioBad)
                                }
                            }

                            TextField("Pedido opcional (ex.: transições mais suaves)", text: $reviewInstructions)
                                .textFieldStyle(.plain)
                                .font(.system(size: 12.5))
                                .studioFieldChrome()
                        }
                    }
                }
            }
            .padding(.top, 10)
        }
        .padding(12)
        .studioCard(cornerRadius: 10)
    }

    private func toggleRow(isOn: Binding<Bool>, title: String, hint: String) -> some View {
        Toggle(isOn: isOn) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Color.studioFG)
                Text(hint)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .toggleStyle(.switch)
    }

    // MARK: - Actions

    private func saveGatewayKey() async {
        let trimmed = reviewApiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        savingKey = true
        keyError = nil
        defer { savingKey = false }
        if await store.saveAiGatewayKey(trimmed) != nil {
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
            ddspSteps: ddspSteps,
            modelPath: selectedModelPath,
            autoReview: autoReview,
            reviewModel: autoReview ? reviewModel : nil,
            reviewApiKey: (autoReview && !trimmedKey.isEmpty) ? trimmedKey : nil,
            saveReviewApiKey: autoReview && !trimmedKey.isEmpty && saveReviewApiKey,
            reviewInstructions: (autoReview && !trimmedInstr.isEmpty) ? trimmedInstr : nil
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

import AutoMixCore
import SwiftUI

public struct TransitionDetailView: View {
    public let store: StudioStore
    public let index: Int
    @Binding public var auditioningIndex: Int?

    @State private var ddspSteps: Double = 120
    @State private var optimizeStyle: TransitionStyle?
    @State private var isOptimizing = false
    @State private var pendingStyle: TransitionStyle?

    public init(
        store: StudioStore,
        index: Int,
        auditioningIndex: Binding<Int?>
    ) {
        self.store = store
        self.index = index
        self._auditioningIndex = auditioningIndex
    }

    private static let orderedStyles: [TransitionStyle] = [
        .bass_swap,
        .eq_blend,
        .filter_sweep,
        .echo_out,
        .stem_vocal_bridge,
        .drop_swap,
        .vinyl_brake_cut,
        .loop_out_blend,
        .backspin_cut,
        .riser_drop_swap,
    ]

    private var transition: PlanTransition? {
        guard let plan = store.plan, plan.transitions.indices.contains(index) else { return nil }
        return plan.transitions[index]
    }

    private var totalTransitions: Int {
        store.plan?.transitions.count ?? 0
    }

    public var body: some View {
        if let tr = transition {
            let issues = AuditTranslator.issuesFor(store.audit, target: "transition:\(index)")
            let auditionURL = tr.audition.map { store.api.resolveURL($0.audioUrl)?.absoluteString ?? $0.audioUrl }
            let isPlayingThis = store.audioEngine.playing && auditionURL != nil && store.playingUrl == auditionURL
            let playheadU: Double? = {
                guard let aud = tr.audition, auditionURL != nil, store.playingUrl == auditionURL else { return nil }
                let t = store.audioEngine.currentTime
                guard t >= aud.transitionStartSec && t <= aud.transitionEndSec else { return nil }
                return (t - aud.transitionStartSec) / max(0.05, aud.transitionEndSec - aud.transitionStartSec)
            }()

            VStack(alignment: .leading, spacing: 20) {
                headerSection(tr: tr, isPlayingThis: isPlayingThis)

                cueOverlapSection(tr: tr)

                ddspMetricsSection(tr: tr, issues: issues)

                if store.audit != nil {
                    AuditIssueListView(
                        issues: issues,
                        okText: "Nenhum problema encontrado nesta transição."
                    )
                }

                styleSelectorSection(tr: tr)

                durationAndOptimizeSection(tr: tr)

                AbTestPanelView(
                    store: store,
                    index: index,
                    resetKey: "\(tr.fromId)-\(tr.toId)-\(tr.beats)-\(tr.style.rawValue)"
                )

                loopsAndFxSection(tr: tr)

                rampAndStemsSection(tr: tr)

                auditionSection(tr: tr, isPlayingThis: isPlayingThis)

                VStack(alignment: .leading, spacing: 10) {
                    Text("Curvas de automação")
                        .font(.headline)
                        .foregroundStyle(Color.studioFG)

                    CurveEditorView(
                        store: store,
                        transition: tr,
                        index: index,
                        playheadU: playheadU
                    )
                }
                .padding(16)
                .studioPanel()
            }
            .onAppear {
                optimizeStyle = tr.style
            }
            .onChange(of: tr.style) { _, next in
                optimizeStyle = next
            }
        }
    }

    // MARK: - Cabeçalho Dual-Deck A → B

    @ViewBuilder
    private func headerSection(tr: PlanTransition, isPlayingThis: Bool) -> some View {
        let styleMeta = MusicMetadata.transitionStyleMeta[tr.style]
        let styleColor = styleMeta?.swiftUIColor ?? .studioAccent
        let bpmDiffPct = tr.bpmA > 0 ? ((tr.bpmB - tr.bpmA) / tr.bpmA) * 100.0 : 0.0

        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                BadgePill("Transição \(index + 1) / \(totalTransitions)", color: .studioAccent)
                BadgePill(styleMeta?.dj ?? tr.style.rawValue, color: styleColor)
                Text("\(tr.beats) batidas · \(String(format: "%.1f", tr.durationSec)) s")
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                Button {
                    store.openConsoleWithTransition(index)
                } label: {
                    Label("Mesa DJ", systemImage: "record.circle")
                }
                .buttonStyle(.bordered)
                .help("Carregar este par nos Decks A e B da Mesa de DJ ao vivo")

                Button {
                    if isPlayingThis {
                        store.audioEngine.pause()
                    } else {
                        Task {
                            auditioningIndex = index
                            defer { auditioningIndex = nil }
                            _ = await store.auditionTransition(index)
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        if auditioningIndex == index {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: isPlayingThis ? "pause.fill" : "play.fill")
                        }
                        Text(
                            isPlayingThis
                                ? "Pausar prévia"
                                : (auditioningIndex == index ? "Renderizando…" : "Ouvir Transição")
                        )
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(auditioningIndex != nil && auditioningIndex != index)
            }

            // Cartões Deck A → Deck B
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Deck A · Saindo")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.studioAccent)
                        Spacer()
                        CamelotBadgeView(musicalKey: tr.keyA, compact: true)
                        Text(String(format: "%.1f BPM", tr.bpmA))
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                    Text(tr.fromName)
                        .font(.headline)
                        .foregroundStyle(Color.studioFG)
                        .lineLimit(1)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)
                .overlay(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(Color.studioAccent)
                        .frame(width: 3)
                        .padding(.vertical, 6)
                }

                VStack(spacing: 4) {
                    Image(systemName: "arrow.right")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.studioMuted)
                        .frame(width: 28, height: 28)
                        .background(
                            Circle()
                                .fill(Color.studioRaised)
                                .overlay(Circle().strokeBorder(Color.studioLine, lineWidth: 1))
                        )

                    Text(String(format: "%+.1f%%", bpmDiffPct))
                        .studioNumericFont(.caption2, weight: .medium)
                        .foregroundStyle(abs(bpmDiffPct) > 6 ? Color.studioWarn : Color.studioSubtle)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Deck B · Entrando")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.studioDeckB)
                        Spacer()
                        CamelotBadgeView(musicalKey: tr.keyB, compact: true)
                        Text(String(format: "%.1f BPM", tr.bpmB))
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                    Text(tr.toName)
                        .font(.headline)
                        .foregroundStyle(Color.studioFG)
                        .lineLimit(1)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)
                .overlay(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(Color.studioDeckB)
                        .frame(width: 3)
                        .padding(.vertical, 6)
                }
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Alinhamento de Cues & Sobreposição

    @ViewBuilder
    private func cueOverlapSection(tr: PlanTransition) -> some View {
        let cueInA = tr.cueInA ?? 0
        let cueOutA = tr.cueOutA ?? tr.totalBeatsA ?? tr.beats
        let totalA = tr.totalBeatsA ?? cueOutA
        let cueInB = tr.cueInB ?? 0
        let cueOutB = tr.cueOutB ?? tr.totalBeatsB ?? tr.beats
        let totalB = tr.totalBeatsB ?? cueOutB
        let exitStartA = max(cueInA, cueOutA - tr.beats)
        let entryEndB = min(cueOutB, cueInB + tr.beats)
        let maxOverlap = max(2, min(cueOutA - cueInA, cueOutB - cueInB))
        let harmonyPct = Int((tr.camelotScore * 100.0).rounded())
        let harmonyColor: Color = tr.camelotScore >= 0.85 ? .studioOK : (tr.camelotScore >= 0.65 ? .studioWarn : .studioBad)

        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Alinhamento de Cues & Sobreposição", systemImage: "timeline.selection")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                BadgePill("Camelot: \(tr.camelotRelation) (\(harmonyPct)%)", color: harmonyColor)
                BadgePill("Máx sobreposição: \(maxOverlap)b", color: .studioMuted)
            }

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Saída Deck A: B\(exitStartA) → B\(cueOutA)")
                        .studioNumericFont(.caption, weight: .semibold)
                        .foregroundStyle(Color.studioAccent)
                    Text("Janela da faixa A: B\(cueInA) .. B\(cueOutA) (total \(totalA)b)")
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .studioCard(cornerRadius: 8)

                VStack(alignment: .leading, spacing: 2) {
                    Text("Entrada Deck B: B\(cueInB) → B\(entryEndB)")
                        .studioNumericFont(.caption, weight: .semibold)
                        .foregroundStyle(Color.studioDeckB)
                    Text("Janela da faixa B: B\(cueInB) .. B\(cueOutB) (total \(totalB)b)")
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .studioCard(cornerRadius: 8)
            }
        }
        .padding(14)
        .studioPanel()
    }

    // MARK: - Métricas Psicoacústicas DDSP

    @ViewBuilder
    private func ddspMetricsSection(tr: PlanTransition, issues: [PlainIssue]) -> some View {
        let m = tr.metrics
        let imp = m["ddsp_improvement_pct"]
        let bassClash = m["ddsp_bass_clash"]
        let vocalOverlap = m["vocal_overlap"]
        let ddspLoss = m["ddsp_loss"]
        let ddspLoudness = m["ddsp_loudness"]
        let ddspVocalClash = m["ddsp_vocal_clash"]
        let harmonicClash = m["harmonic_clash"]
        let bassText = bassLevelText(issues: issues, bassClash: bassClash)
        let bassTone: Color = bassText == "Baixo" ? .studioOK : (bassText == "Moderado" ? .studioWarn : (bassText == "Alto" ? .studioBad : .studioFG))

        LazyVGrid(columns: [GridItem(.adaptive(minimum: 144), spacing: 8)], spacing: 8) {
            TelemetryMetricCard(
                label: "Ganho DDSP",
                value: imp.map { String(format: "%+.0f%%", $0) } ?? "—",
                tone: imp.map { $0 >= 10 ? .studioOK : ($0 >= 0 ? .studioFG : .studioWarn) } ?? .studioMuted
            )
            TelemetryMetricCard(
                label: "Choque de grave",
                value: bassClash.map { "\(bassText) (\($0.formatted(.number.precision(.fractionLength(3)))))" } ?? bassText,
                tone: bassTone
            )
            TelemetryMetricCard(
                label: "Vozes juntas",
                value: vocalOverlap.map { "\(Int(($0 * 100).rounded()))%" } ?? "—",
                tone: (vocalOverlap ?? 0) > 0.45 ? .studioWarn : .studioFG
            )
            TelemetryMetricCard(
                label: "Loss DDSP",
                value: ddspLoss.map { String(format: "%.3f", $0) } ?? "—",
                tone: .studioFG
            )
            TelemetryMetricCard(
                label: "Loudness DDSP",
                value: ddspLoudness.map { String(format: "%.3f", $0) } ?? "—",
                tone: .studioFG
            )
            TelemetryMetricCard(
                label: "Choque vocal DDSP",
                value: ddspVocalClash.map { String(format: "%.3f", $0) } ?? "—",
                tone: (ddspVocalClash ?? 0) > 0.2 ? .studioWarn : .studioFG
            )
            TelemetryMetricCard(
                label: "Choque harmônico",
                value: harmonicClash.map { String(format: "%.2f", $0) } ?? "—",
                tone: (harmonicClash ?? 0) > 0.4 ? .studioWarn : .studioFG
            )
            if let aud = tr.audition {
                TelemetryMetricCard(
                    label: "Bumbo (Kick)",
                    value: String(format: "%+.1f ms (%d%%)", aud.kickShiftMs, Int((aud.kickConfidence * 100).rounded())),
                    tone: abs(aud.kickShiftMs) <= 12 ? .studioOK : .studioWarn
                )
            }
        }
    }

    // MARK: - 10 Estilos de Transição

    @ViewBuilder
    private func styleSelectorSection(tr: PlanTransition) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Estilo da transição")
                .font(.headline)
                .foregroundStyle(Color.studioFG)

            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 8) {
                ForEach(Self.orderedStyles) { style in
                    if let meta = MusicMetadata.transitionStyleMeta[style] {
                        let active = tr.style == style
                        let styleColor = meta.swiftUIColor

                        Button {
                            guard style != tr.style else { return }
                            Task {
                                pendingStyle = style
                                defer { pendingStyle = nil }
                                await store.updateTransition(index, patch: UpdateTransitionPatch(style: style))
                            }
                        } label: {
                            HStack(spacing: 10) {
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(styleColor.opacity(active ? 1.0 : 0.48))
                                    .frame(width: 3)
                                    .padding(.vertical, 4)

                                VStack(alignment: .leading, spacing: 3) {
                                    HStack {
                                        Text(meta.title)
                                            .font(.subheadline.weight(.semibold))
                                            .foregroundStyle(Color.studioFG)
                                        Spacer()
                                        Text(meta.dj)
                                            .font(.caption2.weight(.semibold))
                                            .foregroundStyle(active ? styleColor : Color.studioSubtle)
                                    }
                                    Text(meta.desc)
                                        .font(.caption)
                                        .foregroundStyle(Color.studioMuted)
                                        .lineLimit(2)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 9)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(active ? styleColor.opacity(0.12) : Color.studioPanel)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(active ? styleColor.opacity(0.65) : Color.studioLine, lineWidth: active ? 1.5 : 1)
                            )
                            .opacity(pendingStyle == style ? 0.6 : 1.0)
                        }
                        .buttonStyle(.plain)
                        .disabled(pendingStyle != nil)
                    }
                }
            }
        }
    }

    // MARK: - Duração em Batidas & Otimizar com DDSP

    @ViewBuilder
    private func durationAndOptimizeSection(tr: PlanTransition) -> some View {
        let maxOverlap = max(2, min((tr.cueOutA ?? 512) - (tr.cueInA ?? 0), (tr.cueOutB ?? 512) - (tr.cueInB ?? 0)))

        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Text("Duração em batidas")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(Color.studioMuted)
                        Text("\(tr.beats)b (\(String(format: "%.1f", tr.durationSec)) s)")
                            .studioNumericFont(.subheadline, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                    }

                    HStack(spacing: 6) {
                        ForEach([4, 8, 16, 32, 64], id: \.self) { preset in
                            Toggle(
                                "\(preset)b",
                                isOn: Binding(
                                    get: { tr.beats == preset },
                                    set: { isOn in
                                        if isOn && tr.beats != preset {
                                            Task { await store.updateTransition(index, patch: UpdateTransitionPatch(beats: preset)) }
                                        }
                                    }
                                )
                            )
                            .toggleStyle(.button)
                            .controlSize(.small)
                            .disabled(preset > maxOverlap || store.isBusy)
                        }

                        Stepper(
                            "",
                            value: Binding(
                                get: { tr.beats },
                                set: { next in
                                    let clamped = max(2, min(min(128, maxOverlap), next))
                                    if clamped != tr.beats {
                                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(beats: clamped)) }
                                    }
                                }
                            ),
                            in: 2...max(tr.beats, min(128, max(2, maxOverlap))),
                            step: 2
                        )
                        .labelsHidden()
                    }
                }

                Spacer()

                VStack(alignment: .trailing, spacing: 8) {
                    HStack(spacing: 8) {
                        Picker("Estilo DDSP", selection: Binding(
                            get: { optimizeStyle ?? tr.style },
                            set: { optimizeStyle = $0 }
                        )) {
                            ForEach(Self.orderedStyles) { st in
                                Text(MusicMetadata.transitionStyleMeta[st]?.title ?? st.rawValue).tag(st)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 170)

                        Button {
                            Task {
                                isOptimizing = true
                                defer { isOptimizing = false }
                                await store.optimizeTransition(index, steps: Int(ddspSteps), style: optimizeStyle ?? tr.style)
                            }
                        } label: {
                            HStack(spacing: 6) {
                                if isOptimizing {
                                    ProgressView()
                                        .controlSize(.small)
                                } else {
                                    Image(systemName: "arrow.triangle.2.circlepath")
                                }
                                Text(isOptimizing ? "Otimizando…" : "Otimizar com DDSP")
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(isOptimizing || store.isBusy)
                    }

                    HStack(spacing: 8) {
                        Text("Passos: \(Int(ddspSteps))")
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioSubtle)
                        Slider(value: $ddspSteps, in: 40...260, step: 20)
                            .frame(width: 140)
                            .tint(.studioFX)
                    }
                }
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Loops & Efeitos na Transição

    @ViewBuilder
    private func loopsAndFxSection(tr: PlanTransition) -> some View {
        let defaultLoopABeat = Double(max(tr.cueInA ?? 0, (tr.cueOutA ?? tr.beats) - tr.beats))
        let maxLoopABeat = tr.loopA.map { max(0.0, Double((tr.totalBeatsA ?? tr.cueOutA ?? 256)) - $0.lengthBeats) } ?? 0.0
        let defaultLoopBBeat = Double(tr.cueInB ?? 0)
        let maxLoopBBeat = tr.loopB.map { max(0.0, Double((tr.totalBeatsB ?? tr.cueOutB ?? 256)) - $0.lengthBeats) } ?? 0.0

        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Loops & Efeitos na Transição", systemImage: "repeat")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("Deck A (saindo) e Deck B (entrando)")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
            }

            HStack(alignment: .top, spacing: 12) {
                // Loop-Out Deck A
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Loop-Out · Deck A")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.studioAccent)
                        Spacer()
                        if tr.loopA != nil {
                            Button("Desativar", role: .destructive) {
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearLoopA: true)) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }

                    HStack(spacing: 8) {
                        let loopALengthOptions = Array(Set([0, 4, 8] + (tr.loopA.map { [Int($0.lengthBeats)] } ?? []))).sorted()
                        Picker("Tamanho Loop-Out", selection: Binding(
                            get: { tr.loopA.map { Int($0.lengthBeats) } ?? 0 },
                            set: { nextLen in
                                if nextLen == 0 {
                                    Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearLoopA: true)) }
                                } else {
                                    let spec = LoopSpec(
                                        atBeat: tr.loopA?.atBeat ?? defaultLoopABeat,
                                        lengthBeats: Double(nextLen),
                                        repeats: tr.loopA?.repeats ?? max(2, Int((Double(tr.beats) / Double(nextLen)).rounded())),
                                        mode: tr.loopA?.mode ?? .ramp_hpf,
                                        role: .loop_out
                                    )
                                    Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopA: spec)) }
                                }
                            }
                        )) {
                            ForEach(loopALengthOptions, id: \.self) { len in
                                Text(len == 0 ? "Desligado" : "Loop \(len) batidas").tag(len)
                            }
                        }
                        .labelsHidden()

                        Picker("Modo Loop-Out", selection: Binding(
                            get: { tr.loopA?.mode ?? .ramp_hpf },
                            set: { nextMode in
                                guard var spec = tr.loopA else { return }
                                spec.mode = nextMode
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopA: spec)) }
                            }
                        )) {
                            ForEach(LoopMode.allCases) { mode in
                                Text(MusicMetadata.loopModeLabels[mode] ?? mode.rawValue).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .disabled(tr.loopA == nil)
                    }

                    if let loopA = tr.loopA {
                        let repeatChoices = Array(Set([2, 3, 4, 6, 8, loopA.repeats])).sorted()
                        HStack(spacing: 10) {
                            BeatStepFieldView(
                                label: "Batida na faixa A",
                                value: loopA.atBeat,
                                minValue: 0,
                                maxValue: maxLoopABeat,
                                step: 4
                            ) { nextBeat in
                                var updated = loopA
                                updated.atBeat = nextBeat
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopA: updated)) }
                            }

                            VStack(alignment: .leading, spacing: 3) {
                                Text("Repetições")
                                    .font(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                                Picker("", selection: Binding(
                                    get: { loopA.repeats },
                                    set: { nextRep in
                                        var updated = loopA
                                        updated.repeats = nextRep
                                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopA: updated)) }
                                    }
                                )) {
                                    ForEach(repeatChoices, id: \.self) { r in
                                        Text("\(r)× (\(r * Int(loopA.lengthBeats))b)").tag(r)
                                    }
                                }
                                .labelsHidden()
                            }
                        }
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)

                // Loop-In Teaser Deck B
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Loop-In Teaser · Deck B")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.studioDeckB)
                        Spacer()
                        if tr.loopB != nil {
                            Button("Desativar", role: .destructive) {
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearLoopB: true)) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }

                    HStack(spacing: 8) {
                        let loopBLengthOptions = Array(Set([0, 4, 8] + (tr.loopB.map { [Int($0.lengthBeats)] } ?? []))).sorted()
                        Picker("Tamanho Loop-In", selection: Binding(
                            get: { tr.loopB.map { Int($0.lengthBeats) } ?? 0 },
                            set: { nextLen in
                                if nextLen == 0 {
                                    Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearLoopB: true)) }
                                } else {
                                    let spec = LoopSpec(
                                        atBeat: tr.loopB?.atBeat ?? defaultLoopBBeat,
                                        lengthBeats: Double(nextLen),
                                        repeats: tr.loopB?.repeats ?? 2,
                                        mode: tr.loopB?.mode ?? .repeat,
                                        role: .loop_in
                                    )
                                    Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopB: spec)) }
                                }
                            }
                        )) {
                            ForEach(loopBLengthOptions, id: \.self) { len in
                                Text(len == 0 ? "Desligado" : "Teaser \(len) batidas").tag(len)
                            }
                        }
                        .labelsHidden()

                        Picker("Modo Loop-In", selection: Binding(
                            get: { tr.loopB?.mode ?? .repeat },
                            set: { nextMode in
                                guard var spec = tr.loopB else { return }
                                spec.mode = nextMode
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopB: spec)) }
                            }
                        )) {
                            ForEach(LoopMode.allCases) { mode in
                                Text(MusicMetadata.loopModeLabels[mode] ?? mode.rawValue).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .disabled(tr.loopB == nil)
                    }

                    if let loopB = tr.loopB {
                        let repeatChoices = Array(Set([2, 3, 4, 6, loopB.repeats])).sorted()
                        HStack(spacing: 10) {
                            BeatStepFieldView(
                                label: "Batida na faixa B",
                                value: loopB.atBeat,
                                minValue: 0,
                                maxValue: maxLoopBBeat,
                                step: 4
                            ) { nextBeat in
                                var updated = loopB
                                updated.atBeat = nextBeat
                                Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopB: updated)) }
                            }

                            VStack(alignment: .leading, spacing: 3) {
                                Text("Repetições")
                                    .font(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                                Picker("", selection: Binding(
                                    get: { loopB.repeats },
                                    set: { nextRep in
                                        var updated = loopB
                                        updated.repeats = nextRep
                                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(loopB: updated)) }
                                    }
                                )) {
                                    ForEach(repeatChoices, id: \.self) { r in
                                        Text("\(r)× (\(r * Int(loopB.lengthBeats))b)").tag(r)
                                    }
                                }
                                .labelsHidden()
                            }
                        }
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8)
            }

            Divider()

            // FX Saída (Deck A) e FX Entrada (Deck B)
            HStack(alignment: .top, spacing: 12) {
                transitionFxInspector(
                    title: "Efeito de saída (Deck A)",
                    accent: .studioAccent,
                    effect: tr.fxOut,
                    beats: tr.beats,
                    onSelectKind: { kind in
                        if let kind {
                            let timing = Self.defaultFxOutTiming(kind: kind, beats: tr.beats)
                            let spec = EffectSpec(
                                kind: kind,
                                atBeat: timing.atBeat,
                                durationBeats: timing.durationBeats,
                                params: MusicMetadata.effectMeta[kind]?.defaults
                            )
                            Task { await store.updateTransition(index, patch: UpdateTransitionPatch(fxOut: spec)) }
                        } else {
                            Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearFxOut: true)) }
                        }
                    },
                    onUpdate: { updated in
                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(fxOut: updated)) }
                    }
                )

                transitionFxInspector(
                    title: "Efeito de entrada (Deck B)",
                    accent: .studioDeckB,
                    effect: tr.fxIn,
                    beats: tr.beats,
                    onSelectKind: { kind in
                        if let kind {
                            let dur = Double(min(tr.beats, kind == .sub_drop ? 4 : 8))
                            let spec = EffectSpec(
                                kind: kind,
                                atBeat: 0,
                                durationBeats: dur,
                                params: MusicMetadata.effectMeta[kind]?.defaults
                            )
                            Task { await store.updateTransition(index, patch: UpdateTransitionPatch(fxIn: spec)) }
                        } else {
                            Task { await store.updateTransition(index, patch: UpdateTransitionPatch(clearFxIn: true)) }
                        }
                    },
                    onUpdate: { updated in
                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(fxIn: updated)) }
                    }
                )
            }
        }
        .padding(16)
        .studioPanel()
    }

    @ViewBuilder
    private func transitionFxInspector(
        title: String,
        accent: Color,
        effect: EffectSpec?,
        beats: Int,
        onSelectKind: @escaping (EffectKind?) -> Void,
        onUpdate: @escaping (EffectSpec) -> Void
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "wand.and.stars")
                    .font(.caption)
                    .foregroundStyle(accent)
                Text(title)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                if effect != nil {
                    Button("Limpar", role: .destructive) {
                        onSelectKind(nil)
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                }
            }

            Picker("", selection: Binding(
                get: { effect?.kind.rawValue ?? "none" },
                set: { raw in
                    onSelectKind(raw == "none" ? nil : EffectKind(rawValue: raw))
                }
            )) {
                Text("Nenhum efeito").tag("none")
                ForEach(EffectKind.allCases) { kind in
                    Text(MusicMetadata.effectMeta[kind]?.title ?? kind.rawValue).tag(kind.rawValue)
                }
            }
            .labelsHidden()

            if let effect {
                let durOptions = Array(Set([1, 2, 4, 8, 16].filter { $0 <= beats } + [Int(effect.durationBeats)])).sorted()
                HStack(spacing: 10) {
                    BeatStepFieldView(
                        label: "Início na virada",
                        value: effect.atBeat,
                        minValue: 0,
                        maxValue: max(0, Double(beats) - effect.durationBeats),
                        step: 1
                    ) { nextBeat in
                        var updated = effect
                        updated.atBeat = nextBeat
                        onUpdate(updated)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        Text("Duração FX")
                            .font(.caption)
                            .foregroundStyle(Color.studioSubtle)
                        Picker("", selection: Binding(
                            get: { Int(effect.durationBeats) },
                            set: { nextDur in
                                var updated = effect
                                let d = Double(min(beats, nextDur))
                                updated.durationBeats = d
                                updated.atBeat = min(updated.atBeat, max(0, Double(beats) - d))
                                onUpdate(updated)
                            }
                        )) {
                            ForEach(durOptions, id: \.self) { d in
                                Text("\(d) \(d == 1 ? "batida" : "batidas")").tag(d)
                            }
                        }
                        .labelsHidden()
                    }
                }
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 8)
    }

    // MARK: - Tempo Ramp & Stems

    @ViewBuilder
    private func rampAndStemsSection(tr: PlanTransition) -> some View {
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Ajuste de andamento (Tempo Ramp)")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioMuted)

                Picker("", selection: Binding(
                    get: { tr.tempoRamp },
                    set: { nextRamp in
                        Task { await store.updateTransition(index, patch: UpdateTransitionPatch(tempoRamp: nextRamp)) }
                    }
                )) {
                    ForEach([RampCurve.s_curve, .linear, .constant]) { r in
                        Text(MusicMetadata.rampLabels[r] ?? r.rawValue).tag(r)
                    }
                }
                .labelsHidden()
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 6) {
                Toggle(isOn: Binding(
                    get: { tr.useStems },
                    set: { enabled in
                        let mode: StemMode = enabled ? (tr.stemMode == .none ? .vocal_duck_a : tr.stemMode) : .none
                        Task {
                            await store.updateTransition(
                                index,
                                patch: UpdateTransitionPatch(useStems: enabled, stemMode: mode)
                            )
                        }
                    }
                )) {
                    Text("Separação de faixas (Stems)")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(Color.studioFG)
                }
                .toggleStyle(.switch)

                Picker("Modo Stems", selection: Binding(
                    get: { tr.useStems ? tr.stemMode : .none },
                    set: { nextMode in
                        Task {
                            await store.updateTransition(
                                index,
                                patch: UpdateTransitionPatch(useStems: nextMode != .none, stemMode: nextMode)
                            )
                        }
                    }
                )) {
                    ForEach([StemMode.none, .vocal_duck_a, .vocal_bridge_a, .drum_swap]) { mode in
                        Text(MusicMetadata.stemModeLabels[mode] ?? mode.rawValue).tag(mode)
                    }
                }
                .labelsHidden()
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Audição & Espectrograma Mel

    @ViewBuilder
    private func auditionSection(tr: PlanTransition, isPlayingThis: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Audição da Transição & Espectrograma", systemImage: "waveform")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                Spacer()

                if let aud = tr.audition {
                    BadgePill(
                        String(format: "Kick %+.1f ms · Confiança %d%%", aud.kickShiftMs, Int((aud.kickConfidence * 100).rounded())),
                        color: abs(aud.kickShiftMs) <= 12 ? .studioOK : .studioWarn
                    )
                }

                Button {
                    if isPlayingThis {
                        store.audioEngine.pause()
                    } else {
                        Task {
                            auditioningIndex = index
                            defer { auditioningIndex = nil }
                            _ = await store.auditionTransition(index)
                        }
                    }
                } label: {
                    Label(isPlayingThis ? "Pausar" : "Ouvir Transição", systemImage: isPlayingThis ? "pause.fill" : "play.fill")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(auditioningIndex != nil && auditioningIndex != index)
            }

            if let aud = tr.audition, !aud.melSpectrogram.isEmpty {
                let totalDur = max(0.1, aud.totalDurationSec)
                let startRatio = max(0.0, min(1.0, aud.transitionStartSec / totalDur))
                let endRatio = max(0.0, min(1.0, aud.transitionEndSec / totalDur))
                let auditionURL = store.api.resolveURL(aud.audioUrl)?.absoluteString ?? aud.audioUrl
                let playheadRatio: Double? = (store.playingUrl == auditionURL && totalDur > 0)
                    ? max(0.0, min(1.0, store.audioEngine.currentTime / totalDur))
                    : nil

                MelSpectrogramView(
                    matrix: aud.melSpectrogram,
                    highlightStartRatio: startRatio,
                    highlightEndRatio: endRatio,
                    playheadRatio: playheadRatio,
                    height: 120
                )

                Text(
                    String(
                        format: "Trecho destacado: %.1fs – %.1fs (total %.1fs) · Deslocamento de bumbo: %+d amostras (%+.1f ms)",
                        aud.transitionStartSec,
                        aud.transitionEndSec,
                        aud.totalDurationSec,
                        aud.kickShiftSamples,
                        aud.kickShiftMs
                    )
                )
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioSubtle)
            } else {
                Text("Clique em \"Ouvir Transição\" para renderizar a prévia com alinhamento de bumbo e espectrograma Mel.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Helpers

    private static func defaultFxOutTiming(kind: EffectKind, beats: Int) -> (atBeat: Double, durationBeats: Double) {
        let b = Double(beats)
        if kind == .echo_out || kind == .spiral_echo || kind == .reverb_wash {
            let dur = min(b, max(2.0, floor(b / 2.0)))
            return (max(0.0, b - dur), dur)
        }
        if kind == .vinyl_brake || kind == .backspin {
            let dur = min(2.0, max(1.0, b * 0.25))
            return (max(0.0, b * 0.5 - dur), dur)
        }
        if kind == .noise_riser {
            let dur = min(8.0, max(4.0, floor(b / 2.0)))
            return (max(0.0, b * 0.5 - dur), dur)
        }
        return (0.0, min(b, 8.0))
    }

    private func bassLevelText(issues: [PlainIssue], bassClash: Double?) -> String {
        if issues.contains(where: { $0.code == "BASS_CLASH_HIGH" }) { return "Alto" }
        if issues.contains(where: { $0.code == "BASS_CLASH_MODERATE" }) { return "Moderado" }
        guard let bassClash else { return "—" }
        if bassClash > 0.14 { return "Alto" }
        if bassClash > 0.085 { return "Moderado" }
        return "Baixo"
    }
}

// MARK: - Subcomponentes Reutilizáveis (Mix)

struct AuditIssueListView: View {
    let issues: [PlainIssue]
    let okText: String

    @State private var expandedIds: Set<String> = []

    var body: some View {
        if issues.isEmpty {
            if !okText.isEmpty {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(Color.studioOK)
                    Text(okText)
                        .font(.callout)
                        .foregroundStyle(Color.studioOK)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color.studioOK.opacity(0.09))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(Color.studioOK.opacity(0.26), lineWidth: 1)
                        )
                )
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                ForEach(issues) { issue in
                    let tone = issue.level.studioColor
                    let label = AuditTranslator.levelLabel[issue.level] ?? "Nota"
                    let expanded = expandedIds.contains(issue.id)

                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: issue.level == .info ? "info.circle.fill" : "exclamationmark.triangle.fill")
                            .foregroundStyle(tone)
                            .padding(.top, 2)

                        VStack(alignment: .leading, spacing: 4) {
                            Text("\(label): ")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(tone)
                            + Text(issue.title)
                                .font(.callout)
                                .foregroundStyle(Color.studioFG)

                            if !issue.fix.isEmpty {
                                Text(issue.fix)
                                    .font(.subheadline)
                                    .foregroundStyle(Color.studioMuted)
                            }

                            Button {
                                if expanded {
                                    expandedIds.remove(issue.id)
                                } else {
                                    expandedIds.insert(issue.id)
                                }
                            } label: {
                                Text(expanded ? "Ocultar detalhe técnico" : "Detalhe técnico")
                                    .font(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            .buttonStyle(.borderless)
                            .controlSize(.small)

                            if expanded {
                                Text(issue.technical)
                                    .studioNumericFont(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                                    .textSelection(.enabled)
                                    .padding(.top, 2)
                            }
                        }
                    }
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(tone.opacity(issue.level == .info ? 0.05 : 0.09))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .strokeBorder(tone.opacity(0.28), lineWidth: 1)
                            )
                    )
                }
            }
        }
    }
}

private struct TelemetryMetricCard: View {
    let label: String
    let value: String
    let tone: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2.weight(.medium))
                .foregroundStyle(Color.studioMuted)
                .lineLimit(1)
            Text(value)
                .studioNumericFont(.subheadline, weight: .semibold)
                .foregroundStyle(tone)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 8)
    }
}

private struct BeatStepFieldView: View {
    let label: String
    let value: Double
    let minValue: Double
    let maxValue: Double
    let step: Double
    let onCommit: (Double) -> Void

    private func clamp(_ v: Double) -> Double {
        let rounded = (v * 2.0).rounded() / 2.0
        return max(minValue, min(maxValue, rounded))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)
                .lineLimit(1)

            HStack(spacing: 4) {
                Button("−\(Int(step))") {
                    onCommit(clamp(value - step))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(value <= minValue)

                Text(value.truncatingRemainder(dividingBy: 1) == 0 ? "\(Int(value))" : String(format: "%.1f", value))
                    .studioNumericFont(.callout, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(minWidth: 38)

                Button("+\(Int(step))") {
                    onCommit(clamp(value + step))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(value >= maxValue)
            }
        }
    }
}

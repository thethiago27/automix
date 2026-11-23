import AutoMixCore
import SwiftUI

/// Efeitos DJ no ritmo da música, em três passos:
/// 1. escolher o efeito na lista (agrupada pelo que o efeito faz no set);
/// 2. escolher onde ele entra, clicando na forma de onda;
/// 3. ouvir, comparar com o original e adicionar ao mix.
///
/// Só os ajustes que mudam o caráter do efeito ficam à vista. Termos técnicos
/// (Hz, Q, duty, bits, margem da prévia, LUFS) ficam em "Avançado" e nos tooltips.
public struct FxLabView: View {
    public let store: StudioStore

    @State private var kind: EffectKind = .beat_repeat
    @State private var atBeat: Double = 16
    @State private var durationBeats: Double = 4
    @State private var marginBeats: Double = 6
    @State private var params: [String: AnyCodable] = [:]
    @State private var localPreview: FxPreviewData?
    @State private var localPreviewRequest: FxRequestSnapshot?
    @State private var rendering: Bool = false
    @State private var applying: Bool = false
    @State private var exporting: Bool = false
    @State private var applied: Bool = false
    @State private var exportLufs: Double = -14.0
    @AppStorage("automix.fxlab.showAdvanced") private var showAdvanced = false

    public init(store: StudioStore) {
        self.store = store
    }

    // MARK: - Estado derivado

    private var activeTrack: TrackSummary? {
        store.selectedTrack
    }

    private var activeWaveform: TrackWaveformData? {
        guard let activeTrack else { return nil }
        return store.waveformCache[activeTrack.trackId]
    }

    private var currentMeta: MusicMetadata.EffectMeta {
        MusicMetadata.effectMeta[kind] ?? MusicMetadata.effectMeta[.beat_repeat]!
    }

    private var effectSelection: Binding<EffectKind?> {
        Binding(
            get: { kind },
            set: { next in
                if let next, next != kind {
                    selectKind(next)
                }
            }
        )
    }

    private var displayedPreview: FxPreviewData? {
        guard let activeTrack else { return nil }
        if let localPreview, localPreview.trackId == activeTrack.trackId {
            return localPreview
        }
        if let storePreview = store.fxPreview, storePreview.trackId == activeTrack.trackId {
            return storePreview
        }
        return nil
    }

    private var inPlan: Bool {
        guard let activeTrack, let plan = store.plan else { return false }
        return plan.tracks.contains(where: { $0.trackId == activeTrack.trackId })
    }

    /// Pedido que geraria a prévia com os ajustes atuais.
    private var currentRequest: FxRequestSnapshot {
        FxRequestSnapshot(
            trackId: activeTrack?.trackId,
            kind: kind,
            atBeat: atBeat,
            durationBeats: durationBeats,
            params: params,
            marginBeats: marginBeats
        )
    }

    /// A prévia local foi gerada exatamente com os ajustes atuais (dá para tocar sem renderizar de novo).
    private var previewIsCurrent: Bool {
        guard let localPreview, let localPreviewRequest else { return false }
        return localPreview.trackId == activeTrack?.trackId && localPreviewRequest == currentRequest
    }

    /// A prévia exibida não corresponde mais aos ajustes atuais.
    private func previewIsStale(_ preview: FxPreviewData) -> Bool {
        if let localPreviewRequest, localPreview?.trackId == preview.trackId {
            return localPreviewRequest != currentRequest
        }
        return preview.kind != kind
            || abs(preview.atBeat - atBeat) > 0.01
            || abs(preview.durationBeats - durationBeats) > 0.01
    }

    // MARK: - Body

    public var body: some View {
        Group {
            if let activeTrack {
                mainContent(track: activeTrack)
            } else {
                emptyStateView
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.studioBase)
        .onAppear {
            initializeIfNeeded()
        }
        .onChange(of: store.selectedTrack?.trackId) { _, newId in
            handleTrackChanged(trackId: newId)
        }
    }

    // MARK: - Estado Vazio

    private var emptyStateView: some View {
        ContentUnavailableView {
            Label("Nenhuma música para aplicar efeitos", systemImage: "wand.and.stars")
        } description: {
            Text("Adicione músicas na etapa Músicas para testar eco, filtro, freio de vinil e outros efeitos no ritmo da música.")
        } actions: {
            Button {
                store.setTab(.library)
            } label: {
                Label("Ir para Músicas", systemImage: "music.note.list")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Layout principal

    private func mainContent(track: TrackSummary) -> some View {
        let meta = currentMeta

        return HStack(spacing: 0) {
            effectList
                .frame(width: 236)

            Divider()

            VStack(spacing: 0) {
                editorHeader(track: track, meta: meta)

                Divider()

                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        placementCard(track: track)
                        settingsCard(meta: meta)
                        if let preview = displayedPreview {
                            previewCard(track: track, preview: preview, meta: meta)
                        }
                    }
                    .padding(20)
                    .frame(maxWidth: 940, alignment: .leading)
                    .frame(maxWidth: .infinity, alignment: .center)
                }
                .studioScrollEdgeEffect()
            }
            .frame(maxWidth: .infinity)
        }
    }

    // MARK: - Lista de efeitos

    private var effectList: some View {
        List(selection: effectSelection) {
            ForEach(Self.groups) { group in
                Section(group.title) {
                    ForEach(group.kinds, id: \.self) { item in
                        let meta = MusicMetadata.effectMeta[item]
                        Label(meta?.title ?? item.rawValue, systemImage: Self.symbol(for: item))
                            .font(.body)
                            .tag(item)
                            .help(meta?.desc ?? "")
                    }
                }
            }
        }
        .listStyle(.inset)
        .scrollContentBackground(.hidden)
        .background(Color.studioPanel)
        .studioScrollEdgeEffect()
        .accessibilityLabel("Efeitos")
    }

    // MARK: - Cabeçalho do editor (fixo)

    private func editorHeader(track: TrackSummary, meta: MusicMetadata.EffectMeta) -> some View {
        HStack(alignment: .center, spacing: 14) {
            Image(systemName: Self.symbol(for: kind))
                .font(.title3.weight(.semibold))
                .foregroundStyle(Color.studioAccent)
                .frame(width: 40, height: 40)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.studioAccentSoft)
                )

            VStack(alignment: .leading, spacing: 3) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(meta.title)
                        .font(.headline)
                        .foregroundStyle(Color.studioFG)
                    if !meta.dj.isEmpty {
                        Text(meta.dj)
                            .font(.caption)
                            .foregroundStyle(Color.studioSubtle)
                    }
                }
                Text(meta.desc)
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            actionButtons(track: track, meta: meta)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    /// Ordem do macOS: ação principal no fim (trailing). Uma única ação em destaque: Ouvir.
    private func actionButtons(track: TrackSummary, meta: MusicMetadata.EffectMeta) -> some View {
        HStack(spacing: 8) {
            if exporting {
                ProgressView()
                    .controlSize(.small)
                    .help("Exportando trecho…")
            }

            Menu {
                Button {
                    Task { await exportFxTrack(track: track) }
                } label: {
                    Label("Exportar trecho com efeito…", systemImage: "square.and.arrow.down")
                }
                .disabled(exporting)
            } label: {
                Image(systemName: "ellipsis.circle")
                    .font(.body)
                    .foregroundStyle(Color.studioMuted)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("Mais ações")

            Button {
                Task { await applyToPlan(track: track, meta: meta) }
            } label: {
                Label(
                    applied ? "Adicionado ao mix" : "Adicionar ao mix",
                    systemImage: applied ? "checkmark" : "plus"
                )
            }
            .buttonStyle(.bordered)
            .disabled(!inPlan || applying)
            .help(
                store.plan == nil
                    ? "Crie o mix primeiro"
                    : (!inPlan ? "Esta música não está no mix" : "Adiciona este efeito a esta música no mix")
            )

            Button {
                Task { await listen(track: track, meta: meta) }
            } label: {
                HStack(spacing: 6) {
                    if rendering {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: "play.fill")
                    }
                    Text(rendering ? "Preparando…" : "Ouvir")
                }
            }
            .buttonStyle(.borderedProminent)
            .disabled(rendering)
            .keyboardShortcut(.return, modifiers: [.command])
            .help("Gera a prévia do trecho com o efeito e toca (⌘↩)")
        }
    }

    // MARK: - Card 1: Onde aplicar

    private func placementCard(track: TrackSummary) -> some View {
        let endBeat = atBeat + durationBeats

        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                cardTitle("Onde aplicar")

                Spacer(minLength: 8)

                Picker("Música", selection: Binding(
                    get: { track.trackId },
                    set: { newId in
                        store.selectedTrackId = newId
                    }
                )) {
                    ForEach(store.tracks) { item in
                        Text(item.name).tag(item.trackId)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 240)
                .help("Música em que o efeito será testado")

                Text(String(format: "%.1f BPM", track.bpm))
                    .studioNumericFont(.caption, weight: .medium)
                    .foregroundStyle(Color.studioMuted)

                CamelotBadgeView(musicalKey: track.key, compact: true)
            }

            waveformView(track: track)

            Text("Clique na forma de onda para escolher onde o efeito começa · batidas \(formatBeat(atBeat)) a \(formatBeat(endBeat))")
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)

            positionControls(track: track)
        }
        .padding(16)
        .studioPanel()
    }

    private func waveformView(track: TrackSummary) -> some View {
        Group {
            if let wf = activeWaveform {
                let startSec = beatToSec(atBeat, wf: wf, fallbackBpm: track.bpm)
                let endSec = max(startSec + 0.05, beatToSec(atBeat + durationBeats, wf: wf, fallbackBpm: track.bpm))
                let downbeatSecs = wf.downbeats.compactMap { idx in
                    wf.beats.indices.contains(idx) ? wf.beats[idx] : nil
                }
                let trackAudioUrl = store.api.trackAudioURL(trackId: track.trackId).absoluteString
                let playheadSec: Double = store.playingUrl == trackAudioUrl ? store.audioEngine.currentTime : -1
                let maxStartBeat = maxStartBeat(for: track)

                WaveformCanvasView(
                    waveform: wf.waveform,
                    duration: wf.duration,
                    currentTime: playheadSec,
                    beats: wf.beats,
                    downbeats: downbeatSecs,
                    sections: wf.sections,
                    dropBeat: wf.drop,
                    highlightRange: startSec...endSec,
                    height: 140,
                    onSeek: { sec in
                        let beat = secToNearestBeat(sec, wf: wf, fallbackBpm: track.bpm)
                        atBeat = min(maxStartBeat, max(0, Double(beat)))
                        applied = false
                    }
                )
            } else {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                    Text("Carregando forma de onda…")
                        .font(.subheadline)
                        .foregroundStyle(Color.studioWellMuted)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 140)
                .studioWell(cornerRadius: 10)
                .task(id: track.trackId) {
                    _ = await store.loadWaveform(track.trackId)
                }
            }
        }
    }

    private func positionControls(track: TrackSummary) -> some View {
        let maxStartBeat = maxStartBeat(for: track)
        let startBinding = Binding<Double>(
            get: { min(maxStartBeat, max(0, atBeat)) },
            set: { next in
                atBeat = next
                applied = false
            }
        )

        return HStack(spacing: 20) {
            HStack(spacing: 8) {
                Text("Começa na batida")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                Text(formatBeat(atBeat))
                    .studioNumericFont(.subheadline, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(minWidth: 34, alignment: .trailing)
                Stepper("Começa na batida", value: startBinding, in: 0...maxStartBeat, step: 1)
                    .labelsHidden()
            }

            HStack(spacing: 8) {
                Text("Duração")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                Picker("Duração", selection: Binding(
                    get: { [2.0, 4.0, 8.0, 16.0].contains(durationBeats) ? durationBeats : -1.0 },
                    set: { val in
                        if val > 0 {
                            durationBeats = val
                            applied = false
                        }
                    }
                )) {
                    Text("2").tag(2.0)
                    Text("4").tag(4.0)
                    Text("8").tag(8.0)
                    Text("16").tag(16.0)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 150)

                Stepper("Duração", value: $durationBeats, in: 1...64, step: 1)
                    .labelsHidden()
                    .onChange(of: durationBeats) { _, _ in applied = false }

                Text(Fmt.beats(durationBeats))
                    .studioNumericFont(.subheadline, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
            }

            Spacer(minLength: 0)

            if let drop = track.drop {
                Button {
                    atBeat = max(0, Double(drop) - durationBeats)
                    applied = false
                } label: {
                    Label("Terminar no drop", systemImage: "flame.fill")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Posiciona o efeito para terminar exatamente no drop (batida \(drop))")
            }
        }
    }

    // MARK: - Card 2: Ajustes

    private func settingsCard(meta: MusicMetadata.EffectMeta) -> some View {
        let specs = Self.params(for: kind)
        let basic = specs.filter { !$0.advanced }
        let advanced = specs.filter(\.advanced)

        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                cardTitle("Ajustes")
                Spacer()
                Button("Restaurar padrão") {
                    params = meta.defaults
                    applied = false
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .foregroundStyle(Color.studioMuted)
                .help("Volta os ajustes deste efeito para o padrão")
            }

            paramGrid(basic)

            Divider()

            DisclosureGroup(isExpanded: $showAdvanced) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 12) {
                    ForEach(advanced) { spec in
                        paramRow(spec)
                    }
                    plainSliderRow(
                        "Contexto na prévia",
                        value: $marginBeats,
                        range: 1...32,
                        step: 1,
                        text: "±\(Fmt.beats(marginBeats))",
                        help: "Quantas batidas antes e depois do efeito entram na prévia (margin_beats)."
                    )
                    plainSliderRow(
                        "Volume do trecho exportado",
                        value: $exportLufs,
                        range: -24.0...(-6.0),
                        step: 0.5,
                        text: String(format: "%.1f LUFS", exportLufs),
                        help: "Loudness integrada do arquivo gerado por ⋯ › Exportar trecho com efeito."
                    )
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 12)
            } label: {
                Text("Avançado")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
            }
        }
        .padding(16)
        .studioPanel()
    }

    private func paramGrid(_ specs: [FxParam]) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 12) {
            ForEach(specs) { spec in
                paramRow(spec)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Slider sem marcas de passo (no macOS, `step:` desenha um tick por passo).
    /// O valor continua preso à grade `lowerBound + n × step`, como antes.
    private func steppedSlider(_ value: Binding<Double>, range: ClosedRange<Double>, step: Double) -> some View {
        Slider(
            value: Binding(
                get: { value.wrappedValue },
                set: { raw in
                    let n = ((raw - range.lowerBound) / step).rounded()
                    let snapped = min(range.upperBound, max(range.lowerBound, range.lowerBound + n * step))
                    let clean = (snapped * 1_000_000).rounded() / 1_000_000
                    if clean != value.wrappedValue {
                        value.wrappedValue = clean
                    }
                }
            ),
            in: range
        )
    }

    @ViewBuilder
    private func paramRow(_ spec: FxParam) -> some View {
        switch spec.control {
        case let .slider(defaultValue, range, step, format):
            GridRow {
                rowLabel(spec.title, help: spec.help)
                steppedSlider(doubleBinding(spec.key, default: defaultValue), range: range, step: step)
                    .accessibilityLabel(spec.title)
                rowValue(format(doubleValue(spec.key, default: defaultValue)))
            }

        case let .doubleChoice(defaultValue, options):
            GridRow {
                rowLabel(spec.title, help: spec.help)
                choicePicker(spec.title, selection: doubleBinding(spec.key, default: defaultValue), options: options)
                    .frame(maxWidth: .infinity, alignment: .leading)
                emptyValueCell
            }

        case let .stringChoice(defaultValue, options):
            GridRow {
                rowLabel(spec.title, help: spec.help)
                choicePicker(spec.title, selection: stringBinding(spec.key, default: defaultValue), options: options)
                    .frame(maxWidth: .infinity, alignment: .leading)
                emptyValueCell
            }

        case let .toggle(defaultValue):
            GridRow {
                rowLabel(spec.title, help: spec.help)
                Toggle(spec.title, isOn: boolBinding(spec.key, default: defaultValue))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .frame(maxWidth: .infinity, alignment: .leading)
                emptyValueCell
            }

        case .divisions:
            GridRow {
                rowLabel(spec.title, help: spec.help)
                divisionsEditor
                    .frame(maxWidth: .infinity, alignment: .leading)
                emptyValueCell
            }
        }
    }

    private func plainSliderRow(
        _ title: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double,
        text: String,
        help: String
    ) -> some View {
        GridRow {
            rowLabel(title, help: help)
            steppedSlider(value, range: range, step: step)
                .accessibilityLabel(title)
            rowValue(text)
        }
    }

    @ViewBuilder
    private func choicePicker<V: Hashable>(_ title: String, selection: Binding<V>, options: [(V, String)]) -> some View {
        if options.count <= 3 {
            Picker(title, selection: selection) {
                ForEach(options, id: \.0) { value, label in
                    Text(label).tag(value)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 380, alignment: .leading)
        } else {
            Picker(title, selection: selection) {
                ForEach(options, id: \.0) { value, label in
                    Text(label).tag(value)
                }
            }
            .labelsHidden()
            .fixedSize()
        }
    }

    @ViewBuilder
    private func rowLabel(_ title: String, help: String?) -> some View {
        let label = Text(title)
            .font(.subheadline)
            .foregroundStyle(Color.studioMuted)
            .frame(width: 190, alignment: .leading)
            .gridColumnAlignment(.leading)
        if let help {
            label.help(help)
        } else {
            label
        }
    }

    /// Célula vazia na coluna de valores: mantém as três colunas iguais em todas as linhas
    /// (células que ocupam duas colunas jogariam a sobra de largura na coluna de valores).
    private var emptyValueCell: some View {
        Color.clear
            .frame(width: 92, height: 1)
            .gridCellUnsizedAxes(.vertical)
    }

    private func rowValue(_ text: String) -> some View {
        Text(text)
            .studioNumericFont(.callout, weight: .semibold)
            .foregroundStyle(Color.studioFG)
            .frame(width: 92, alignment: .trailing)
    }

    // MARK: - Editor da sequência de repetições (`divisions`)

    private var divisionsEditor: some View {
        let divisions = currentDivisions()
        let availableDivisions: [(Double, String)] = [
            (1.0, "1"),
            (0.5, "1/2"),
            (0.25, "1/4"),
            (0.125, "1/8"),
            (0.0625, "1/16"),
            (0.03125, "1/32"),
        ]

        return HStack(spacing: 6) {
            ForEach(Array(divisions.enumerated()), id: \.offset) { idx, val in
                HStack(spacing: 5) {
                    Text(formatDivisionLabel(val))
                        .studioNumericFont(.caption, weight: .semibold)
                        .foregroundStyle(Color.studioFG)

                    if divisions.count > 1 {
                        Button {
                            var next = divisions
                            next.remove(at: idx)
                            setDivisions(next)
                        } label: {
                            Image(systemName: "xmark")
                                .font(.caption2.weight(.bold))
                                .foregroundStyle(Color.studioMuted)
                        }
                        .buttonStyle(.borderless)
                        .help("Remover esta repetição")
                        .accessibilityLabel("Remover \(formatDivisionLabel(val))")
                    }
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(
                    Capsule().fill(Color.studioAccentSoft)
                )

                if idx < divisions.count - 1 {
                    Image(systemName: "chevron.right")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(Color.studioSubtle)
                }
            }

            Menu {
                ForEach(availableDivisions, id: \.0) { val, title in
                    Button("Adicionar \(title) de batida") {
                        setDivisions(divisions + [val])
                    }
                }
            } label: {
                Image(systemName: "plus")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioAccent)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .padding(.leading, 2)
            .help("Adicionar uma repetição")
        }
    }

    // MARK: - Card 3: Prévia

    private func previewCard(track: TrackSummary, preview: FxPreviewData, meta: MusicMetadata.EffectMeta) -> some View {
        let dur = max(0.1, preview.durationSec)
        let hs = max(0, min(1, preview.fxStartSec / dur))
        let he = max(hs, min(1, preview.fxEndSec / dur))

        let wetAbs = store.api.resolveURL(preview.wetUrl)?.absoluteString ?? preview.wetUrl
        let dryAbs = store.api.resolveURL(preview.dryUrl)?.absoluteString ?? preview.dryUrl
        let wetActive = store.playingUrl == wetAbs
        let dryActive = store.playingUrl == dryAbs
        let playheadRatio: Double? = (wetActive || dryActive)
            ? max(0, min(1, store.audioEngine.currentTime / dur))
            : nil
        let stale = previewIsStale(preview)

        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                cardTitle("Prévia")

                Text("batidas \(formatBeat(preview.windowStartBeat)) a \(formatBeat(preview.windowEndBeat)) · \(String(format: "%.1f s", preview.durationSec))")
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioSubtle)

                Spacer(minLength: 8)

                if stale {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.clockwise")
                            .foregroundStyle(Color.studioWarn)
                        Text("Prévia de outros ajustes · Ouvir gera uma nova")
                            .foregroundStyle(Color.studioMuted)
                    }
                    .font(.caption)
                    .help("Esta prévia foi gerada com outro efeito, trecho ou ajustes.")
                }
            }

            HStack(spacing: 8) {
                compareButton(
                    "Com efeito",
                    isActive: wetActive,
                    help: "Toca o trecho com \(MusicMetadata.effectMeta[preview.kind]?.title ?? "o efeito")"
                ) {
                    playWet(preview: preview, track: track, meta: MusicMetadata.effectMeta[preview.kind] ?? meta)
                }

                compareButton("Original", isActive: dryActive, help: "Toca o mesmo trecho sem efeito") {
                    playDry(preview: preview, track: track)
                }

                Spacer()
            }

            if preview.melSpectrogram.isEmpty {
                Text("Visualização indisponível para este trecho.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioSubtle)
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    MelSpectrogramView(
                        matrix: preview.melSpectrogram,
                        highlightStartRatio: hs,
                        highlightEndRatio: he,
                        playheadRatio: playheadRatio,
                        height: 96
                    )
                    .help("Espectrograma Mel do trecho com efeito")

                    Text("A área destacada mostra onde o efeito atua.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }
            }
        }
        .padding(16)
        .studioPanel()
    }

    /// Botão de comparação: o ativo fica destacado; clicar no ativo pausa/retoma.
    @ViewBuilder
    private func compareButton(_ title: String, isActive: Bool, help: String, play: @escaping () -> Void) -> some View {
        let isPlaying = isActive && store.audioEngine.playing
        let tintColor: Color? = isActive ? .studioAccent : nil

        Button {
            if isActive {
                store.audioEngine.togglePlay()
            } else {
                play()
            }
        } label: {
            Label(title, systemImage: isPlaying ? "pause.fill" : "play.fill")
                .foregroundStyle(isActive ? Color.studioAccent : Color.studioFG)
        }
        .buttonStyle(.bordered)
        .tint(tintColor)
        .help(help)
        .accessibilityAddTraits(isActive ? .isSelected : [])
    }

    // MARK: - Helpers visuais

    private func cardTitle(_ title: String) -> some View {
        Text(title)
            .font(.headline)
            .foregroundStyle(Color.studioFG)
    }

    private func maxStartBeat(for track: TrackSummary) -> Double {
        Double(max(8, track.beatsCount - 4))
    }

    // MARK: - Bindings de parâmetros
    //
    // `params` começa com `meta.defaults`. Um binding só grava a chave quando a pessoa mexe
    // no controle; o default de cada controle é só o valor exibido quando a chave não existe.

    private func doubleValue(_ key: String, default defaultValue: Double) -> Double {
        if let v = params[key]?.doubleValue { return v }
        return defaultValue
    }

    private func doubleBinding(_ key: String, default defaultValue: Double) -> Binding<Double> {
        Binding(
            get: { doubleValue(key, default: defaultValue) },
            set: { next in
                params[key] = .double(next)
                applied = false
            }
        )
    }

    private func stringBinding(_ key: String, default defaultValue: String) -> Binding<String> {
        Binding(
            get: { params[key]?.stringValue ?? defaultValue },
            set: { next in
                params[key] = .string(next)
                applied = false
            }
        )
    }

    private func boolBinding(_ key: String, default defaultValue: Bool) -> Binding<Bool> {
        Binding(
            get: { params[key]?.boolValue ?? defaultValue },
            set: { next in
                params[key] = .bool(next)
                applied = false
            }
        )
    }

    private func currentDivisions() -> [Double] {
        if let arr = params["divisions"]?.arrayValue {
            let nums = arr.compactMap(\.doubleValue)
            if !nums.isEmpty { return nums }
        }
        return [0.5, 0.25, 0.125]
    }

    private func setDivisions(_ values: [Double]) {
        params["divisions"] = .array(values.map { .double($0) })
        applied = false
    }

    private func formatDivisionLabel(_ value: Double) -> String {
        if abs(value - 1.0) < 1e-4 { return "1" }
        if abs(value - 0.5) < 1e-4 { return "1/2" }
        if abs(value - 0.25) < 1e-4 { return "1/4" }
        if abs(value - 0.125) < 1e-4 { return "1/8" }
        if abs(value - 0.0625) < 1e-4 { return "1/16" }
        if abs(value - 0.03125) < 1e-4 { return "1/32" }
        return String(format: "%.3g", value)
    }

    private func formatBeat(_ beat: Double) -> String {
        if abs(beat.rounded() - beat) < 0.01 {
            return "\(Int(beat.rounded()))"
        }
        return String(format: "%.1f", beat)
    }

    // MARK: - Ciclo de Vida & Ações

    private func initializeIfNeeded() {
        if params.isEmpty {
            params = MusicMetadata.effectMeta[kind]?.defaults ?? [:]
        }
        if let track = activeTrack {
            resetBeatPosition(for: track)
        }
    }

    private func handleTrackChanged(trackId: String?) {
        guard let track = store.tracks.first(where: { $0.trackId == trackId }) ?? activeTrack else { return }
        resetBeatPosition(for: track)
        localPreview = nil
        localPreviewRequest = nil
        applied = false
        Task {
            _ = await store.loadWaveform(track.trackId)
        }
    }

    private func resetBeatPosition(for track: TrackSummary) {
        if let drop = track.drop, drop >= 4 {
            atBeat = Double(max(0, Double(drop) - durationBeats))
        } else {
            atBeat = Double(min(16, max(0, track.beatsCount - 8)))
        }
    }

    private func selectKind(_ next: EffectKind) {
        kind = next
        params = MusicMetadata.effectMeta[next]?.defaults ?? [:]
        applied = false
    }

    /// Ouvir: se a prévia já corresponde aos ajustes atuais, só toca; senão renderiza uma nova.
    private func listen(track: TrackSummary, meta: MusicMetadata.EffectMeta) async {
        if previewIsCurrent, let preview = localPreview {
            playWet(preview: preview, track: track, meta: meta)
            return
        }
        await runPreview(track: track, meta: meta)
    }

    private func runPreview(track: TrackSummary, meta: MusicMetadata.EffectMeta) async {
        rendering = true
        defer { rendering = false }

        let snapshot = currentRequest
        let payload = FxPreviewRequestPayload(
            trackId: track.trackId,
            kind: kind,
            atBeat: atBeat,
            durationBeats: durationBeats,
            params: params,
            marginBeats: marginBeats
        )
        if let res = await store.fxPreviewAction(payload) {
            localPreview = res
            localPreviewRequest = snapshot
            playWet(preview: res, track: track, meta: meta)
        }
    }

    private func playWet(preview: FxPreviewData, track: TrackSummary, meta: MusicMetadata.EffectMeta) {
        let startBeat = preview.atBeat
        let endBeat = preview.atBeat + preview.durationBeats
        store.playSource(
            AudioSourceMeta(
                id: "fx-wet-\(preview.wetUrl)",
                title: "\(track.name) · \(meta.title)",
                subtitle: "Efeito da batida \(formatBeat(startBeat)) à \(formatBeat(endBeat))",
                url: preview.wetUrl,
                badge: "Com efeito",
                accent: .violet,
                highlightStart: preview.fxStartSec,
                highlightEnd: preview.fxEndSec,
                bpm: track.bpm,
                musicalKey: track.key,
                deckLabel: "COM EFEITO"
            ),
            startSec: 0
        )
    }

    private func playDry(preview: FxPreviewData, track: TrackSummary) {
        store.playSource(
            AudioSourceMeta(
                id: "fx-dry-\(preview.dryUrl)",
                title: "\(preview.trackName) · original",
                subtitle: "Mesmo trecho, sem efeito",
                url: preview.dryUrl,
                badge: "Original",
                accent: .cyan,
                highlightStart: preview.fxStartSec,
                highlightEnd: preview.fxEndSec,
                bpm: track.bpm,
                musicalKey: track.key,
                deckLabel: "ORIGINAL"
            ),
            startSec: 0
        )
    }

    private func applyToPlan(track: TrackSummary, meta: MusicMetadata.EffectMeta) async {
        applying = true
        defer { applying = false }

        let payload = FxApplyRequestPayload(
            trackId: track.trackId,
            kind: kind,
            atBeat: atBeat,
            durationBeats: durationBeats,
            params: params
        )
        let ok = await store.fxApplyToPlan(payload)
        if ok {
            applied = true
            store.pushToast("\(meta.title) adicionado ao mix")
        }
    }

    private func exportFxTrack(track: TrackSummary) async {
        guard let dest = await NativeDialogs.saveAudioDialog(defaultName: "\(track.name)_\(kind.rawValue).wav") else {
            return
        }
        exporting = true
        defer { exporting = false }

        let payload = FxExportRequestPayload(
            trackId: track.trackId,
            kind: kind,
            atBeat: atBeat,
            durationBeats: durationBeats,
            params: params,
            outputPath: dest,
            lufs: exportLufs
        )
        _ = await store.fxExport(payload)
    }

    // MARK: - Conversão Beat <-> Segundos

    private func beatToSec(_ beat: Double, wf: TrackWaveformData, fallbackBpm: Double) -> Double {
        guard !wf.beats.isEmpty else {
            return (beat * 60.0) / max(1.0, fallbackBpm)
        }
        let clamped = max(0, min(Double(wf.beats.count - 1), beat))
        let lo = Int(floor(clamped))
        let hi = min(wf.beats.count - 1, lo + 1)
        let frac = clamped - Double(lo)
        return wf.beats[lo] * (1.0 - frac) + wf.beats[hi] * frac
    }

    private func secToNearestBeat(_ sec: Double, wf: TrackWaveformData, fallbackBpm: Double) -> Int {
        guard !wf.beats.isEmpty else {
            return max(0, Int(((sec * max(1.0, fallbackBpm)) / 60.0).rounded()))
        }
        var best = 0
        var bestDist = Double.infinity
        for (i, beatSec) in wf.beats.enumerated() {
            let d = abs(beatSec - sec)
            if d < bestDist {
                bestDist = d
                best = i
            }
        }
        return best
    }
}

// MARK: - Catálogo de efeitos (grupos, ícones e ajustes)

private struct FxRequestSnapshot: Equatable {
    var trackId: String?
    var kind: EffectKind
    var atBeat: Double
    var durationBeats: Double
    var params: [String: AnyCodable]
    var marginBeats: Double
}

private struct EffectGroup: Identifiable {
    let title: String
    let kinds: [EffectKind]
    var id: String { title }
}

/// Um ajuste de efeito. `key`, `default`, `range`, `step` e as tags das opções fazem parte do
/// contrato com o backend (`params` do efeito): mudar qualquer um deles muda o áudio renderizado.
private struct FxParam: Identifiable {
    enum Control {
        case slider(default: Double, range: ClosedRange<Double>, step: Double, format: (Double) -> String)
        case doubleChoice(default: Double, options: [(Double, String)])
        case stringChoice(default: String, options: [(String, String)])
        case toggle(default: Bool)
        case divisions
    }

    let key: String
    let title: String
    let control: Control
    let advanced: Bool
    let help: String?

    var id: String { key }

    static func slider(
        _ key: String,
        _ title: String,
        default defaultValue: Double,
        range: ClosedRange<Double>,
        step: Double,
        format: @escaping (Double) -> String,
        advanced: Bool = false,
        help: String? = nil
    ) -> FxParam {
        FxParam(
            key: key,
            title: title,
            control: .slider(default: defaultValue, range: range, step: step, format: format),
            advanced: advanced,
            help: help
        )
    }

    static func choice(
        _ key: String,
        _ title: String,
        default defaultValue: Double,
        options: [(Double, String)],
        advanced: Bool = false,
        help: String? = nil
    ) -> FxParam {
        FxParam(key: key, title: title, control: .doubleChoice(default: defaultValue, options: options), advanced: advanced, help: help)
    }

    static func choice(
        _ key: String,
        _ title: String,
        default defaultValue: String,
        options: [(String, String)],
        advanced: Bool = false,
        help: String? = nil
    ) -> FxParam {
        FxParam(key: key, title: title, control: .stringChoice(default: defaultValue, options: options), advanced: advanced, help: help)
    }

    static func toggle(_ key: String, _ title: String, default defaultValue: Bool, help: String? = nil) -> FxParam {
        FxParam(key: key, title: title, control: .toggle(default: defaultValue), advanced: false, help: help)
    }

    static let divisions = FxParam(
        key: "divisions",
        title: "Sequência de repetições",
        control: .divisions,
        advanced: false,
        help: "Tamanho de cada repetição, em frações de batida (divisions)."
    )
}

private enum Fmt {
    static func hz(_ v: Double) -> String { "\(Int(v.rounded())) Hz" }
    static func percent(_ v: Double) -> String { "\(Int((v * 100).rounded()))%" }
    static func decimal1(_ v: Double) -> String { String(format: "%.1f", v) }
    static func times1(_ v: Double) -> String { String(format: "%.1f×", v) }
    static func times2(_ v: Double) -> String { String(format: "%.2f×", v) }
    static func timesInt(_ v: Double) -> String { "\(Int(v.rounded()))×" }
    static func bits(_ v: Double) -> String { "\(Int(v.rounded())) bits" }

    static func beats(_ v: Double) -> String {
        if abs(v.rounded() - v) < 0.01 {
            let n = Int(v.rounded())
            return n == 1 ? "1 batida" : "\(n) batidas"
        }
        return String(format: "%.1f batidas", v)
    }
}

private extension FxLabView {
    static let groups: [EffectGroup] = [
        EffectGroup(title: "Criar tensão", kinds: [.beat_repeat, .noise_riser, .slip_roll, .bitcrush]),
        EffectGroup(title: "Encerrar um trecho", kinds: [.echo_out, .spiral_echo, .reverb_wash, .vinyl_brake, .backspin]),
        EffectGroup(title: "Dar movimento", kinds: [.filter_sweep, .flanger, .phaser, .trans_gate]),
        EffectGroup(title: "Cortar e impactar", kinds: [.eq_kill, .sub_drop]),
    ]

    static func symbol(for kind: EffectKind) -> String {
        switch kind {
        case .beat_repeat: return "repeat"
        case .noise_riser: return "chart.line.uptrend.xyaxis"
        case .slip_roll: return "repeat.1"
        case .bitcrush: return "square.grid.3x3"
        case .echo_out: return "dot.radiowaves.right"
        case .spiral_echo: return "tornado"
        case .reverb_wash: return "water.waves"
        case .vinyl_brake: return "stop.circle"
        case .backspin: return "arrow.counterclockwise"
        case .filter_sweep: return "dial.medium"
        case .flanger: return "waveform.path"
        case .phaser: return "aqi.medium"
        case .trans_gate: return "metronome"
        case .eq_kill: return "slider.vertical.3"
        case .sub_drop: return "arrow.down.to.line"
        }
    }

    /// Ajustes de cada efeito. Os básicos ficam à vista; `advanced: true` vai para "Avançado".
    static func params(for kind: EffectKind) -> [FxParam] {
        switch kind {
        case .filter_sweep:
            return [
                .choice("mode", "Tipo de filtro", default: "hp", options: [
                    ("hp", "Tira graves"),
                    ("lp", "Tira agudos"),
                    ("color", "Cor"),
                ], help: "Tira graves = passa-altas (HP) · Tira agudos = passa-baixas (LP) · Cor = filtro bipolar estilo DJM."),
                .slider("q", "Ressonância", default: 1.4, range: 0.5...4.5, step: 0.1, format: Fmt.decimal1,
                        help: "Realce na frequência de corte (Q)."),
                .slider("start_hz", "Frequência inicial", default: 80, range: 30...8000, step: 20, format: Fmt.hz, advanced: true),
                .slider("end_hz", "Frequência final", default: 4200, range: 30...12000, step: 50, format: Fmt.hz, advanced: true),
            ]

        case .echo_out:
            return [
                .choice("subdivision", "Intervalo do eco", default: 0.75, options: [
                    (0.5, "1/2 batida"),
                    (0.75, "3/4 de batida"),
                    (1.0, "1 batida"),
                    (1.5, "1 batida e meia"),
                ]),
                .slider("feedback", "Repetições", default: 0.55, range: 0.15...0.85, step: 0.02, format: Fmt.percent,
                        help: "Quanto cada eco realimenta o próximo (feedback)."),
                .slider("wet_mix", "Intensidade", default: 0.75, range: 0.2...1.0, step: 0.05, format: Fmt.percent),
                .slider("dry_fade_start", "Quando o original some", default: 0.35, range: 0.0...0.9, step: 0.05, format: Fmt.percent,
                        advanced: true, help: "Ponto do trecho em que o som original começa a sair (dry_fade_start)."),
                .slider("tail_beats", "Eco depois do trecho", default: 4, range: 0...16, step: 1, format: Fmt.beats,
                        advanced: true, help: "Cauda do eco depois do fim do trecho (tail_beats)."),
            ]

        case .beat_repeat:
            return [
                .divisions,
                .slider("hpf_start_hz", "Filtro no início", default: 160, range: 40...1200, step: 20, format: Fmt.hz,
                        advanced: true, help: "Corte de graves (HPF) no começo da repetição."),
                .slider("hpf_end_hz", "Filtro no fim", default: 2600, range: 600...6000, step: 100, format: Fmt.hz,
                        advanced: true, help: "Corte de graves (HPF) no fim da repetição."),
            ]

        case .reverb_wash:
            return [
                .slider("room_size", "Tamanho do ambiente", default: 0.85, range: 0.2...1.0, step: 0.05, format: Fmt.percent),
                .slider("wet_end", "Reverb no final", default: 0.8, range: 0.2...1.0, step: 0.05, format: Fmt.percent),
                .slider("dry_end", "Original no final", default: 0.2, range: 0.0...1.0, step: 0.05, format: Fmt.percent),
                .slider("damping", "Abafamento", default: 0.4, range: 0.0...1.0, step: 0.05, format: Fmt.percent,
                        advanced: true, help: "Quanto os agudos do reverb são amortecidos (damping)."),
                .slider("wet_start", "Reverb no início", default: 0.05, range: 0.0...0.6, step: 0.05, format: Fmt.percent,
                        advanced: true),
            ]

        case .vinyl_brake:
            return [
                .slider("curve_power", "Força da freada", default: 2.2, range: 1.0...4.5, step: 0.1, format: Fmt.decimal1,
                        help: "Curva de desaceleração (curve_power)."),
                .slider("end_fade_ratio", "Fade no final", default: 0.12, range: 0.0...0.5, step: 0.02, format: Fmt.percent,
                        advanced: true),
            ]

        case .flanger:
            return [
                .slider("period_beats", "Ciclo", default: 4, range: 1...16, step: 1, format: Fmt.beats),
                .slider("feedback", "Intensidade", default: 0.48, range: 0.0...0.8, step: 0.05, format: Fmt.percent,
                        help: "Realimentação do flanger (feedback)."),
                .slider("mix", "Mistura", default: 0.55, range: 0.1...1.0, step: 0.05, format: Fmt.percent),
            ]

        case .eq_kill:
            return [
                .choice("band", "Cortar", default: "low", options: [
                    ("low", "Graves"),
                    ("mid", "Médios"),
                    ("high", "Agudos"),
                ]),
                .slider("gain", "Quanto sobra", default: 0.0, range: 0.0...0.5, step: 0.05, format: Fmt.percent,
                        advanced: true, help: "Ganho residual da faixa cortada (gain)."),
            ]

        case .backspin:
            return [
                .slider("speed_end", "Velocidade do giro", default: 5.5, range: 2.0...9.0, step: 0.5, format: Fmt.times1,
                        help: "Velocidade final do giro reverso (speed_end)."),
                .slider("curve_power", "Aceleração", default: 2.2, range: 1.0...4.0, step: 0.1, format: Fmt.decimal1,
                        advanced: true, help: "Curva de aceleração (curve_power)."),
                .slider("end_fade_ratio", "Fade no final", default: 0.18, range: 0.05...0.5, step: 0.02, format: Fmt.percent,
                        advanced: true),
            ]

        case .trans_gate:
            return [
                .choice("subdivision", "Velocidade dos cortes", default: 0.25, options: [
                    (0.125, "1/8 de batida (rápido)"),
                    (0.25, "1/4 de batida (clássico)"),
                    (0.5, "1/2 batida"),
                    (1.0, "1 batida"),
                ]),
                .slider("depth", "Profundidade", default: 0.9, range: 0.2...1.0, step: 0.05, format: Fmt.percent),
                .slider("duty", "Tempo aberto", default: 0.45, range: 0.15...0.85, step: 0.05, format: Fmt.percent,
                        advanced: true, help: "Parte de cada pulso em que o som passa (duty cycle)."),
            ]

        case .phaser:
            return [
                .slider("period_beats", "Ciclo", default: 8, range: 2...16, step: 1, format: Fmt.beats),
                .slider("feedback", "Intensidade", default: 0.45, range: 0.0...0.8, step: 0.05, format: Fmt.percent,
                        help: "Realimentação do phaser (feedback)."),
                .slider("mix", "Mistura", default: 0.55, range: 0.15...1.0, step: 0.05, format: Fmt.percent),
                .slider("min_hz", "Frequência mínima", default: 260, range: 100...1000, step: 20, format: Fmt.hz, advanced: true),
                .slider("max_hz", "Frequência máxima", default: 3400, range: 1000...8000, step: 100, format: Fmt.hz, advanced: true),
            ]

        case .noise_riser:
            return [
                .choice("mode", "Direção", default: "up", options: [
                    ("up", "Subida (tensão)"),
                    ("down", "Descida (impacto)"),
                ]),
                .slider("level", "Volume do ruído", default: 0.28, range: 0.08...0.7, step: 0.02, format: Fmt.percent),
                .slider("start_hz", "Frequência inicial", default: 280, range: 100...6000, step: 40, format: Fmt.hz, advanced: true),
                .slider("end_hz", "Frequência final", default: 8200, range: 200...12000, step: 100, format: Fmt.hz, advanced: true),
                .slider("q", "Ressonância", default: 2.6, range: 0.5...6.0, step: 0.1, format: Fmt.decimal1,
                        advanced: true, help: "Realce do filtro do ruído (Q)."),
            ]

        case .spiral_echo:
            return [
                .choice("subdivision", "Intervalo", default: 0.5, options: [
                    (0.25, "1/4 de batida"),
                    (0.5, "1/2 batida"),
                    (0.75, "3/4 de batida"),
                    (1.0, "1 batida"),
                ]),
                .slider("pitch_ratio", "Mudança de tom", default: 1.06, range: 0.88...1.18, step: 0.01, format: Fmt.times2,
                        help: "Acima de 1× sobe o tom a cada repetição; abaixo, desce (pitch_ratio)."),
                .slider("wet_mix", "Intensidade", default: 0.72, range: 0.2...1.0, step: 0.05, format: Fmt.percent),
                .slider("feedback", "Repetições", default: 0.62, range: 0.2...0.85, step: 0.03, format: Fmt.percent,
                        advanced: true, help: "Realimentação do eco (feedback)."),
                .slider("tail_beats", "Eco depois do trecho", default: 2, range: 0...8, step: 1, format: Fmt.beats,
                        advanced: true, help: "Cauda do eco depois do fim do trecho (tail_beats)."),
            ]

        case .bitcrush:
            return [
                .slider("bits", "Resolução", default: 6, range: 2...12, step: 1, format: Fmt.bits,
                        help: "Menos bits = som mais áspero."),
                .slider("mix", "Mistura", default: 0.75, range: 0.15...1.0, step: 0.05, format: Fmt.percent),
                .toggle("ramp", "Aumentar aos poucos", default: true,
                        help: "O efeito cresce ao longo do trecho (ramp)."),
                .slider("downsample", "Redução de amostragem", default: 6, range: 1...18, step: 1, format: Fmt.timesInt,
                        advanced: true, help: "Divide a taxa de amostragem (downsample)."),
            ]

        case .slip_roll:
            return [
                .choice("loop_beats", "Tamanho do loop", default: 0.5, options: [
                    (0.125, "1/8 de batida"),
                    (0.25, "1/4 de batida"),
                    (0.5, "1/2 batida"),
                    (1.0, "1 batida"),
                ]),
                .slider("hpf_start_hz", "Filtro no início", default: 120, range: 40...1200, step: 20, format: Fmt.hz,
                        advanced: true, help: "Corte de graves (HPF) no começo do loop."),
                .slider("hpf_end_hz", "Filtro no fim", default: 1800, range: 400...6000, step: 100, format: Fmt.hz,
                        advanced: true, help: "Corte de graves (HPF) no fim do loop."),
            ]

        case .sub_drop:
            return [
                .slider("level", "Intensidade", default: 0.42, range: 0.15...0.85, step: 0.03, format: Fmt.percent),
                .slider("decay_beats", "Duração do grave", default: 2.5, range: 0.5...8.0, step: 0.5, format: Fmt.beats,
                        help: "Decaimento do sub (decay_beats)."),
                .slider("start_hz", "Frequência inicial", default: 92, range: 55...160, step: 2, format: Fmt.hz, advanced: true),
                .slider("end_hz", "Frequência final", default: 34, range: 24...55, step: 1, format: Fmt.hz, advanced: true),
            ]
        }
    }
}

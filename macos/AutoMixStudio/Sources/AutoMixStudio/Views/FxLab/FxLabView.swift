import AutoMixCore
import SwiftUI

/// Laboratório de Efeitos DJ sincronizados ao BPM:
/// seleção dos 15 `EffectKind`s, edição dinâmica de parâmetros (sliders, steppers, pickers e arrays),
/// waveform interativa para escolher `atBeat`, prévia Wet/Dry + espectrograma Mel, aplicação ao MixPlan e exportação.
public struct FxLabView: View {
    public let store: StudioStore

    @State private var kind: EffectKind = .beat_repeat
    @State private var atBeat: Double = 16
    @State private var durationBeats: Double = 4
    @State private var marginBeats: Double = 6
    @State private var params: [String: AnyCodable] = [:]
    @State private var localPreview: FxPreviewData?
    @State private var rendering: Bool = false
    @State private var applying: Bool = false
    @State private var exporting: Bool = false
    @State private var applied: Bool = false
    @State private var exportLufs: Double = -14.0

    private static let orderedKinds: [EffectKind] = [
        .beat_repeat,
        .filter_sweep,
        .echo_out,
        .reverb_wash,
        .vinyl_brake,
        .flanger,
        .eq_kill,
        .backspin,
        .trans_gate,
        .phaser,
        .noise_riser,
        .spiral_echo,
        .bitcrush,
        .slip_roll,
        .sub_drop,
    ]

    public init(store: StudioStore) {
        self.store = store
    }

    private var activeTrack: TrackSummary? {
        store.selectedTrack
    }

    private var activeWaveform: TrackWaveformData? {
        guard let activeTrack else { return nil }
        return store.waveformCache[activeTrack.trackId]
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

    // MARK: - Empty State

    private var emptyStateView: some View {
        VStack(spacing: 18) {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(Color.studioRaised)
                    .frame(width: 58, height: 58)
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(Color.studioLine, lineWidth: 1)
                    )
                Image(systemName: "wand.and.stars")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(Color.studioFX)
            }

            VStack(spacing: 6) {
                Text("Nenhuma música para aplicar efeitos")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("Adicione músicas na etapa Músicas para testar repetição de batida, filtro, eco, reverb, freio de vinil, flanger ou corte de frequência no ritmo da música.")
                    .font(.system(size: 13.5))
                    .foregroundStyle(Color.studioMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 480)
            }

            Button {
                store.setTab(.library)
            } label: {
                Label("Ir para Músicas", systemImage: "music.note.list")
            }
            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .lg))
        }
        .padding(32)
    }

    // MARK: - Conteúdo Principal

    private func mainContent(track: TrackSummary) -> some View {
        let meta = MusicMetadata.effectMeta[kind] ?? MusicMetadata.effectMeta[.beat_repeat]!
        let accentColor = Color(hex: meta.color)

        return ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                topHeaderBar(track: track)
                waveformSection(track: track, accentColor: accentColor)

                HStack(alignment: .top, spacing: 20) {
                    effectSelectorColumn
                        .frame(width: 310)

                    VStack(spacing: 16) {
                        parametersPanel(track: track, meta: meta, accentColor: accentColor)

                        if let preview = displayedPreview {
                            previewPanel(track: track, preview: preview)
                        }
                    }
                    .frame(maxWidth: .infinity)
                }
            }
            .padding(24)
            .frame(maxWidth: 1240)
            .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    // MARK: - Cabeçalho e Seletor de Faixa

    private func topHeaderBar(track: TrackSummary) -> some View {
        HStack(alignment: .bottom, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("BEAT-SYNCED FX RACK")
                    .studioMono(size: 10, weight: .bold)
                    .tracking(1.4)
                    .foregroundStyle(Color.studioFX)
                Text("Laboratório de Efeitos")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("Clique na forma de onda para escolher a batida inicial e compare Wet vs Dry direto no Player do Estúdio.")
                    .font(.system(size: 13))
                    .foregroundStyle(Color.studioMuted)
            }

            Spacer()

            HStack(spacing: 8) {
                CamelotBadgeView(musicalKey: track.key)

                Text(String(format: "%.1f BPM", track.bpm))
                    .studioMono(size: 12, weight: .medium)
                    .foregroundStyle(Color.studioMuted)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .studioWell()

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
                .frame(width: 220)

                if let drop = track.drop {
                    Button {
                        atBeat = max(0, Double(drop) - durationBeats)
                        applied = false
                    } label: {
                        Label("Antes do drop", systemImage: "flame.fill")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary))
                    .help("Posiciona o efeito para terminar exatamente no drop (batida \(drop))")
                }
            }
        }
    }

    // MARK: - Waveform Interativa

    private func waveformSection(track: TrackSummary, accentColor: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if let wf = activeWaveform {
                let startSec = beatToSec(atBeat, wf: wf, fallbackBpm: track.bpm)
                let endSec = max(startSec + 0.05, beatToSec(atBeat + durationBeats, wf: wf, fallbackBpm: track.bpm))
                let downbeatSecs = wf.downbeats.compactMap { idx in
                    wf.beats.indices.contains(idx) ? wf.beats[idx] : nil
                }
                let trackAudioUrl = store.api.trackAudioURL(trackId: track.trackId).absoluteString
                let playheadSec: Double = store.playingUrl == trackAudioUrl ? store.audioEngine.currentTime : -1

                let maxStartBeat = Double(max(8, track.beatsCount - 4))
                WaveformCanvasView(
                    waveform: wf.waveform,
                    duration: wf.duration,
                    currentTime: playheadSec,
                    beats: wf.beats,
                    downbeats: downbeatSecs,
                    sections: wf.sections,
                    dropBeat: wf.drop,
                    highlightRange: startSec...endSec,
                    height: 156,
                    onSeek: { sec in
                        let beat = secToNearestBeat(sec, wf: wf, fallbackBpm: track.bpm)
                        atBeat = min(maxStartBeat, max(0, Double(beat)))
                        applied = false
                    }
                )
            } else {
                ZStack {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.studioWell)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.studioLine, lineWidth: 1)
                        )
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                        Text("Carregando forma de onda RGB…")
                            .font(.system(size: 13))
                            .foregroundStyle(Color.studioSubtle)
                    }
                }
                .frame(height: 156)
                .task(id: track.trackId) {
                    _ = await store.loadWaveform(track.trackId)
                }
            }
        }
    }

    // MARK: - Lista dos 15 Efeitos

    private var effectSelectorColumn: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("UNIDADE DE EFEITO (15)")
                .studioMono(size: 11, weight: .bold)
                .tracking(1.0)
                .foregroundStyle(Color.studioSubtle)

            VStack(spacing: 6) {
                ForEach(Self.orderedKinds) { itemKind in
                    if let meta = MusicMetadata.effectMeta[itemKind] {
                        let isSelected = kind == itemKind
                        let fxColor = Color(hex: meta.color)

                        Button {
                            selectKind(itemKind)
                        } label: {
                            HStack(spacing: 10) {
                                RoundedRectangle(cornerRadius: 2, style: .continuous)
                                    .fill(fxColor.opacity(isSelected ? 1.0 : 0.45))
                                    .frame(width: 3)
                                    .padding(.vertical, 4)

                                VStack(alignment: .leading, spacing: 2) {
                                    Text(meta.title)
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(Color.studioFG)
                                    Text(meta.desc)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(Color.studioMuted)
                                        .lineLimit(2)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(isSelected ? fxColor.opacity(0.11) : Color.studioPanel.opacity(0.75))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(
                                        isSelected ? fxColor.opacity(0.50) : Color.studioLine,
                                        lineWidth: 1
                                    )
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    // MARK: - Painel de Parâmetros e Ações

    private func parametersPanel(track: TrackSummary, meta: MusicMetadata.EffectMeta, accentColor: Color) -> some View {
        let maxStartBeat = Double(max(8, track.beatsCount - 4))
        let endBeat = atBeat + durationBeats

        return VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 10) {
                Circle()
                    .fill(accentColor)
                    .frame(width: 10, height: 10)
                Text(meta.title)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("B\(formatBeat(atBeat)) → B\(formatBeat(endBeat)) (\(formatBeat(durationBeats))b · \(Int(track.bpm.rounded())) BPM)")
                    .studioMono(size: 12)
                    .foregroundStyle(Color.studioMuted)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .studioWell()
            }

            Divider().overlay(Color.studioLine)

            // Janela temporal: atBeat, durationBeats, marginBeats
            HStack(alignment: .top, spacing: 18) {
                VStack(alignment: .leading, spacing: 8) {
                    fieldHeader(title: "Começa na batida", value: "B\(formatBeat(atBeat))")
                    HStack(spacing: 10) {
                        Slider(
                            value: Binding(
                                get: { min(maxStartBeat, max(0, atBeat)) },
                                set: { next in
                                    atBeat = next
                                    applied = false
                                }
                            ),
                            in: 0...maxStartBeat,
                            step: 1
                        )
                        .tint(accentColor)
                        Stepper(
                            "",
                            value: Binding(
                                get: { min(maxStartBeat, max(0, atBeat)) },
                                set: { next in
                                    atBeat = next
                                    applied = false
                                }
                            ),
                            in: 0...maxStartBeat,
                            step: 1
                        )
                        .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 8) {
                    fieldHeader(title: "Duração em batidas", value: "\(formatBeat(durationBeats))b")
                    HStack(spacing: 8) {
                        Picker("Duração", selection: Binding(
                            get: { [2.0, 4.0, 8.0, 16.0].contains(durationBeats) ? durationBeats : -1.0 },
                            set: { val in
                                if val > 0 {
                                    durationBeats = val
                                    applied = false
                                }
                            }
                        )) {
                            Text("2b").tag(2.0)
                            Text("4b").tag(4.0)
                            Text("8b").tag(8.0)
                            Text("16b").tag(16.0)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()

                        Stepper("", value: $durationBeats, in: 1...64, step: 1)
                            .labelsHidden()
                            .onChange(of: durationBeats) { _, _ in applied = false }
                    }
                }
                .frame(maxWidth: .infinity)

                VStack(alignment: .leading, spacing: 8) {
                    fieldHeader(title: "Margem da prévia", value: "±\(Int(marginBeats.rounded()))b")
                    HStack(spacing: 10) {
                        Slider(value: $marginBeats, in: 1...32, step: 1)
                            .tint(accentColor)
                        Stepper("", value: $marginBeats, in: 1...32, step: 1)
                            .labelsHidden()
                    }
                }
                .frame(width: 190)
            }

            Divider().overlay(Color.studioLine)

            // Editores dinâmicos por EffectKind
            dynamicParameterEditors(accentColor: accentColor)

            Divider().overlay(Color.studioLine)

            // Ações de prévia, MixPlan e Exportação
            actionsToolbar(track: track, meta: meta)
        }
        .padding(20)
        .studioPanel()
    }

    @ViewBuilder
    private func dynamicParameterEditors(accentColor: Color) -> some View {
        switch kind {
        case .filter_sweep:
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 6) {
                    fieldHeader(title: "Tipo de filtro", value: nil)
                    Picker("Tipo de filtro", selection: stringBinding("mode", default: "hp")) {
                        Text("Corta graves (HP)").tag("hp")
                        Text("Corta agudos (LP)").tag("lp")
                        Text("Cor (DJM)").tag("color")
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
                HStack(spacing: 16) {
                    paramSlider("Frequência inicial", key: "start_hz", default: 80, range: 30...8000, step: 20, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Frequência final", key: "end_hz", default: 4200, range: 30...12000, step: 50, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Ressonância", key: "q", default: 1.4, range: 0.5...4.5, step: 0.1, tint: accentColor) {
                        String(format: "%.1f", $0)
                    }
                }
            }

        case .echo_out:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    VStack(alignment: .leading, spacing: 6) {
                        fieldHeader(title: "Intervalo do eco", value: nil)
                        Picker("Intervalo do eco", selection: doubleBinding("subdivision", default: 0.75)) {
                            Text("1/2 batida").tag(0.5)
                            Text("3/4 de batida").tag(0.75)
                            Text("1 batida").tag(1.0)
                            Text("1 batida e meia").tag(1.5)
                        }
                        .labelsHidden()
                    }
                    .frame(maxWidth: .infinity)

                    paramSlider("Repetições", key: "feedback", default: 0.55, range: 0.15...0.85, step: 0.02, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Intensidade", key: "wet_mix", default: 0.75, range: 0.2...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Início do fade seco", key: "dry_fade_start", default: 0.35, range: 0.0...0.9, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Cauda (batidas)", key: "tail_beats", default: 4, range: 0...16, step: 1, tint: accentColor) {
                        "\(Int($0.rounded()))b"
                    }
                    Spacer().frame(maxWidth: .infinity)
                }
            }

        case .beat_repeat:
            VStack(alignment: .leading, spacing: 14) {
                divisionsEditor(accentColor: accentColor)

                HStack(spacing: 16) {
                    paramSlider("Filtro no início", key: "hpf_start_hz", default: 160, range: 40...1200, step: 20, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Filtro no fim", key: "hpf_end_hz", default: 2600, range: 600...6000, step: 100, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                }
            }

        case .reverb_wash:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    paramSlider("Tamanho do ambiente", key: "room_size", default: 0.85, range: 0.2...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Efeito no final", key: "wet_end", default: 0.8, range: 0.2...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Som original no final", key: "dry_end", default: 0.2, range: 0.0...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Amortecimento", key: "damping", default: 0.4, range: 0.0...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Efeito inicial", key: "wet_start", default: 0.05, range: 0.0...0.6, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    Spacer().frame(maxWidth: .infinity)
                }
            }

        case .vinyl_brake:
            HStack(spacing: 16) {
                paramSlider("Força da freada", key: "curve_power", default: 2.2, range: 1.0...4.5, step: 0.1, tint: accentColor) {
                    String(format: "%.1f", $0)
                }
                paramSlider("Fade de saída", key: "end_fade_ratio", default: 0.12, range: 0.0...0.5, step: 0.02, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
            }

        case .flanger:
            HStack(spacing: 16) {
                paramSlider("Ciclo", key: "period_beats", default: 4, range: 1...16, step: 1, tint: accentColor) {
                    "\(Int($0.rounded())) batidas"
                }
                paramSlider("Intensidade", key: "feedback", default: 0.48, range: 0.0...0.8, step: 0.05, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
                paramSlider("Mistura", key: "mix", default: 0.55, range: 0.1...1.0, step: 0.05, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
            }

        case .eq_kill:
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    fieldHeader(title: "Cortar faixa", value: nil)
                    Picker("Faixa a cortar", selection: stringBinding("band", default: "low")) {
                        Text("Graves").tag("low")
                        Text("Médios").tag("mid")
                        Text("Agudos").tag("high")
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
                .frame(maxWidth: .infinity)

                paramSlider("Ganho residual", key: "gain", default: 0.0, range: 0.0...0.5, step: 0.05, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
            }

        case .backspin:
            HStack(spacing: 16) {
                paramSlider("Velocidade final", key: "speed_end", default: 5.5, range: 2.0...9.0, step: 0.5, tint: accentColor) {
                    String(format: "%.1f×", $0)
                }
                paramSlider("Curva de aceleração", key: "curve_power", default: 2.2, range: 1.0...4.0, step: 0.1, tint: accentColor) {
                    String(format: "%.1f", $0)
                }
                paramSlider("Fade de saída", key: "end_fade_ratio", default: 0.18, range: 0.05...0.5, step: 0.02, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
            }

        case .trans_gate:
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    fieldHeader(title: "Subdivisão rítmica", value: nil)
                    Picker("Subdivisão rítmica", selection: doubleBinding("subdivision", default: 0.25)) {
                        Text("1/8 de batida (rápido)").tag(0.125)
                        Text("1/4 de batida (clássico)").tag(0.25)
                        Text("1/2 batida").tag(0.5)
                        Text("1 batida").tag(1.0)
                    }
                    .labelsHidden()
                }
                .frame(maxWidth: .infinity)

                paramSlider("Abertura (Duty)", key: "duty", default: 0.45, range: 0.15...0.85, step: 0.05, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
                paramSlider("Profundidade", key: "depth", default: 0.9, range: 0.2...1.0, step: 0.05, tint: accentColor) {
                    "\(Int(($0 * 100).rounded()))%"
                }
            }

        case .phaser:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    paramSlider("Ciclo", key: "period_beats", default: 8, range: 2...16, step: 1, tint: accentColor) {
                        "\(Int($0.rounded())) batidas"
                    }
                    paramSlider("Feedback", key: "feedback", default: 0.45, range: 0.0...0.8, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Mistura", key: "mix", default: 0.55, range: 0.15...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Frequência mínima", key: "min_hz", default: 260, range: 100...1000, step: 20, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Frequência máxima", key: "max_hz", default: 3400, range: 1000...8000, step: 100, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    Spacer().frame(maxWidth: .infinity)
                }
            }

        case .noise_riser:
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 6) {
                    fieldHeader(title: "Direção do Riser", value: nil)
                    Picker("Direção do Riser", selection: stringBinding("mode", default: "up")) {
                        Text("Subida (Tensão)").tag("up")
                        Text("Descida (Impacto)").tag("down")
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
                HStack(spacing: 16) {
                    paramSlider("Frequência inicial", key: "start_hz", default: 280, range: 100...6000, step: 40, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Frequência final", key: "end_hz", default: 8200, range: 200...12000, step: 100, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Volume do ruído", key: "level", default: 0.28, range: 0.08...0.7, step: 0.02, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Ressonância (Q)", key: "q", default: 2.6, range: 0.5...6.0, step: 0.1, tint: accentColor) {
                        String(format: "%.1f", $0)
                    }
                    Spacer().frame(maxWidth: .infinity)
                    Spacer().frame(maxWidth: .infinity)
                }
            }

        case .spiral_echo:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    VStack(alignment: .leading, spacing: 6) {
                        fieldHeader(title: "Intervalo", value: nil)
                        Picker("Intervalo", selection: doubleBinding("subdivision", default: 0.5)) {
                            Text("1/4 de batida").tag(0.25)
                            Text("1/2 batida").tag(0.5)
                            Text("3/4 de batida").tag(0.75)
                            Text("1 batida").tag(1.0)
                        }
                        .labelsHidden()
                    }
                    .frame(maxWidth: .infinity)

                    paramSlider("Subida de tom", key: "pitch_ratio", default: 1.06, range: 0.88...1.18, step: 0.01, tint: accentColor) {
                        String(format: "%.2f×", $0)
                    }
                    paramSlider("Feedback", key: "feedback", default: 0.62, range: 0.2...0.85, step: 0.03, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Intensidade", key: "wet_mix", default: 0.72, range: 0.2...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                    paramSlider("Cauda (batidas)", key: "tail_beats", default: 2, range: 0...8, step: 1, tint: accentColor) {
                        "\(Int($0.rounded()))b"
                    }
                    Spacer().frame(maxWidth: .infinity)
                }
            }

        case .bitcrush:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    paramSlider("Resolução (Bits)", key: "bits", default: 6, range: 2...12, step: 1, tint: accentColor) {
                        "\(Int($0.rounded())) bit"
                    }
                    paramSlider("Downsample", key: "downsample", default: 6, range: 1...18, step: 1, tint: accentColor) {
                        "\(Int($0.rounded()))×"
                    }
                    paramSlider("Mistura", key: "mix", default: 0.75, range: 0.15...1.0, step: 0.05, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                Toggle("Aplicação crescente ao longo do trecho (Ramp)", isOn: boolBinding("ramp", default: true))
                    .toggleStyle(.switch)
                    .font(.system(size: 13))
                    .foregroundStyle(Color.studioFG)
            }

        case .slip_roll:
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    fieldHeader(title: "Tamanho do roll", value: nil)
                    Picker("Tamanho do roll", selection: doubleBinding("loop_beats", default: 0.5)) {
                        Text("1/8 de batida").tag(0.125)
                        Text("1/4 de batida").tag(0.25)
                        Text("1/2 batida").tag(0.5)
                        Text("1 batida").tag(1.0)
                    }
                    .labelsHidden()
                }
                .frame(maxWidth: .infinity)

                paramSlider("Filtro início", key: "hpf_start_hz", default: 120, range: 40...1200, step: 20, tint: accentColor) {
                    "\(Int($0.rounded())) Hz"
                }
                paramSlider("Filtro fim", key: "hpf_end_hz", default: 1800, range: 400...6000, step: 100, tint: accentColor) {
                    "\(Int($0.rounded())) Hz"
                }
            }

        case .sub_drop:
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 16) {
                    paramSlider("Frequência inicial", key: "start_hz", default: 92, range: 55...160, step: 2, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Sub final", key: "end_hz", default: 34, range: 24...55, step: 1, tint: accentColor) {
                        "\(Int($0.rounded())) Hz"
                    }
                    paramSlider("Intensidade", key: "level", default: 0.42, range: 0.15...0.85, step: 0.03, tint: accentColor) {
                        "\(Int(($0 * 100).rounded()))%"
                    }
                }
                HStack(spacing: 16) {
                    paramSlider("Decaimento (batidas)", key: "decay_beats", default: 2.5, range: 0.5...8.0, step: 0.5, tint: accentColor) {
                        String(format: "%.1fb", $0)
                    }
                    Spacer().frame(maxWidth: .infinity)
                    Spacer().frame(maxWidth: .infinity)
                }
            }
        }
    }

    // MARK: - Editor de Array `divisions` (Beat Repeat)

    private func divisionsEditor(accentColor: Color) -> some View {
        let divisions = currentDivisions()
        let availableDivisions: [(Double, String)] = [
            (1.0, "1"),
            (0.5, "1/2"),
            (0.25, "1/4"),
            (0.125, "1/8"),
            (0.0625, "1/16"),
            (0.03125, "1/32"),
        ]

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Sequência de subdivisões (divisions)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                Button("Padrão (1/2 → 1/4 → 1/8)") {
                    setDivisions([0.5, 0.25, 0.125])
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
            }

            HStack(spacing: 8) {
                ForEach(Array(divisions.enumerated()), id: \.offset) { idx, val in
                    HStack(spacing: 5) {
                        Text(formatDivisionLabel(val))
                            .studioMono(size: 11.5, weight: .semibold)
                            .foregroundStyle(Color.studioFG)

                        if divisions.count > 1 {
                            Button {
                                var next = divisions
                                next.remove(at: idx)
                                setDivisions(next)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundStyle(Color.studioMuted)
                            }
                            .buttonStyle(.plain)
                            .help("Remover subdivisão")
                        }
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(accentColor.opacity(0.16))
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(accentColor.opacity(0.45), lineWidth: 1)
                            )
                    )
                }

                Menu {
                    ForEach(availableDivisions, id: \.0) { val, title in
                        Button("Adicionar \(title)") {
                            setDivisions(divisions + [val])
                        }
                    }
                } label: {
                    Label("Adicionar", systemImage: "plus")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.studioAccent)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(Color.studioWell)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                                        .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                                )
                        )
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
        }
    }

    // MARK: - Barra de Ações & Exportação

    private func actionsToolbar(track: TrackSummary, meta: MusicMetadata.EffectMeta) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Button {
                    Task { await runPreview(track: track, meta: meta) }
                } label: {
                    HStack(spacing: 6) {
                        if rendering {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "play.fill")
                        }
                        Text(rendering ? "Renderizando…" : "Gerar Prévia Wet/Dry")
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .lg))
                .disabled(rendering)

                if let preview = displayedPreview {
                    Button {
                        playWet(preview: preview, track: track, meta: meta)
                    } label: {
                        Label("Ouvir WET", systemImage: "sparkles")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .lg))

                    Button {
                        playDry(preview: preview, track: track)
                    } label: {
                        Label("Ouvir DRY", systemImage: "waveform")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .lg))
                }

                Spacer()

                Button {
                    Task { await applyToPlan(track: track, meta: meta) }
                } label: {
                    Label(
                        applied ? "Aplicado ao mix" : "Aplicar ao MixPlan",
                        systemImage: applied ? "checkmark" : "plus.circle"
                    )
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary))
                .disabled(!inPlan || applying)
                .help(store.plan == nil ? "Crie o mix primeiro" : (!inPlan ? "Esta música não está no mix" : "Adiciona este efeito à faixa no mix.yaml"))

                Button {
                    Task { await exportFxTrack(track: track) }
                } label: {
                    HStack(spacing: 6) {
                        if exporting {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: "square.and.arrow.down")
                        }
                        Text("Exportar Trecho FX")
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost))
                .disabled(exporting)
            }

            // Controle de LUFS-alvo da exportação FX
            HStack(spacing: 12) {
                Text("Volume alvo na exportação:")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
                Slider(value: $exportLufs, in: -24.0...(-6.0), step: 0.5)
                    .tint(.studioAccent)
                    .frame(width: 170)
                Text(String(format: "%.1f LUFS", exportLufs))
                    .studioMono(size: 11.5, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(width: 72, alignment: .leading)
                Spacer()
            }
        }
    }

    // MARK: - Painel de Prévia + Mel Spectrogram

    private func previewPanel(track: TrackSummary, preview: FxPreviewData) -> some View {
        let dur = max(0.1, preview.durationSec)
        let hs = max(0, min(1, preview.fxStartSec / dur))
        let he = max(hs, min(1, preview.fxEndSec / dur))

        let wetAbs = store.api.resolveURL(preview.wetUrl)?.absoluteString ?? preview.wetUrl
        let dryAbs = store.api.resolveURL(preview.dryUrl)?.absoluteString ?? preview.dryUrl
        let isPlayingPreview = store.playingUrl == wetAbs || store.playingUrl == dryAbs
        let playheadRatio: Double? = isPlayingPreview
            ? max(0, min(1, store.audioEngine.currentTime / dur))
            : nil

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Espectrograma Mel da Prévia")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.studioFG)

                BadgePill(
                    MusicMetadata.effectMeta[preview.kind]?.title ?? preview.kind.rawValue,
                    color: .studioFX
                )

                Spacer()

                Text("Janela B\(formatBeat(preview.windowStartBeat))–B\(formatBeat(preview.windowEndBeat)) · \(String(format: "%.1fs", preview.durationSec))")
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioMuted)
            }

            if preview.melSpectrogram.isEmpty {
                Text("Espectrograma indisponível para este trecho.")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
                    .padding(.vertical, 12)
            } else {
                MelSpectrogramView(
                    matrix: preview.melSpectrogram,
                    highlightStartRatio: hs,
                    highlightEndRatio: he,
                    playheadRatio: playheadRatio,
                    height: 112
                )
            }
        }
        .padding(18)
        .studioPanel()
    }

    // MARK: - Controles Helpers

    private func fieldHeader(title: String, value: String?) -> some View {
        HStack {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Color.studioMuted)
            Spacer()
            if let value {
                Text(value)
                    .studioMono(size: 12, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
            }
        }
    }

    private func paramSlider(
        _ title: String,
        key: String,
        default defaultValue: Double,
        range: ClosedRange<Double>,
        step: Double,
        tint: Color,
        formatter: (Double) -> String
    ) -> some View {
        let current = doubleValue(key, default: defaultValue)
        return VStack(alignment: .leading, spacing: 6) {
            fieldHeader(title: title, value: formatter(current))
            Slider(
                value: doubleBinding(key, default: defaultValue),
                in: range,
                step: step
            )
            .tint(tint)
        }
        .frame(maxWidth: .infinity)
    }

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

    private func runPreview(track: TrackSummary, meta: MusicMetadata.EffectMeta) async {
        rendering = true
        defer { rendering = false }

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
            playWet(preview: res, track: track, meta: meta)
        }
    }

    private func playWet(preview: FxPreviewData, track: TrackSummary, meta: MusicMetadata.EffectMeta) {
        let endBeat = atBeat + durationBeats
        store.playSource(
            AudioSourceMeta(
                id: "fx-wet-\(preview.wetUrl)",
                title: "\(track.name) · \(meta.title)",
                subtitle: "Efeito da batida \(formatBeat(atBeat)) à \(formatBeat(endBeat))",
                url: preview.wetUrl,
                badge: "Com efeito",
                accent: .violet,
                highlightStart: preview.fxStartSec,
                highlightEnd: preview.fxEndSec,
                bpm: track.bpm,
                musicalKey: track.key,
                deckLabel: "FX WET"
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
                deckLabel: "FX DRY"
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

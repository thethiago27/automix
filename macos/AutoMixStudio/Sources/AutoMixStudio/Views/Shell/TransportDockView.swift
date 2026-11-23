import AutoMixCore
import SwiftUI

/// Dock DJ inferior persistente com paridade completa ao `TransportDock.tsx`:
/// Play/Pause, CUE com hold/jump, Loop, Trecho-loop, Beat Jump, Waveform interativo,
/// EQ Isolador 3 bandas + Kill, Color Filter bipolar, Pitch ±12% + Key Lock,
/// Espectro FFT de 64 bandas, VU Estéreo L/R e Volume Master.
public struct TransportDockView: View {
    @Bindable private var store: StudioStore
    @AppStorage("automix.djDockCompact") private var compact = false
    @State private var showRemaining = true
    @State private var isHoldingCue = false

    public init(store: StudioStore) {
        self.store = store
    }

    private var audio: StudioAudioEngine {
        store.audioEngine
    }

    private var hasMeta: Bool {
        audio.meta != nil
    }

    private var accentColor: Color {
        audio.meta?.accent?.swiftUIColor ?? .studioAccent
    }

    private var hasHighlight: Bool {
        audio.meta?.highlightStart != nil && audio.meta?.highlightEnd != nil
    }

    private var highlightLoopActive: Bool {
        guard hasHighlight,
              let reg = audio.loopRegion,
              let hStart = audio.meta?.highlightStart,
              let hEnd = audio.meta?.highlightEnd else {
            return false
        }
        return abs(reg.start - hStart) < 0.05 && abs(reg.end - hEnd) < 0.05
    }

    private var hasBpm: Bool {
        (audio.meta?.bpm ?? 0) > 0
    }

    private var effectiveBpm: Double? {
        guard let bpm = audio.meta?.bpm, bpm > 0 else { return nil }
        return bpm * (1.0 + audio.pitchPct / 100.0)
    }

    private var remainingSec: Double {
        max(0, audio.duration - audio.currentTime)
    }

    private var filterTag: String {
        if abs(audio.filterKnob) < 0.035 { return "FLT" }
        return audio.filterKnob < 0 ? "LPF" : "HPF"
    }

    public var body: some View {
        Group {
            if compact {
                compactDock
            } else {
                fullDock
            }
        }
        // Camada funcional: uma única superfície de vidro no contêiner. Pads, LCDs e wells
        // internos continuam sólidos para não empilhar vidro sobre vidro.
        .studioFloatingBarGlass(minimumRadius: compact ? 14 : 18)
    }

    // MARK: - Modo Compacto (60px)

    private var compactDock: some View {
        HStack(spacing: 12) {
            transportPads(compact: true)

            VStack(alignment: .leading, spacing: 2) {
                if let meta = audio.meta {
                    HStack(spacing: 6) {
                        BadgePill(meta.deckLabel ?? meta.badge ?? "DECK", color: accentColor)
                        Text(meta.title)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(Color.studioFG)
                            .lineLimit(1)
                    }
                    HStack(spacing: 8) {
                        if let effectiveBpm {
                            Text(String(format: "%.1f BPM", effectiveBpm))
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioMuted)
                        }
                        if let key = meta.musicalKey, !key.isEmpty {
                            Text(key)
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioMuted)
                        }
                        if effectiveBpm == nil {
                            Text(meta.subtitle)
                                .font(.caption)
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(1)
                        }
                    }
                } else {
                    Text("Deck pronto · escolha uma música")
                        .font(.subheadline)
                        .foregroundStyle(Color.studioMuted)
                }
            }
            .frame(width: 220, alignment: .leading)

            HStack(spacing: 8) {
                Text(MusicMetadata.formatTimePrecise(audio.currentTime))
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)
                    .frame(width: 54, alignment: .trailing)

                waveformScrubber(height: 32)

                Button {
                    showRemaining.toggle()
                } label: {
                    Text(
                        showRemaining && hasMeta
                            ? "-\(MusicMetadata.formatTimePrecise(remainingSec))"
                            : MusicMetadata.formatTimePrecise(audio.duration)
                    )
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)
                    .frame(width: 58, alignment: .leading)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help("Alternar entre tempo restante e duração total")
            }

            HStack(spacing: 8) {
                VUMeterView(left: audio.vuLeft, right: audio.vuRight, orientation: .horizontal)
                    .frame(width: 72, height: 15)
                    .padding(3)
                    .studioLCD(cornerRadius: 5)

                muteButton

                Slider(
                    value: Binding(
                        get: { audio.muted ? 0 : audio.volume },
                        set: { audio.setVolume($0) }
                    ),
                    in: 0...1
                )
                .controlSize(.small)
                .frame(width: 72)
                .tint(Color.studioAccent)

                Button {
                    compact = false
                } label: {
                    Image(systemName: "chevron.up")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Expandir Console DJ")
                .accessibilityLabel("Expandir Console DJ")
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 60)
    }

    // MARK: - Modo Completo (118px)

    private var fullDock: some View {
        HStack(spacing: 14) {
            // 1. Transporte CDJ (CUE / PLAY / SET CUE / RPT)
            transportSection
                .padding(.trailing, 12)
                .overlay(alignment: .trailing) {
                    Rectangle().fill(Color.studioLine).frame(width: 1)
                }

            // 2. Display LCD + Waveform + Beat Jump + Loop
            VStack(spacing: 6) {
                lcdTopBar
                waveformScrubber(height: 44)
                beatJumpAndLoopBar
            }
            .frame(maxWidth: .infinity)

            // 3. Channel Strip em Tempo Real: EQ 3 Bandas + Kill + Color Filter + Pitch
            HStack(spacing: 12) {
                eqAndFilterSection
                pitchTempoSection
            }
            .padding(.leading, 12)
            .overlay(alignment: .leading) {
                Rectangle().fill(Color.studioLine).frame(width: 1)
            }

            // 4. Espectro Live 64-bin + VU Estéreo + Master Volume
            masterSection
                .padding(.leading, 12)
                .overlay(alignment: .leading) {
                    Rectangle().fill(Color.studioLine).frame(width: 1)
                }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(height: 118)
    }

    // MARK: - Seção Transporte

    private var transportSection: some View {
        VStack(spacing: 6) {
            transportPads(compact: false)

            HStack(spacing: 5) {
                Button {
                    audio.setCuePoint()
                } label: {
                    Text("SET CUE")
                        .studioNumericFont(.caption2, weight: .bold)
                        .foregroundStyle(hasMeta ? Color.studioFG : Color.studioSubtle)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .modifier(AdaptiveDockPadModifier())
                }
                .buttonStyle(.plain)
                .disabled(!hasMeta)
                .help("Marcar ponto CUE na posição atual")

                Button {
                    audio.toggleLoop()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "repeat")
                            .font(.caption2.weight(.bold))
                        Text("RPT")
                            .studioNumericFont(.caption2, weight: .bold)
                    }
                    .foregroundStyle(
                        audio.loop
                            ? Color.studioAccent
                            : (hasMeta ? Color.studioFG : Color.studioSubtle)
                    )
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .modifier(
                        AdaptiveDockPadModifier(
                            activeColor: audio.loop ? .studioAccent : nil
                        )
                    )
                }
                .buttonStyle(.plain)
                .disabled(!hasMeta)
                .help(audio.loop ? "Repetir faixa: ligado" : "Repetir faixa: desligado")
            }
        }
    }

    private func transportPads(compact: Bool) -> some View {
        let cueSize: CGFloat = compact ? 32 : 42
        let playSize: CGFloat = compact ? 36 : 46

        return HStack(spacing: 8) {
            // Botão CUE (clique ou segure)
            ZStack {
                Circle()
                    .fill(Color.studioRaised)
                if isHoldingCue {
                    Circle()
                        .fill(Color.studioCue.opacity(0.18))
                }
                Circle()
                    .strokeBorder(
                        hasMeta ? Color.studioCue.opacity(isHoldingCue ? 1.0 : 0.78) : Color.studioLineStrong,
                        lineWidth: 2
                    )
                Text("CUE")
                    .studioNumericFont(.caption2, weight: .bold)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
                    .foregroundStyle(Color.studioCue)
            }
            .frame(width: cueSize, height: cueSize)
            .opacity(hasMeta ? 1.0 : 0.45)
            .contentShape(Circle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        guard hasMeta, !isHoldingCue else { return }
                        isHoldingCue = true
                        audio.cuePress()
                    }
                    .onEnded { _ in
                        guard isHoldingCue else { return }
                        isHoldingCue = false
                        audio.cueRelease()
                    }
            )
            .help("CUE (tecla C): tocando = volta ao CUE · pausado longe = marca CUE · segure no CUE para ouvir")
            .accessibilityLabel("CUE")

            // Botão Play / Pause
            Button {
                audio.togglePlay()
            } label: {
                ZStack {
                    Circle()
                        .fill(Color.studioRaised)
                    if audio.playing {
                        Circle()
                            .fill(Color.studioOK.opacity(0.18))
                    }
                    Circle()
                        .strokeBorder(
                            audio.playing ? Color.studioOK : (hasMeta ? Color.studioOK.opacity(0.50) : Color.studioLineStrong),
                            lineWidth: 2
                        )
                    Image(systemName: audio.playing ? "pause.fill" : "play.fill")
                        .font((compact ? Font.caption : Font.callout).weight(.bold))
                        .foregroundStyle(Color.studioOK)
                        .offset(x: audio.playing ? 0 : 1)
                }
                .frame(width: playSize, height: playSize)
            }
            .buttonStyle(.plain)
            .disabled(!hasMeta)
            .opacity(hasMeta ? 1.0 : 0.45)
            .help(audio.playing ? "Pausar (Espaço)" : "Tocar (Espaço)")
            .accessibilityLabel(audio.playing ? "Pausar" : "Tocar")
        }
    }

    // MARK: - LCD & Waveform

    private var lcdTopBar: some View {
        HStack(spacing: 8) {
            BadgePill(
                audio.meta?.deckLabel ?? audio.meta?.badge ?? "STANDBY",
                color: hasMeta ? accentColor : .studioMuted
            )

            if let meta = audio.meta {
                Text(meta.title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.studioFG)
                    .lineLimit(1)

                Text(meta.subtitle)
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(1)
            } else {
                Text("Deck pronto · clique em Play em qualquer música, transição ou efeito")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(1)
            }

            Spacer(minLength: 8)

            HStack(spacing: 6) {
                if let key = audio.meta?.musicalKey, !key.isEmpty {
                    if key.contains("→") {
                        BadgePill(key, color: .studioFX)
                    } else {
                        CamelotBadgeView(musicalKey: key, compact: true)
                    }
                }

                if let effectiveBpm {
                    HStack(spacing: 3) {
                        Text(String(format: "%.1f", effectiveBpm))
                            .studioNumericFont(.caption, weight: .semibold)
                            .foregroundStyle(Color.studioWellFG)
                        Text("BPM")
                            .studioNumericFont(.caption2)
                            .foregroundStyle(Color.studioWellMuted)
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .studioLCD(cornerRadius: 5)
                }

                HStack(spacing: 4) {
                    Text(MusicMetadata.formatTimePrecise(audio.currentTime))
                        .studioNumericFont(.caption, weight: .semibold)
                        .foregroundStyle(Color.studioWellFG)
                    Text("/")
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioWellMuted)
                    Button {
                        showRemaining.toggle()
                    } label: {
                        Text(
                            showRemaining && hasMeta
                                ? "-\(MusicMetadata.formatTimePrecise(remainingSec))"
                                : MusicMetadata.formatTimePrecise(audio.duration)
                        )
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioWellMuted)
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.mini)
                    .help("Clique para alternar tempo restante / duração total")
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .studioLCD(cornerRadius: 5)
            }
        }
    }

    private func waveformScrubber(height: CGFloat) -> some View {
        let highlight: ClosedRange<Double>? = {
            guard let hs = audio.meta?.highlightStart,
                  let he = audio.meta?.highlightEnd,
                  he > hs else {
                return nil
            }
            return hs...he
        }()

        let spans: [(Double, Double)] = (audio.meta?.transitionSpans ?? []).compactMap { pair in
            guard pair.count >= 2 else { return nil }
            return (pair[0], pair[1])
        }

        let loops: [(Double, Double)] = audio.loopRegion.map { [($0.start, $0.end)] } ?? []

        return WaveformCanvasView(
            waveform: audio.meta?.waveform,
            duration: audio.duration,
            currentTime: audio.currentTime,
            cueInSec: hasMeta ? audio.cuePoint : nil,
            highlightRange: highlight,
            transitionSpans: spans,
            loopRanges: loops,
            height: height,
            onSeek: hasMeta ? { sec in audio.seek(to: sec) } : nil
        )
        .overlay(alignment: .topLeading) {
            if let reg = audio.loopRegion {
                BadgePill("LOOP \(reg.label)", color: .studioWellAccent)
                    .background(Color.studioWell.opacity(0.82), in: Capsule())
                    .padding(4)
                    .allowsHitTesting(false)
            }
        }
    }

    private var beatJumpAndLoopBar: some View {
        HStack(spacing: 8) {
            HStack(spacing: 4) {
                Text("JUMP")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioMuted)

                ForEach([-8, -4, -1, 1, 4, 8], id: \.self) { delta in
                    let label = hasBpm
                        ? (delta > 0 ? "+\(delta)b" : "\(delta)b")
                        : (delta > 0 ? "+\(delta / 2)s" : "\(delta / 2)s")
                    Button {
                        audio.beatJump(Double(delta))
                    } label: {
                        Text(delta == 1 ? "+1b" : delta == -1 ? "-1b" : label)
                            .studioNumericFont(.caption2, weight: .medium)
                            .foregroundStyle(hasMeta ? Color.studioFG : Color.studioSubtle)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .modifier(AdaptiveDockPadModifier())
                    }
                    .buttonStyle(.plain)
                    .disabled(!hasMeta)
                }
            }

            Spacer(minLength: 6)

            HStack(spacing: 4) {
                Text("LOOP")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioMuted)

                if hasHighlight {
                    Button {
                        audio.toggleHighlightLoop()
                    } label: {
                        Text("TRECHO")
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(highlightLoopActive ? Color.studioFX : Color.studioFG)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .modifier(
                                AdaptiveDockPadModifier(
                                    activeColor: highlightLoopActive ? .studioFX : nil
                                )
                            )
                    }
                    .buttonStyle(.plain)
                    .help("Repetir somente a janela destacada (tecla L)")
                }

                ForEach([4.0, 8.0, 16.0], id: \.self) { beats in
                    let active = audio.loopRegion?.beats == beats
                    Button {
                        audio.setBeatLoop(beats)
                    } label: {
                        Text("\(Int(beats))")
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(
                                active
                                    ? Color.studioAccent
                                    : (hasMeta && hasBpm ? Color.studioFG : Color.studioSubtle)
                            )
                            .frame(width: 24, height: 18)
                            .modifier(
                                AdaptiveDockPadModifier(
                                    activeColor: active ? .studioAccent : nil
                                )
                            )
                    }
                    .buttonStyle(.plain)
                    .disabled(!hasMeta || !hasBpm)
                    .help(hasBpm ? "Loop de \(Int(beats)) batidas" : "Disponível quando o BPM é conhecido")
                }

                if audio.loopRegion != nil {
                    Button {
                        audio.clearLoopRegion()
                    } label: {
                        Text("EXIT")
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(Color.studioBad)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .modifier(
                                AdaptiveDockPadModifier(activeColor: .studioBad)
                            )
                    }
                    .buttonStyle(.plain)
                    .help("Sair do loop")
                }
            }
        }
    }

    // MARK: - EQ 3 Bandas + Color Filter + Pitch

    private var eqAndFilterSection: some View {
        VStack(spacing: 4) {
            HStack {
                Text("MONITOR EQ · FILTER")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioMuted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                Spacer()
                Button {
                    audio.resetMixer()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "arrow.counterclockwise")
                        Text("FLAT")
                    }
                    .studioNumericFont(.caption2, weight: .bold)
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .tint(Color.studioCue)
                .disabled(!audio.hasActiveDsp())
                .help("Zerar EQ, Color Filter e Pitch")
            }

            HStack(spacing: 8) {
                eqChannel(label: "HI", short: "H", band: .high, value: audio.eqHigh, killed: audio.killHigh, color: Color.studioAdaptiveHex("#7DD3FC"))
                eqChannel(label: "MID", short: "M", band: .mid, value: audio.eqMid, killed: audio.killMid, color: .studioAccent)
                eqChannel(label: "LOW", short: "L", band: .low, value: audio.eqLow, killed: audio.killLow, color: .studioDeckB)

                Rectangle()
                    .fill(Color.studioLine)
                    .frame(width: 1, height: 48)

                VStack(spacing: 3) {
                    RotaryKnob(
                        value: Binding(
                            get: { audio.filterKnob },
                            set: { audio.setFilterKnob($0) }
                        ),
                        range: -1...1,
                        defaultValue: 0,
                        label: "",
                        accent: audio.filterKnob < -0.035 ? .studioAccent : .studioCue,
                        size: 36,
                        valueFormatter: { v in
                            if abs(v) < 0.035 { return "FLAT" }
                            return v < 0 ? "LPF \(Int(abs(v) * 100))%" : "HPF \(Int(v * 100))%"
                        }
                    )

                    Button {
                        audio.setFilterKnob(0)
                    } label: {
                        let isFlat = abs(audio.filterKnob) < 0.035
                        let col: Color = isFlat ? .studioMuted : (audio.filterKnob < 0 ? .studioAccent : .studioCue)
                        Text(filterTag)
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(col)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .modifier(
                                AdaptiveDockPadModifier(
                                    cornerRadius: 4,
                                    activeColor: isFlat ? nil : col
                                )
                            )
                    }
                    .buttonStyle(.plain)
                    .help("Clique para zerar o Color Filter")
                }
            }
        }
        .frame(width: 204)
    }

    private func eqChannel(label: String, short: String, band: EQBand, value: Double, killed: Bool, color: Color) -> some View {
        VStack(spacing: 3) {
            RotaryKnob(
                value: Binding(
                    get: { value },
                    set: { audio.setEQ(band: band, value: $0) }
                ),
                range: -1...1,
                defaultValue: 0,
                label: "",
                accent: killed ? .studioSubtle : color,
                size: 36,
                valueFormatter: { v in
                    if killed { return "KILL" }
                    if abs(v) < 0.03 { return "0.0 dB" }
                    let db = v > 0 ? v * 6.0 : -28.0 * pow(abs(v), 1.35)
                    return String(format: "%@%.1f dB", db > 0 ? "+" : "", db)
                }
            )

            Button {
                audio.toggleKill(band: band)
            } label: {
                Text(killed ? "×\(short)" : label)
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(killed ? Color.studioBad : Color.studioMuted)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .modifier(
                        AdaptiveDockPadModifier(
                            cornerRadius: 4,
                            activeColor: killed ? .studioBad : nil
                        )
                    )
            }
            .buttonStyle(.plain)
            .help(killed ? "Religar \(label)" : "Cortar (KILL) \(label)")
        }
    }

    private var pitchTempoSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("TEMPO")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                Button {
                    audio.toggleKeyLock()
                } label: {
                    StudioToggleButtonLabel(isActive: audio.keyLock) {
                        HStack(spacing: 2) {
                            Image(systemName: audio.keyLock ? "lock.fill" : "lock.open")
                            Text("KEY")
                        }
                        .studioNumericFont(.caption2, weight: .bold)
                    }
                }
                .modifier(StudioNativeToggleModifier(isActive: audio.keyLock, tint: .studioAccent))
                .controlSize(.mini)
                .accessibilityAddTraits(audio.keyLock ? .isSelected : [])
                .help(audio.keyLock ? "Key Lock ligado (mantém o tom)" : "Key Lock desligado (modo vinil)")
            }

            Slider(
                value: Binding(
                    get: { audio.pitchPct },
                    set: { audio.setPitchPct($0) }
                ),
                in: -12...12,
                step: 0.1
            )
            .controlSize(.small)
            .tint(Color.studioAccent)

            HStack {
                Button {
                    audio.resetPitch()
                } label: {
                    Text(String(format: "%@%.1f%%", audio.pitchPct > 0 ? "+" : "", audio.pitchPct))
                        .studioNumericFont(.caption2, weight: abs(audio.pitchPct) > 0.05 ? .semibold : .regular)
                        .foregroundStyle(abs(audio.pitchPct) > 0.05 ? Color.studioAccent : Color.studioMuted)
                }
                .buttonStyle(.borderless)
                .controlSize(.mini)
                .help("Clique para voltar a 0.0%")

                Spacer()

                Text("±12%")
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioMuted)
            }
        }
        .frame(width: 104)
    }

    // MARK: - Master: Espectro 64-bandas + VU + Volume + Recolher

    private var masterSection: some View {
        HStack(spacing: 10) {
            // Live 64-bin spectrum visualizer
            Canvas { context, size in
                let bins = audio.spectrumBins
                let count = max(1, bins.count)
                let gap: CGFloat = 1
                let barW = max(1, (size.width - gap * CGFloat(count - 1)) / CGFloat(count))

                for i in 0..<bins.count {
                    let level = max(0, min(1, CGFloat(bins[i])))
                    let barH = max(2, level * (size.height - 4))
                    let x = CGFloat(i) * (barW + gap)
                    let rect = CGRect(x: x, y: size.height - barH - 2, width: barW, height: barH)
                    let frac = Double(i) / Double(max(1, count - 1))
                    let color: Color = frac < 0.33 ? .studioWellDeckB : (frac < 0.72 ? .studioWellAccent : .studioWellFX)
                    context.fill(
                        Path(roundedRect: rect, cornerRadius: 0.8),
                        with: .color(audio.playing ? color.opacity(0.45 + 0.55 * Double(level)) : Color.studioWellTrack)
                    )
                }
            }
            .frame(width: 82, height: 68)
            .padding(4)
            .studioLCD(cornerRadius: 6)
            .help("Analisador de espectro ao vivo (64 bandas)")

            // Dual Stereo VU Meter
            VStack(spacing: 3) {
                VUMeterView(left: audio.vuLeft, right: audio.vuRight, orientation: .vertical)
                    .frame(width: 16, height: 58)
                    .padding(4)
                    .studioLCD(cornerRadius: 5)
                Text("L · R")
                    .studioNumericFont(.caption2)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .foregroundStyle(Color.studioMuted)
            }

            // Master volume & collapse
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("MASTER")
                        .studioNumericFont(.caption2, weight: .semibold)
                        .foregroundStyle(Color.studioMuted)
                    Spacer()
                    Button {
                        compact = true
                    } label: {
                        Image(systemName: "chevron.down")
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                    .foregroundStyle(Color.studioMuted)
                    .help("Recolher Console DJ")
                    .accessibilityLabel("Recolher Console DJ")
                }

                Slider(
                    value: Binding(
                        get: { audio.muted ? 0 : audio.volume },
                        set: { audio.setVolume($0) }
                    ),
                    in: 0...1
                )
                .controlSize(.small)
                .tint(Color.studioAccent)

                HStack {
                    muteButton
                    Text(audio.muted ? "MUTE" : "\(Int((audio.volume * 100).rounded()))%")
                        .studioNumericFont(.caption2, weight: .medium)
                        .foregroundStyle(audio.muted ? Color.studioBad : Color.studioMuted)
                }
            }
            .frame(width: 92)
        }
    }

    private var muteButton: some View {
        Button {
            audio.toggleMute()
        } label: {
            Image(systemName: (audio.muted || audio.volume == 0) ? "speaker.slash.fill" : "speaker.wave.2.fill")
                .foregroundStyle((audio.muted || audio.volume == 0) ? Color.studioBad : Color.studioAccent)
        }
        .buttonStyle(.borderless)
        .controlSize(.small)
        .help((audio.muted || audio.volume == 0) ? "Ativar som" : "Silenciar")
        .accessibilityLabel((audio.muted || audio.volume == 0) ? "Ativar som" : "Silenciar")
    }
}

private struct AdaptiveDockPadModifier: ViewModifier {
    var cornerRadius: CGFloat = 5
    var activeColor: Color?
    var borderColor: Color = .studioLineStrong

    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        let tintAlpha = colorScheme == .dark ? 0.20 : 0.13

        content
            .background {
                shape
                    .fill(Color.studioRaised)
                    .overlay {
                        if let activeColor {
                            shape.fill(activeColor.opacity(tintAlpha))
                        }
                    }
            }
            .overlay(
                shape.strokeBorder(
                    activeColor ?? borderColor,
                    lineWidth: activeColor != nil ? 1.2 : 1
                )
            )
    }
}

private struct StudioToggleButtonLabel<Content: View>: View {
    let isActive: Bool
    let content: Content

    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlActiveState) private var controlActiveState

    init(isActive: Bool, @ViewBuilder content: () -> Content) {
        self.isActive = isActive
        self.content = content()
    }

    var body: some View {
        content
            .foregroundStyle(foregroundColor)
    }

    private var foregroundColor: Color {
        if isActive {
            if isEnabled && controlActiveState != .inactive {
                return .studioAccentFG
            }
            return isEnabled ? .primary : .secondary
        }
        return isEnabled ? .studioMuted : .studioSubtle
    }
}

private struct StudioNativeToggleModifier: ViewModifier {
    let isActive: Bool
    let tint: Color

    @ViewBuilder
    func body(content: Content) -> some View {
        if isActive {
            content
                .buttonStyle(.borderedProminent)
                .tint(tint)
        } else {
            content
                .buttonStyle(.bordered)
        }
    }
}

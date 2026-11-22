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
        .background(
            LinearGradient(
                colors: [Color(hex: "#141A26"), Color(hex: "#0C1018"), Color(hex: "#090C12")],
                startPoint: .top,
                endPoint: .bottom
            )
        )
        .overlay(alignment: .top) {
            Rectangle().fill(Color.white.opacity(0.11)).frame(height: 1)
        }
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
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(Color.studioFG)
                            .lineLimit(1)
                    }
                    HStack(spacing: 8) {
                        if let effectiveBpm {
                            Text(String(format: "%.1f BPM", effectiveBpm))
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioMuted)
                        }
                        if let key = meta.musicalKey, !key.isEmpty {
                            Text(key)
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioSubtle)
                        }
                        if effectiveBpm == nil {
                            Text(meta.subtitle)
                                .font(.system(size: 11))
                                .foregroundStyle(Color.studioSubtle)
                                .lineLimit(1)
                        }
                    }
                } else {
                    Text("Deck pronto · escolha uma música")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioSubtle)
                }
            }
            .frame(width: 220, alignment: .leading)

            HStack(spacing: 8) {
                Text(MusicMetadata.formatTimePrecise(audio.currentTime))
                    .studioMono(size: 11)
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
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioSubtle)
                    .frame(width: 58, alignment: .leading)
                }
                .buttonStyle(.plain)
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
                .frame(width: 72)
                .tint(Color.studioAccent)

                Button {
                    compact = false
                } label: {
                    Image(systemName: "chevron.up")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(Color.studioFG)
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                .help("Expandir Console DJ")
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
                        .studioMono(size: 9.5, weight: .bold)
                        .foregroundStyle(hasMeta ? Color.studioMuted : Color.studioSubtle)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .studioWell(cornerRadius: 4)
                }
                .buttonStyle(.plain)
                .disabled(!hasMeta)
                .help("Marcar ponto CUE na posição atual")

                Button {
                    audio.toggleLoop()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "repeat")
                            .font(.system(size: 8.5, weight: .bold))
                        Text("RPT")
                            .studioMono(size: 9.5, weight: .bold)
                    }
                    .foregroundStyle(audio.loop ? Color.studioAccent : Color.studioMuted)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(audio.loop ? Color.studioAccent.opacity(0.16) : Color.studioWell)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(audio.loop ? Color.studioAccent.opacity(0.55) : Color.studioLine, lineWidth: 1)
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
                    .fill(
                        RadialGradient(
                            colors: [Color(hex: "#1D2638"), Color(hex: "#111622"), Color(hex: "#0B0E17")],
                            center: .topLeading,
                            startRadius: 2,
                            endRadius: cueSize
                        )
                    )
                Circle()
                    .strokeBorder(
                        hasMeta ? Color.studioCue.opacity(isHoldingCue ? 1.0 : 0.78) : Color.white.opacity(0.15),
                        lineWidth: 2
                    )
                Text("CUE")
                    .studioMono(size: compact ? 8.5 : 10, weight: .bold)
                    .foregroundStyle(Color.studioCue)
            }
            .frame(width: cueSize, height: cueSize)
            .shadow(color: hasMeta ? Color.studioCue.opacity(isHoldingCue ? 0.55 : 0.25) : .clear, radius: 8)
            .opacity(hasMeta ? 1.0 : 0.4)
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

            // Botão Play / Pause
            Button {
                audio.togglePlay()
            } label: {
                ZStack {
                    Circle()
                        .fill(
                            RadialGradient(
                                colors: [Color(hex: "#1D2638"), Color(hex: "#111622"), Color(hex: "#0B0E17")],
                                center: .topLeading,
                                startRadius: 2,
                                endRadius: playSize
                            )
                        )
                    Circle()
                        .strokeBorder(
                            audio.playing ? Color.studioOK : (hasMeta ? Color.studioOK.opacity(0.45) : Color.white.opacity(0.15)),
                            lineWidth: 2
                        )
                    Image(systemName: audio.playing ? "pause.fill" : "play.fill")
                        .font(.system(size: compact ? 13 : 16, weight: .bold))
                        .foregroundStyle(Color.studioOK)
                        .offset(x: audio.playing ? 0 : 1)
                }
                .frame(width: playSize, height: playSize)
                .shadow(color: audio.playing ? Color.studioOK.opacity(0.50) : .clear, radius: 10)
            }
            .buttonStyle(.plain)
            .disabled(!hasMeta)
            .opacity(hasMeta ? 1.0 : 0.4)
            .help(audio.playing ? "Pausar (Espaço)" : "Tocar (Espaço)")
        }
    }

    // MARK: - LCD & Waveform

    private var lcdTopBar: some View {
        HStack(spacing: 8) {
            BadgePill(
                audio.meta?.deckLabel ?? audio.meta?.badge ?? "STANDBY",
                color: hasMeta ? accentColor : .studioSubtle
            )

            if let meta = audio.meta {
                Text(meta.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                    .lineLimit(1)

                Text(meta.subtitle)
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioSubtle)
                    .lineLimit(1)
            } else {
                Text("Deck pronto · clique em Play em qualquer música, transição ou efeito")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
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
                            .studioMono(size: 11, weight: .semibold)
                            .foregroundStyle(Color.studioFG)
                        Text("BPM")
                            .studioMono(size: 10)
                            .foregroundStyle(Color.studioSubtle)
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .studioWell(cornerRadius: 5)
                }

                HStack(spacing: 4) {
                    Text(MusicMetadata.formatTimePrecise(audio.currentTime))
                        .studioMono(size: 11, weight: .semibold)
                        .foregroundStyle(Color.studioFG)
                    Text("/")
                        .studioMono(size: 11)
                        .foregroundStyle(Color.studioSubtle)
                    Button {
                        showRemaining.toggle()
                    } label: {
                        Text(
                            showRemaining && hasMeta
                                ? "-\(MusicMetadata.formatTimePrecise(remainingSec))"
                                : MusicMetadata.formatTimePrecise(audio.duration)
                        )
                        .studioMono(size: 11)
                        .foregroundStyle(Color.studioMuted)
                    }
                    .buttonStyle(.plain)
                    .help("Clique para alternar tempo restante / duração total")
                }
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .studioWell(cornerRadius: 5)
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
                BadgePill("LOOP \(reg.label)", color: .studioAccent)
                    .padding(4)
                    .allowsHitTesting(false)
            }
        }
    }

    private var beatJumpAndLoopBar: some View {
        HStack(spacing: 8) {
            HStack(spacing: 4) {
                Text("JUMP")
                    .studioMono(size: 9, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)

                ForEach([-8, -4, -1, 1, 4, 8], id: \.self) { delta in
                    let label = hasBpm
                        ? (delta > 0 ? "+\(delta)b" : "\(delta)b")
                        : (delta > 0 ? "+\(delta / 2)s" : "\(delta / 2)s")
                    Button {
                        audio.beatJump(Double(delta))
                    } label: {
                        Text(delta == 1 ? "+1b" : delta == -1 ? "-1b" : label)
                            .studioMono(size: 9.5, weight: .medium)
                            .foregroundStyle(hasMeta ? Color.studioMuted : Color.studioSubtle)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .studioWell(cornerRadius: 4)
                    }
                    .buttonStyle(.plain)
                    .disabled(!hasMeta)
                }
            }

            Spacer(minLength: 6)

            HStack(spacing: 4) {
                Text("LOOP")
                    .studioMono(size: 9, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)

                if hasHighlight {
                    Button {
                        audio.toggleHighlightLoop()
                    } label: {
                        Text("TRECHO")
                            .studioMono(size: 9.5, weight: .bold)
                            .foregroundStyle(highlightLoopActive ? Color.studioFX : Color.studioMuted)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(highlightLoopActive ? Color.studioFX.opacity(0.20) : Color.studioWell)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(highlightLoopActive ? Color.studioFX : Color.studioLine, lineWidth: 1)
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
                            .studioMono(size: 9.5, weight: .bold)
                            .foregroundStyle(active ? Color.studioAccent : Color.studioMuted)
                            .frame(width: 24, height: 18)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(active ? Color.studioAccent.opacity(0.20) : Color.studioWell)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(active ? Color.studioAccent : Color.studioLine, lineWidth: 1)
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
                            .studioMono(size: 9.5, weight: .bold)
                            .foregroundStyle(Color.studioBad)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(Color.studioBad.opacity(0.15))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(Color.studioBad.opacity(0.45), lineWidth: 1)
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
                    .studioMono(size: 8.5, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                Button {
                    audio.resetMixer()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 8, weight: .bold))
                        Text("FLAT")
                            .studioMono(size: 8.5, weight: .bold)
                    }
                    .foregroundStyle(audio.hasActiveDsp() ? Color.studioCue : Color.studioSubtle)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .fill(audio.hasActiveDsp() ? Color.studioCue.opacity(0.18) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
                .disabled(!audio.hasActiveDsp())
                .help("Zerar EQ, Color Filter e Pitch")
            }

            HStack(spacing: 8) {
                eqChannel(label: "HI", short: "H", band: .high, value: audio.eqHigh, killed: audio.killHigh, color: Color(hex: "#7DD3FC"))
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
                        let col: Color = isFlat ? .studioSubtle : (audio.filterKnob < 0 ? .studioAccent : .studioCue)
                        Text(filterTag)
                            .studioMono(size: 8.5, weight: .bold)
                            .foregroundStyle(col)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(
                                RoundedRectangle(cornerRadius: 3, style: .continuous)
                                    .fill(isFlat ? Color.studioWell : col.opacity(0.20))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 3, style: .continuous)
                                    .strokeBorder(isFlat ? Color.studioLine : col, lineWidth: 1)
                            )
                    }
                    .buttonStyle(.plain)
                    .help("Clique para zerar o Color Filter")
                }
            }
        }
        .frame(width: 196)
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
                    .studioMono(size: 8.5, weight: .bold)
                    .foregroundStyle(killed ? Color.studioBad : Color.studioSubtle)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .fill(killed ? Color.studioBad.opacity(0.22) : Color.studioWell)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(killed ? Color.studioBad : Color.studioLine, lineWidth: 1)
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
                    .studioMono(size: 8.5, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                Button {
                    audio.toggleKeyLock()
                } label: {
                    HStack(spacing: 2) {
                        Image(systemName: "lock.fill")
                            .font(.system(size: 7.5))
                        Text("KEY")
                            .studioMono(size: 8.5, weight: .bold)
                    }
                    .foregroundStyle(audio.keyLock ? Color.studioAccent : Color.studioSubtle)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1.5)
                    .background(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .fill(audio.keyLock ? Color.studioAccent.opacity(0.16) : Color.studioWell)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(audio.keyLock ? Color.studioAccent.opacity(0.45) : Color.studioLine, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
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
            .tint(Color.studioAccent)

            HStack {
                Button {
                    audio.resetPitch()
                } label: {
                    Text(String(format: "%@%.1f%%", audio.pitchPct > 0 ? "+" : "", audio.pitchPct))
                        .studioMono(size: 10, weight: abs(audio.pitchPct) > 0.05 ? .semibold : .regular)
                        .foregroundStyle(abs(audio.pitchPct) > 0.05 ? Color.studioAccent : Color.studioMuted)
                }
                .buttonStyle(.plain)
                .help("Clique para voltar a 0.0%")

                Spacer()

                Text("±12%")
                    .studioMono(size: 8.5)
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .frame(width: 92)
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
                    let color: Color = frac < 0.33 ? .studioDeckB : (frac < 0.72 ? .studioAccent : .studioFX)
                    context.fill(
                        Path(roundedRect: rect, cornerRadius: 0.8),
                        with: .color(audio.playing ? color.opacity(0.45 + 0.55 * Double(level)) : Color.white.opacity(0.08))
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
                    .studioMono(size: 8)
                    .foregroundStyle(Color.studioSubtle)
            }

            // Master volume & collapse
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("MASTER")
                        .studioMono(size: 8.5, weight: .semibold)
                        .foregroundStyle(Color.studioSubtle)
                    Spacer()
                    Button {
                        compact = true
                    } label: {
                        Image(systemName: "chevron.down")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(Color.studioMuted)
                            .frame(width: 22, height: 18)
                    }
                    .buttonStyle(.plain)
                    .help("Recolher Console DJ")
                }

                Slider(
                    value: Binding(
                        get: { audio.muted ? 0 : audio.volume },
                        set: { audio.setVolume($0) }
                    ),
                    in: 0...1
                )
                .tint(Color.studioAccent)

                HStack {
                    muteButton
                    Text(audio.muted ? "MUTE" : "\(Int((audio.volume * 100).rounded()))%")
                        .studioMono(size: 10, weight: .medium)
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
                .font(.system(size: 12))
                .foregroundStyle((audio.muted || audio.volume == 0) ? Color.studioBad : Color.studioAccent)
        }
        .buttonStyle(.plain)
        .help((audio.muted || audio.volume == 0) ? "Ativar som" : "Silenciar")
    }
}

import AppKit
import AutoMixCore
import SwiftUI

// MARK: - Metadados Locais de Controles DJ

private struct ColorFxItem: Identifiable {
    let type: ColorFxType
    let label: String
    let hint: String
    var id: ColorFxType { type }
}

private struct BeatFxItem: Identifiable {
    let type: BeatFxType
    let label: String
    var id: BeatFxType { type }
}

private let colorFxItems: [ColorFxItem] = [
    ColorFxItem(type: .filter, label: "FILTER", hint: "LPF à esquerda · HPF à direita"),
    ColorFxItem(type: .crush, label: "CRUSH", hint: "Bitcrush lo-fi agressivo"),
    ColorFxItem(type: .jet, label: "JET", hint: "Flanger de turbina"),
    ColorFxItem(type: .noise, label: "NOISE", hint: "Ruído branco filtrado"),
]

private let beatFxItems: [BeatFxItem] = [
    BeatFxItem(type: .echo, label: "ECHO"),
    BeatFxItem(type: .reverb, label: "REVERB"),
    BeatFxItem(type: .trans_gate, label: "GATE"),
    BeatFxItem(type: .phaser, label: "PHASER"),
    BeatFxItem(type: .flanger, label: "FLANGER"),
    BeatFxItem(type: .spiral, label: "SPIRAL"),
]

private let autoLoopLengths: [Double] = [0.25, 0.5, 1, 2, 4, 8]
private let slipRollLengths: [Double] = [0.125, 0.25, 0.5, 1]
private let beatJumpSteps: [Double] = [-8, -4, -1, 1, 4, 8]
private let beatFxFractions: [Double] = [0.25, 0.5, 0.75, 1, 2, 4]

private enum CuePlanTarget {
    case cueIn
    case cueOut
}

private func formatBeatLength(_ beats: Double) -> String {
    if abs(beats - 0.125) < 0.005 { return "1/8" }
    if abs(beats - 0.25) < 0.005 { return "1/4" }
    if abs(beats - 0.5) < 0.005 { return "1/2" }
    if abs(beats - 0.75) < 0.005 { return "3/4" }
    if abs(beats.rounded() - beats) < 0.01 { return "\(Int(beats.rounded()))" }
    return String(format: "%.1f", beats)
}

private func nearestBeatIndex(for deck: DeckState, at sec: Double) -> Int {
    if !deck.beats.isEmpty {
        var bestIdx = 0
        var bestDist = Double.infinity
        for (i, bt) in deck.beats.enumerated() {
            let d = abs(bt - sec)
            if d < bestDist {
                bestDist = d
                bestIdx = i
            }
        }
        return bestIdx
    }
    return max(0, Int(((sec * max(40.0, deck.bpm)) / 60.0).rounded()))
}

private func wellHotCueColor(_ hc: HotCuePoint) -> Color {
    switch hc.color.lowercased() {
    case "#fb7185":
        return .studioWellDeckB
    case "#22d3ee", "#06b6d4":
        return .studioWellAccent
    case "#38bdf8":
        return MusicMetadata.sectionMeta[.intro]?.wellColor ?? .studioWellAccent
    case "#818cf8":
        return MusicMetadata.sectionMeta[.verse]?.wellColor ?? .studioWellFX
    case "#fbbf24", "#f97316":
        return .studioWellWarn
    case "#34d399":
        return .studioWellOK
    case "#a78bfa":
        return .studioWellFX
    case "#94a3b8":
        return .studioWellMuted
    default:
        return .studioWellAccent
    }
}

private func rgbWaveformBarColor(low: Double, mid: Double, high: Double, alpha: Double) -> Color {
    let sum = low + mid + high + 1e-4
    let wl = low / sum
    let wm = mid / sum
    let wh = high / sum

    let r = min(1.0, (wl * 255.0 + wm * 34.0 + wh * 210.0) / 255.0)
    let g = min(1.0, (wl * 110.0 + wm * 225.0 + wh * 225.0) / 255.0)
    let b = min(1.0, (wl * 95.0 + wm * 238.0 + wh * 255.0) / 255.0)
    return Color(.sRGB, red: r, green: g, blue: b, opacity: alpha)
}

private struct ProminentAccentLabel: View {
    let title: String
    let systemImage: String

    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlActiveState) private var controlActiveState

    var body: some View {
        if isEnabled && controlActiveState != .inactive {
            Label(title, systemImage: systemImage)
                .foregroundStyle(Color.studioAccentFG)
        } else {
            Label(title, systemImage: systemImage)
        }
    }
}

// MARK: - Estilo Tátil de Precisão para Pads de Hardware

private struct ConsolePadButtonStyle: ButtonStyle {
    var active: Bool = false
    var accent: Color = .studioAccent
    var solidWhenActive: Bool = false
    var cornerRadius: CGFloat = 6
    var restingOnCard: Bool = true
    var activeBorderOpacity: Double = 0.88
    var restingBorderColor: Color?

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        let dark = colorScheme == .dark
        let restingFill = restingOnCard ? Color.studioPanel : Color.studioRaised
        let activeFill: Color = solidWhenActive
            ? accent
            : accent.opacity(dark ? 0.22 : 0.14)
        let fill = active
            ? activeFill
            : (configuration.isPressed ? Color.studioHover : restingFill)
        let border: Color = active
            ? accent.opacity(activeBorderOpacity)
            : (restingBorderColor ?? Color.studioLine)
        let fg: Color = {
            if active && solidWhenActive {
                return .studioPanel
            }
            return active ? accent : .studioFG
        }()

        configuration.label
            .foregroundStyle(fg)
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(fill)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(border, lineWidth: active ? 1.25 : 1)
            )
            .opacity(isEnabled ? 1.0 : 0.42)
            .scaleEffect(configuration.isPressed && isEnabled ? 0.97 : 1.0)
            .animation(.easeOut(duration: 0.1), value: configuration.isPressed)
    }
}

// MARK: - DjConsoleView

/// Console DJ Dual-Deck em tempo real (estilo CDJ-3000 + DJM-A9) integrado ao `DJConsoleEngine` e `StudioStore`.
public struct DjConsoleView: View {
    public let store: StudioStore
    public let console: DJConsoleEngine

    @State private var loadedTransitionIdx: Int = 0
    @State private var zoomWindowSec: Double = 10.0

    public init(store: StudioStore, console: DJConsoleEngine) {
        self.store = store
        self.console = console
    }

    public var body: some View {
        Group {
            if store.tracks.isEmpty {
                emptyLibraryState
            } else {
                consoleContent
            }
        }
        .background(Color.studioBase)
        .task(id: store.tracks.count) {
            await autoLoadInitialTracksIfNeeded()
        }
        .onChange(of: store.plan?.transitions.count ?? 0) { _, count in
            if count > 0 && loadedTransitionIdx >= count {
                loadedTransitionIdx = max(0, count - 1)
            }
        }
    }

    private var emptyLibraryState: some View {
        ContentUnavailableView {
            Label("Mesa de DJ aguardando músicas", systemImage: "opticaldisc")
        } description: {
            Text("Adicione músicas na aba Músicas para carregar nos Decks A e B, mixar ao vivo com crossfader, loops, slip roll, isolador EQ e efeitos sincronizados ao BPM.")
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

    private var consoleContent: some View {
        GeometryReader { geo in
            ScrollView(.vertical) {
                VStack(spacing: 12) {
                    topConsoleBar

                    DualDeckWaveformsBay(
                        console: console,
                        zoomWindowSec: $zoomWindowSec
                    )

                    if geo.size.width >= 1040 {
                        HStack(alignment: .top, spacing: 12) {
                            deckUnit(for: .A)
                            MixerCenterView(console: console)
                                .frame(width: 344)
                            deckUnit(for: .B)
                        }
                    } else {
                        VStack(spacing: 12) {
                            HStack(alignment: .top, spacing: 12) {
                                deckUnit(for: .A)
                                deckUnit(for: .B)
                            }

                            MixerCenterView(console: console)
                                .frame(maxWidth: 420)
                        }
                    }
                }
                .padding(14)
                .frame(maxWidth: 1640)
                .frame(maxWidth: .infinity)
            }
            .studioScrollEdgeEffect()
        }
    }

    private func deckUnit(for id: DeckId) -> some View {
        let deck = id == .A ? console.deckA : console.deckB
        let otherDeck = id == .A ? console.deckB : console.deckA
        let vu = id == .A ? console.vuA : console.vuB
        return DeckUnitView(
            deck: deck,
            otherDeck: otherDeck,
            vuLevel: max(vu.0, vu.1),
            isMaster: console.state.masterDeck == id,
            tracks: store.tracks,
            inPlan: isTrackInPlan(deck.trackId),
            console: console,
            onSelectTrack: { track in
                Task { await loadDeckWithWaveform(id, track: track) }
            },
            onPushCue: { target in
                Task { await pushDeckCueToPlan(id, target: target) }
            },
            onPushLoop: {
                Task { await pushDeckLoopToPlan(id) }
            }
        )
        .frame(maxWidth: .infinity)
    }

    // MARK: - Barra Superior da Mesa DJ

    private var topConsoleBar: some View {
        let transitions = store.plan?.transitions ?? []
        let anyPlaying = console.deckA.playing || console.deckB.playing || console.deckA.trickActive != nil || console.deckB.trickActive != nil

        return HStack(spacing: 12) {
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Color.studioAccentSoft)
                    .frame(width: 34, height: 34)
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(Color.studioAccent.opacity(0.32), lineWidth: 1)
                    )
                    .overlay {
                        Image(systemName: "slider.vertical.3")
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(Color.studioAccent)
                    }

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text("Mesa de DJ Ao Vivo")
                            .font(.headline)
                            .foregroundStyle(Color.studioFG)

                        BadgePill("CDJ-3000 · DJM-A9", color: .studioAccent)
                    }

                    Text("Loops sem clique, Slip Roll, Hot Cues, Backspin, Isolador EQ, Color FX e Beat FX em tempo real.")
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            if !transitions.isEmpty {
                let safeIdx = max(0, min(transitions.count - 1, loadedTransitionIdx))
                HStack(spacing: 6) {
                    Button {
                        Task { await loadTransitionOntoDecks(safeIdx - 1) }
                    } label: {
                        Image(systemName: "chevron.left")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(safeIdx <= 0)
                    .help("Carregar transição anterior")

                    Picker(
                        "Transição",
                        selection: Binding(
                            get: { safeIdx },
                            set: { next in
                                loadedTransitionIdx = next
                                Task { await loadTransitionOntoDecks(next) }
                            }
                        )
                    ) {
                        ForEach(Array(transitions.enumerated()), id: \.offset) { idx, tr in
                            let styleDj = MusicMetadata.transitionStyleMeta[tr.style]?.dj ?? tr.style.rawValue
                            Text("T\(idx + 1): \(tr.fromName) → \(tr.toName) (\(styleDj))")
                                .tag(idx)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .controlSize(.small)
                    .frame(maxWidth: 250)

                    Button {
                        Task { await loadTransitionOntoDecks(safeIdx + 1) }
                    } label: {
                        Image(systemName: "chevron.right")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(safeIdx >= transitions.count - 1)
                    .help("Carregar próxima transição")

                    Button("Carregar Par") {
                        Task { await loadTransitionOntoDecks(safeIdx) }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .studioCard(cornerRadius: 8)
            }

            // Master Volume rápido
            HStack(spacing: 6) {
                Image(systemName: "speaker.wave.2.fill")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)

                Text("MST")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)

                Slider(
                    value: Binding(
                        get: { console.state.masterVolume },
                        set: { console.setMasterVolume($0) }
                    ),
                    in: 0...1
                )
                .controlSize(.small)
                .tint(Color.studioAccent)
                .frame(width: 80)

                Text("\(Int((console.state.masterVolume * 100).rounded()))%")
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(width: 36, alignment: .trailing)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .studioCard(cornerRadius: 8)

            Button {
                console.pauseAll()
            } label: {
                Label("Pausar tudo", systemImage: "stop.fill")
            }
            .buttonStyle(.bordered)
            .tint(anyPlaying ? Color.studioBad : nil)
            .controlSize(.small)
            .disabled(!anyPlaying)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .studioPanel(cornerRadius: 12)
    }

    // MARK: - Ações de Carregamento & MixPlan

    private func isTrackInPlan(_ trackId: String?) -> Bool {
        guard let trackId, let plan = store.plan else { return false }
        return plan.tracks.contains { $0.trackId == trackId }
    }

    private func autoLoadInitialTracksIfNeeded() async {
        guard !store.tracks.isEmpty else { return }
        guard console.deckA.trackId == nil && console.deckB.trackId == nil,
              !console.deckA.loading && !console.deckB.loading else {
            return
        }

        let trackMap = Dictionary(uniqueKeysWithValues: store.tracks.map { ($0.trackId, $0) })
        let firstPlan = store.plan?.tracks.first
        let secondPlan = store.plan?.tracks.dropFirst().first

        let firstTrack = firstPlan?.trackId.flatMap { trackMap[$0] } ?? store.tracks.first
        let secondTrack = secondPlan?.trackId.flatMap { trackMap[$0] } ?? store.tracks.dropFirst().first

        if let firstTrack {
            let startA = firstPlan?.cueInSec ?? 0
            await loadDeckWithWaveform(.A, track: firstTrack, startSec: startA, cueSec: startA)
        }
        if let secondTrack {
            let startB = secondPlan?.cueInSec ?? 0
            await loadDeckWithWaveform(.B, track: secondTrack, startSec: startB, cueSec: startB)
        }
    }

    private func loadDeckWithWaveform(
        _ id: DeckId,
        track: TrackSummary,
        startSec: Double = 0,
        cueSec: Double? = nil
    ) async {
        let cached = store.waveformCache[track.trackId]
        await console.loadTrack(id, track: track, waveform: cached, startSec: startSec, cueSec: cueSec)
        if cached == nil, let wf = await store.loadWaveform(track.trackId) {
            console.updateDeckWaveform(id, trackId: track.trackId, waveform: wf)
        }
    }

    private func loadTransitionOntoDecks(_ idx: Int) async {
        guard let plan = store.plan, plan.transitions.indices.contains(idx) else { return }
        let tr = plan.transitions[idx]
        let trackMap = Dictionary(uniqueKeysWithValues: store.tracks.map { ($0.trackId, $0) })
        let entryA = plan.tracks.first { $0.id == tr.fromId }
        let entryB = plan.tracks.first { $0.id == tr.toId }

        guard let trackA = entryA?.trackId.flatMap({ trackMap[$0] }),
              let trackB = entryB?.trackId.flatMap({ trackMap[$0] }) else {
            store.pushToast("Uma das músicas desta transição não está carregada na biblioteca.", kind: .err)
            return
        }

        loadedTransitionIdx = idx
        let preRollSec = max(6.0, Double(tr.beats + 8) * (60.0 / max(60.0, trackA.bpm)))
        let startA = max(0, (entryA?.cueOutSec ?? trackA.duration * 0.75) - preRollSec)
        let startB = max(0, entryB?.cueInSec ?? 0)

        console.pauseAll()
        console.setCrossfader(-1)
        console.resetDeckEQ(.A)
        console.resetDeckEQ(.B)
        console.setDeckFader(.A, value: 1)
        console.setDeckFader(.B, value: 1)
        console.setMasterDeck(.A)

        async let loadA: Void = loadDeckWithWaveform(.A, track: trackA, startSec: startA, cueSec: startA)
        async let loadB: Void = loadDeckWithWaveform(.B, track: trackB, startSec: startB, cueSec: startB)
        _ = await (loadA, loadB)

        console.syncDeckToOther(.B)
        store.pushToast("Transição \(idx + 1) carregada: \(trackA.name) → \(trackB.name) (Deck B sincronizado)")
    }

    private func pushDeckCueToPlan(_ id: DeckId, target: CuePlanTarget) async {
        guard let plan = store.plan else { return }
        let deck = id == .A ? console.deckA : console.deckB
        guard let trackId = deck.trackId,
              let planIdx = plan.tracks.firstIndex(where: { $0.trackId == trackId }) else {
            return
        }

        let entry = plan.tracks[planIdx]
        let beat = nearestBeatIndex(for: deck, at: deck.cuePoint)

        switch target {
        case .cueIn:
            let safe = max(0, min(entry.cueOut - 8, beat))
            await store.updatePlanTrack(planIdx, patch: UpdatePlanTrackPatch(cueIn: safe))
            store.pushToast("Entrada de \"\(entry.name)\" atualizada para batida B\(safe)")
        case .cueOut:
            let safe = max(entry.cueIn + 8, beat)
            await store.updatePlanTrack(planIdx, patch: UpdatePlanTrackPatch(cueOut: safe))
            store.pushToast("Saída de \"\(entry.name)\" atualizada para batida B\(safe)")
        }
    }

    private func pushDeckLoopToPlan(_ id: DeckId) async {
        guard let plan = store.plan else { return }
        let deck = id == .A ? console.deckA : console.deckB
        guard let trackId = deck.trackId,
              let loop = deck.loop,
              !loop.isSlipRoll,
              let planIdx = plan.tracks.firstIndex(where: { $0.trackId == trackId }) else {
            return
        }

        let entry = plan.tracks[planIdx]
        let startBeat = nearestBeatIndex(for: deck, at: loop.startSec)
        let lenBeats = max(1.0, loop.beats.rounded())
        var nextLoops = entry.loops
        nextLoops.append(
            LoopSpec(
                atBeat: Double(startBeat),
                lengthBeats: lenBeats,
                repeats: 2,
                mode: .repeat,
                role: .solo_hook
            )
        )

        await store.updatePlanTrack(planIdx, patch: UpdatePlanTrackPatch(loops: nextLoops))
        store.pushToast("Loop de \(Int(lenBeats))b (B\(startBeat)) salvo no roteiro de \"\(entry.name)\"")
    }
}

// MARK: - Baía Dual de Waveforms (Zoomed Beat-Grid + Overview Strip 60 FPS)

private struct DualDeckWaveformsBay: View {
    let console: DJConsoleEngine
    @Binding var zoomWindowSec: Double

    private var anyAnimating: Bool {
        console.deckA.playing || console.deckB.playing ||
        console.deckA.trickActive != nil || console.deckB.trickActive != nil
    }

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Text("Waveforms RGB · Grade de Batidas")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                HStack(spacing: 6) {
                    Text("Zoom")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(Color.studioSubtle)

                    Picker("Zoom", selection: $zoomWindowSec) {
                        Text("6s").tag(6.0)
                        Text("10s").tag(10.0)
                        Text("16s").tag(16.0)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)
                    .fixedSize()
                }
                .help("Janela de zoom das waveforms sincronizadas")
            }

            TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !anyAnimating)) { _ in
                VStack(spacing: 6) {
                    DeckWaveformRow(
                        deck: console.deckA,
                        accent: .studioAccent,
                        livePos: console.getLiveDeckPosition(.A),
                        zoomWindowSec: zoomWindowSec,
                        onSeek: { console.seekDeck(.A, to: $0) }
                    )

                    DeckWaveformRow(
                        deck: console.deckB,
                        accent: .studioDeckB,
                        livePos: console.getLiveDeckPosition(.B),
                        zoomWindowSec: zoomWindowSec,
                        onSeek: { console.seekDeck(.B, to: $0) }
                    )
                }
            }
        }
        .padding(10)
        .studioPanel(cornerRadius: 12)
    }
}

private final class ZoomDragTracker {
    var active = false
    var startPos: Double = 0
}

private struct DeckWaveformRow: View {
    let deck: DeckState
    let accent: Color
    let livePos: Double
    let zoomWindowSec: Double
    let onSeek: (Double) -> Void

    @State private var zoomDrag = ZoomDragTracker()

    var body: some View {
        HStack(spacing: 10) {
            // Identificação lateral do Deck (adaptativa Claro/Escuro)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    BadgePill("DECK \(deck.id.rawValue)", color: accent)
                    if let loop = deck.loop {
                        BadgePill(
                            "\(loop.isSlipRoll ? "ROLL" : "LOOP") \(formatBeatLength(loop.beats))b",
                            color: loop.isSlipRoll ? .studioWarn : .studioAccent
                        )
                    }
                }

                Text(deck.trackId != nil ? deck.title : "Vazio")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(deck.trackId != nil ? Color.studioFG : Color.studioSubtle)
                    .lineLimit(1)
                    .truncationMode(.tail)

                if deck.trackId != nil {
                    let effBpm = deck.bpm * (1.0 + deck.pitchPct / 100.0)
                    HStack(spacing: 6) {
                        Text(String(format: "%.1f BPM", effBpm))
                            .studioNumericFont(.caption, weight: .bold)
                            .foregroundStyle(accent)
                        Text(MusicMetadata.formatTimePrecise(livePos))
                            .studioNumericFont(.caption, weight: .medium)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
            }
            .frame(width: 164, alignment: .leading)

            // Stack de instrumentos em cavidade recuada `studioWell`
            VStack(spacing: 4) {
                zoomedScrollingCanvas
                overviewStripCanvas
            }
            .overlay {
                if deck.loading {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.small)
                            .tint(Color.studioWellAccent)
                        Text("Decodificando áudio…")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(Color.studioWellAccent)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color.studioWell.opacity(0.86))
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            }
        }
        .padding(8)
        .studioCard(cornerRadius: 8)
    }

    private var zoomedScrollingCanvas: some View {
        GeometryReader { geo in
            let w = max(1, geo.size.width)
            Canvas { context, size in
                drawZoomedWaveform(context: &context, size: size)
            }
            .frame(height: 52)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { gesture in
                        guard deck.trackId != nil, deck.duration > 0 else { return }
                        if !zoomDrag.active {
                            zoomDrag.active = true
                            zoomDrag.startPos = livePos
                        }
                        let deltaSec = -(Double(gesture.translation.width) / Double(w)) * zoomWindowSec
                        onSeek(max(0, min(deck.duration, zoomDrag.startPos + deltaSec)))
                    }
                    .onEnded { _ in
                        zoomDrag.active = false
                    }
            )
        }
        .frame(height: 52)
    }

    private var overviewStripCanvas: some View {
        GeometryReader { geo in
            let w = max(1, geo.size.width)
            Canvas { context, size in
                drawOverviewStrip(context: &context, size: size)
            }
            .frame(height: 26)
            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        guard deck.trackId != nil, deck.duration > 0 else { return }
                        let ratio = max(0, min(1, Double(gesture.location.x / w)))
                        onSeek(ratio * deck.duration)
                    }
            )
        }
        .frame(height: 26)
    }

    private func beatSec(_ beatIdx: Int) -> Double {
        if !deck.beats.isEmpty {
            let clamped = max(0, min(deck.beats.count - 1, beatIdx))
            return deck.beats[clamped]
        }
        return (Double(beatIdx) * 60.0) / max(40.0, deck.bpm)
    }

    private func drawZoomedWaveform(context: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        guard w > 0, h > 0 else { return }

        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

        let midY = h / 2.0 + 1.0
        var centerAxis = Path()
        centerAxis.move(to: CGPoint(x: 0, y: midY))
        centerAxis.addLine(to: CGPoint(x: w, y: midY))
        context.stroke(centerAxis, with: .color(.studioWellLine), lineWidth: 1)

        guard deck.trackId != nil, deck.duration > 0 else {
            var centerLine = Path()
            centerLine.move(to: CGPoint(x: w / 2, y: 0))
            centerLine.addLine(to: CGPoint(x: w / 2, y: h))
            context.stroke(centerLine, with: .color(Color.studioWellMuted.opacity(0.45)), lineWidth: 1.5)
            return
        }

        let halfWin = zoomWindowSec * 0.5
        let winStart = livePos - halfWin
        let winEnd = livePos + halfWin
        let dur = max(0.1, deck.duration)

        func secToX(_ sec: Double) -> CGFloat {
            CGFloat((sec - winStart) / zoomWindowSec) * w
        }

        // 1. Seções estruturais na janela visível
        for sec in deck.sections {
            let s0 = beatSec(sec.startBeat)
            let s1 = beatSec(sec.endBeat)
            guard s1 >= winStart && s0 <= winEnd else { continue }
            let x0 = max(0, secToX(s0))
            let x1 = min(w, secToX(s1))
            let spanW = max(1, x1 - x0)
            let meta = MusicMetadata.sectionMeta[sec.label] ?? MusicMetadata.sectionMeta[.verse]!
            let col = meta.wellColor

            context.fill(Path(CGRect(x: x0, y: 0, width: spanW, height: h)), with: .color(col.opacity(0.11)))
            context.fill(Path(CGRect(x: x0, y: 0, width: spanW, height: 2.5)), with: .color(col))
            if spanW > 42 {
                let lbl = Text(meta.label)
                    .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(col)
                context.draw(context.resolve(lbl), at: CGPoint(x: x0 + 4, y: 8), anchor: .leading)
            }
        }

        // 2. Grade de batidas + Downbeats (cada 4 batidas)
        if !deck.beats.isEmpty {
            for (idx, bSec) in deck.beats.enumerated() where bSec >= winStart - 0.1 && bSec <= winEnd + 0.1 {
                let x = secToX(bSec)
                let isDownbeat = idx % 4 == 0
                var tick = Path()
                tick.move(to: CGPoint(x: x, y: isDownbeat ? 3 : 8))
                tick.addLine(to: CGPoint(x: x, y: isDownbeat ? h : h - 5))
                context.stroke(
                    tick,
                    with: .color(isDownbeat ? Color.studioWellFG.opacity(0.28) : Color.studioWellLine.opacity(0.75)),
                    lineWidth: isDownbeat ? 1.2 : 0.75
                )
                if isDownbeat {
                    let barLabel = Text("B\(idx)")
                        .font(.system(size: 7.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color.studioWellMuted)
                    context.draw(context.resolve(barLabel), at: CGPoint(x: x + 2, y: h - 6), anchor: .leading)
                }
            }
        } else {
            let beatInterval = 60.0 / max(40.0, deck.bpm)
            let firstBeat = max(0, Int(floor(winStart / beatInterval)))
            let lastBeat = Int(ceil(winEnd / beatInterval))
            for idx in firstBeat...max(firstBeat, lastBeat) {
                let bSec = Double(idx) * beatInterval
                guard bSec <= dur else { break }
                let x = secToX(bSec)
                let isDownbeat = idx % 4 == 0
                var tick = Path()
                tick.move(to: CGPoint(x: x, y: isDownbeat ? 3 : 8))
                tick.addLine(to: CGPoint(x: x, y: isDownbeat ? h : h - 5))
                context.stroke(
                    tick,
                    with: .color(isDownbeat ? Color.studioWellFG.opacity(0.25) : Color.studioWellLine.opacity(0.65)),
                    lineWidth: isDownbeat ? 1.2 : 0.75
                )
            }
        }

        // 3. Forma de onda RGB com zoom na janela visível
        if let wf = deck.waveform, !wf.amp.isEmpty {
            let bins = wf.amp.count
            let barStep: CGFloat = 2.5
            let barW: CGFloat = 1.9
            let maxHalf = (h - 10) * 0.46
            let centerX = w * 0.5

            var x: CGFloat = 0
            while x < w {
                let t = winStart + (Double(x) / Double(w)) * zoomWindowSec
                if t >= 0 && t <= dur {
                    let exactIdx = (t / dur) * Double(bins - 1)
                    let idx0 = max(0, min(bins - 1, Int(floor(exactIdx))))
                    let idx1 = min(bins - 1, idx0 + 1)
                    let frac = exactIdx - Double(idx0)

                    let a = wf.amp[idx0] * (1 - frac) + wf.amp[idx1] * frac
                    let l = (idx0 < wf.low.count ? wf.low[idx0] : a * 0.4) * (1 - frac) +
                            (idx1 < wf.low.count ? wf.low[idx1] : a * 0.4) * frac
                    let m = (idx0 < wf.mid.count ? wf.mid[idx0] : a * 0.4) * (1 - frac) +
                            (idx1 < wf.mid.count ? wf.mid[idx1] : a * 0.4) * frac
                    let hi = (idx0 < wf.high.count ? wf.high[idx0] : a * 0.2) * (1 - frac) +
                             (idx1 < wf.high.count ? wf.high[idx1] : a * 0.2) * frac

                    let barH = max(1.2, CGFloat(a) * maxHalf)
                    let passed = x < centerX
                    let alpha = passed ? (0.45 + 0.35 * a) : (0.62 + 0.38 * a)
                    let rect = CGRect(x: x, y: midY - barH, width: barW, height: barH * 2)
                    context.fill(Path(rect), with: .color(rgbWaveformBarColor(low: l, mid: m, high: hi, alpha: alpha)))

                    if hi > 0.35 {
                        let innerH = barH * CGFloat(min(0.55, hi * 0.6))
                        context.fill(
                            Path(CGRect(x: x, y: midY - innerH, width: barW, height: innerH * 2)),
                            with: .color(Color(.sRGB, red: 0.94, green: 0.98, blue: 1.0, opacity: 0.22 + 0.35 * hi))
                        )
                    }
                }
                x += barStep
            }
        }

        // 4. Loop ativo na janela visível
        if let loop = deck.loop, loop.endSec >= winStart && loop.startSec <= winEnd {
            let lx0 = max(0, secToX(loop.startSec))
            let lx1 = min(w, secToX(loop.endSec))
            let lw = max(4, lx1 - lx0)
            let loopCol: Color = loop.isSlipRoll ? .studioWellWarn : .studioWellAccent
            let rect = CGRect(x: lx0, y: 3, width: lw, height: h - 6)
            context.fill(Path(rect), with: .color(loopCol.opacity(0.22)))
            context.stroke(Path(rect.insetBy(dx: 0.5, dy: 0.5)), with: .color(loopCol), lineWidth: 1.4)
        }

        // 5. Hot cues na janela visível
        for hc in deck.hotCues where hc.sec >= winStart && hc.sec <= winEnd {
            let hx = secToX(hc.sec)
            let hcColor = wellHotCueColor(hc)
            var line = Path()
            line.move(to: CGPoint(x: hx, y: 3))
            line.addLine(to: CGPoint(x: hx, y: h))
            context.stroke(line, with: .color(hcColor.opacity(0.85)), lineWidth: 1.2)

            let flagRect = CGRect(x: hx - 6, y: 2, width: 12, height: 10)
            context.fill(Path(roundedRect: flagRect, cornerRadius: 2), with: .color(hcColor))
            let letter = Text(String(UnicodeScalar(65 + (hc.index % 26)) ?? "A"))
                .font(.system(size: 7, weight: .bold, design: .monospaced))
                .foregroundStyle(Color.studioWell)
            context.draw(context.resolve(letter), at: CGPoint(x: flagRect.midX, y: flagRect.midY), anchor: .center)
        }

        // 6. Drop e CUE principal
        if let drop = deck.drop {
            let dSec = beatSec(drop)
            if dSec >= winStart && dSec <= winEnd {
                let dx = secToX(dSec)
                var dropLine = Path()
                dropLine.move(to: CGPoint(x: dx, y: 2))
                dropLine.addLine(to: CGPoint(x: dx, y: h - 2))
                context.stroke(dropLine, with: .color(.studioWellWarn), style: StrokeStyle(lineWidth: 1.4, dash: [3, 2]))
            }
        }

        if deck.cuePoint >= winStart && deck.cuePoint <= winEnd {
            let cx = secToX(deck.cuePoint)
            var tri = Path()
            tri.move(to: CGPoint(x: cx - 5, y: h))
            tri.addLine(to: CGPoint(x: cx + 5, y: h))
            tri.addLine(to: CGPoint(x: cx, y: h - 7))
            tri.closeSubpath()
            context.fill(tri, with: .color(.studioWellWarn))
        }

        // 7. Playhead central fixo com contraste nítido (sem brilho difuso)
        let centerX = w * 0.5
        var playLine = Path()
        playLine.move(to: CGPoint(x: centerX, y: 0))
        playLine.addLine(to: CGPoint(x: centerX, y: h))
        context.stroke(playLine, with: .color(Color.studioWell.opacity(0.6)), lineWidth: 3.5)
        context.stroke(playLine, with: .color(.studioWellFG), lineWidth: 1.75)

        var topCap = Path()
        topCap.move(to: CGPoint(x: centerX - 4.5, y: 0))
        topCap.addLine(to: CGPoint(x: centerX + 4.5, y: 0))
        topCap.addLine(to: CGPoint(x: centerX, y: 5.5))
        topCap.closeSubpath()
        context.fill(topCap, with: .color(.studioWellFG))
    }

    private func drawOverviewStrip(context: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        guard w > 0, h > 0 else { return }

        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

        let dur = max(0.1, deck.duration)
        func secToX(_ sec: Double) -> CGFloat {
            CGFloat(max(0, min(1, sec / dur))) * w
        }

        // Seções
        for sec in deck.sections {
            let x0 = secToX(beatSec(sec.startBeat))
            let x1 = secToX(beatSec(sec.endBeat))
            let spanW = max(1, x1 - x0)
            let meta = MusicMetadata.sectionMeta[sec.label] ?? MusicMetadata.sectionMeta[.verse]!
            let col = meta.wellColor
            context.fill(Path(CGRect(x: x0, y: 0, width: spanW, height: h)), with: .color(col.opacity(0.10)))
            context.fill(Path(CGRect(x: x0, y: 0, width: max(1, spanW - 0.5), height: 2)), with: .color(col))
        }

        let midY = h / 2.0 + 0.5
        var centerLine = Path()
        centerLine.move(to: CGPoint(x: 0, y: midY))
        centerLine.addLine(to: CGPoint(x: w, y: midY))
        context.stroke(centerLine, with: .color(.studioWellLine), lineWidth: 1)

        // Waveform RGB completa
        let playX = deck.trackId != nil ? secToX(livePos) : 0
        if let wf = deck.waveform, !wf.amp.isEmpty {
            let bins = wf.amp.count
            let stepX = w / CGFloat(bins)
            let barW = max(1.0, stepX * 0.78)
            let maxHalf = (h - 6) * 0.46

            for i in 0..<bins {
                let a = wf.amp[i]
                let l = i < wf.low.count ? wf.low[i] : a * 0.4
                let m = i < wf.mid.count ? wf.mid[i] : a * 0.4
                let hi = i < wf.high.count ? wf.high[i] : a * 0.2
                let x = CGFloat(i) * stepX
                let barH = max(1.0, CGFloat(a) * maxHalf)

                let passed = x < playX
                let alpha = passed ? (0.35 + 0.32 * a) : (0.55 + 0.42 * a)
                context.fill(
                    Path(CGRect(x: x, y: midY - barH, width: barW, height: barH * 2)),
                    with: .color(rgbWaveformBarColor(low: l, mid: m, high: hi, alpha: alpha))
                )
            }
        }

        // Loop ativo
        if let loop = deck.loop {
            let lx0 = secToX(loop.startSec)
            let lx1 = secToX(loop.endSec)
            let lw = max(4, lx1 - lx0)
            let loopCol: Color = loop.isSlipRoll ? .studioWellWarn : .studioWellAccent
            let rect = CGRect(x: lx0, y: 2, width: lw, height: h - 4)
            context.fill(Path(rect), with: .color(loopCol.opacity(0.24)))
            context.stroke(Path(rect.insetBy(dx: 0.5, dy: 0.5)), with: .color(loopCol), lineWidth: 1.2)
        }

        // Hot cues
        for hc in deck.hotCues {
            let hx = secToX(hc.sec)
            let hcColor = wellHotCueColor(hc)
            var line = Path()
            line.move(to: CGPoint(x: hx, y: 2))
            line.addLine(to: CGPoint(x: hx, y: h))
            context.stroke(line, with: .color(hcColor.opacity(0.6)), lineWidth: 1)
            context.fill(Path(CGRect(x: hx - 1.5, y: 2, width: 3, height: 3)), with: .color(hcColor))
        }

        // Cue point principal + playhead 60fps nítido
        if deck.trackId != nil {
            let cx = secToX(deck.cuePoint)
            var tri = Path()
            tri.move(to: CGPoint(x: cx - 3.5, y: h))
            tri.addLine(to: CGPoint(x: cx + 3.5, y: h))
            tri.addLine(to: CGPoint(x: cx, y: h - 5))
            tri.closeSubpath()
            context.fill(tri, with: .color(.studioWellWarn))

            var pLine = Path()
            pLine.move(to: CGPoint(x: playX, y: 0))
            pLine.addLine(to: CGPoint(x: playX, y: h))
            context.stroke(pLine, with: .color(Color.studioWell.opacity(0.55)), lineWidth: 3.2)
            context.stroke(pLine, with: .color(.studioWellFG), lineWidth: 1.75)
        }
    }
}

// MARK: - Unidade de Deck CDJ-3000 (Deck A & Deck B)

private struct DeckUnitView: View {
    let deck: DeckState
    let otherDeck: DeckState
    let vuLevel: Float
    let isMaster: Bool
    let tracks: [TrackSummary]
    let inPlan: Bool
    let console: DJConsoleEngine
    let onSelectTrack: (TrackSummary) -> Void
    let onPushCue: (CuePlanTarget) -> Void
    let onPushLoop: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var isCueHeld = false
    @State private var deleteCueMode = false

    private var accent: Color {
        deck.id == .A ? .studioAccent : .studioDeckB
    }

    private var wellAccent: Color {
        deck.id == .A ? .studioWellAccent : .studioWellDeckB
    }

    private var canPlay: Bool {
        deck.trackId != nil && !deck.loading
    }

    private var effectiveBpm: Double {
        deck.bpm > 0 ? deck.bpm * (1.0 + deck.pitchPct / 100.0) : 0
    }

    private var otherEffectiveBpm: Double {
        otherDeck.bpm * (1.0 + otherDeck.pitchPct / 100.0)
    }

    private var isSyncedWithOther: Bool {
        canPlay && otherDeck.trackId != nil && abs(effectiveBpm - otherEffectiveBpm) < 0.25
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            trackSelectorHeader
            cdjLcdDisplay
            transportPlatterPitchRow
            loopAndSlipRollPanel
            hotCuePadGrid
            performanceTricksRow

            if inPlan && canPlay {
                mixPlanSyncFooter
            }
        }
        .padding(12)
        .studioPanel(cornerRadius: 12, borderColor: .studioLine)
        .overlay(alignment: .top) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(accent.opacity(0.82))
                .frame(height: 2)
                .padding(.horizontal, 14)
        }
        .onChange(of: deck.trackId) { _, _ in
            isCueHeld = false
        }
    }

    // MARK: Topo & LCD

    private var trackSelectorHeader: some View {
        HStack(spacing: 8) {
            BadgePill("DECK \(deck.id.rawValue)", color: accent)

            if deck.trackId != nil && !deck.musicalKey.isEmpty {
                CamelotBadgeView(musicalKey: deck.musicalKey, compact: true)
            }

            Picker(
                "Selecionar música no Deck \(deck.id.rawValue)",
                selection: Binding(
                    get: { deck.trackId ?? "" },
                    set: { nextId in
                        if let found = tracks.first(where: { $0.trackId == nextId }) {
                            onSelectTrack(found)
                        }
                    }
                )
            ) {
                Text("Escolher música…").tag("")
                ForEach(tracks) { track in
                    Text("\(track.name) (\(Int(track.bpm.rounded())) BPM · \(track.key))")
                        .tag(track.trackId)
                }
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .frame(maxWidth: .infinity)
        }
    }

    private var cdjLcdDisplay: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !deck.playing)) { _ in
            let livePos = deck.trackId != nil ? console.getLiveDeckPosition(deck.id) : 0
            let remaining = max(0, deck.duration - livePos)

            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Text(MusicMetadata.formatTimePrecise(livePos))
                            .studioNumericFont(.callout, weight: .bold)
                            .foregroundStyle(Color.studioWellFG)

                        Text("−\(MusicMetadata.formatTimePrecise(remaining))")
                            .studioNumericFont(.caption, weight: .medium)
                            .foregroundStyle(Color.studioWellMuted)
                    }

                    HStack(spacing: 8) {
                        Text("CUE \(MusicMetadata.formatTimePrecise(deck.cuePoint))")
                            .studioNumericFont(.caption2, weight: .medium)
                            .foregroundStyle(Color.studioWellMuted)

                        if let drop = deck.drop {
                            HStack(spacing: 3) {
                                Image(systemName: "flame.fill")
                                    .font(.caption2)
                                Text("DROP B\(drop)")
                                    .studioNumericFont(.caption2, weight: .bold)
                            }
                            .foregroundStyle(Color.studioWellWarn)
                        }

                        if let trick = deck.trickActive {
                            Text(trick == .backspin ? "BACKSPIN" : "BRAKE")
                                .studioNumericFont(.caption2, weight: .bold)
                                .foregroundStyle(Color.studioWellWarn)
                        }
                    }
                }

                Spacer(minLength: 4)

                VStack(alignment: .trailing, spacing: 5) {
                    HStack(alignment: .firstTextBaseline, spacing: 3) {
                        Text(effectiveBpm > 0 ? String(format: "%.1f", effectiveBpm) : "---.-")
                            .studioNumericFont(.title3, weight: .bold)
                            .foregroundStyle(wellAccent)

                        Text("BPM")
                            .studioNumericFont(.caption2, weight: .semibold)
                            .foregroundStyle(Color.studioWellMuted)
                    }

                    HStack(spacing: 4) {
                        lcdStatusButton(
                            title: "MASTER",
                            active: isMaster,
                            activeColor: .studioWellWarn,
                            enabled: canPlay
                        ) {
                            console.setMasterDeck(deck.id)
                        }

                        lcdStatusButton(
                            title: "SYNC",
                            active: isSyncedWithOther,
                            activeColor: wellAccent,
                            enabled: canPlay && otherDeck.trackId != nil
                        ) {
                            console.syncDeckToOther(deck.id)
                        }
                        .help("Sincronizar BPM com Deck \(otherDeck.id.rawValue)")
                    }
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .studioLCD(cornerRadius: 8)
        }
    }

    private func lcdStatusButton(
        title: String,
        active: Bool,
        activeColor: Color,
        enabled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Text(title)
                .studioNumericFont(.caption2, weight: .bold)
                .foregroundStyle(active ? activeColor : Color.studioWellMuted)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .fill(active ? activeColor.opacity(0.22) : Color.studioWellTrack.opacity(0.65))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .strokeBorder(active ? activeColor.opacity(0.75) : Color.studioWellLine, lineWidth: 1)
                )
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .opacity(enabled ? 1.0 : 0.45)
    }

    // MARK: Centro do Deck (Transport + Jog Wheel + Pitch ±12%)

    private var transportPlatterPitchRow: some View {
        HStack(spacing: 10) {
            // Transport CUE / PLAY + Beat Jump
            VStack(spacing: 8) {
                HStack(spacing: 10) {
                    cueHoldButton
                    playPauseButton
                }

                Button {
                    console.setCuePoint(deck.id)
                } label: {
                    Text("MARCAR CUE AQUI")
                        .studioNumericFont(.caption2, weight: .semibold)
                        .foregroundStyle(Color.studioMuted)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(ConsolePadButtonStyle(cornerRadius: 6, restingOnCard: false))
                .disabled(!canPlay)

                // Beat Jump (-8, -4, -1, +1, +4, +8)
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 3), count: 3), spacing: 3) {
                    ForEach(beatJumpSteps, id: \.self) { delta in
                        Button {
                            console.beatJump(deck.id, deltaBeats: delta)
                        } label: {
                            Text(delta > 0 ? "+\(Int(delta))" : "\(Int(delta))")
                                .studioNumericFont(.caption2, weight: .semibold)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity)
                                .frame(height: 22)
                        }
                        .buttonStyle(ConsolePadButtonStyle(cornerRadius: 4, restingOnCard: false))
                        .disabled(!canPlay)
                        .help("Saltar \(delta > 0 ? "+\(Int(delta))" : "\(Int(delta))") batidas")
                    }
                }
            }
            .frame(width: 128)

            Spacer(minLength: 4)

            // Jog Wheel 60fps CDJ-3000
            DjJogWheelView(
                deck: deck,
                vuLevel: vuLevel,
                accent: accent,
                size: 148,
                livePositionProvider: { console.getLiveDeckPosition(deck.id) },
                onSeek: { sec in console.seekDeck(deck.id, to: sec) }
            )

            Spacer(minLength: 4)

            // Pitch Fader ±12% + Reset
            VStack(spacing: 5) {
                Text("TEMPO")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)

                VerticalHardwareFader(
                    value: Binding(
                        get: { deck.pitchPct },
                        set: { console.setPitchPct(deck.id, pct: $0) }
                    ),
                    range: -12...12,
                    defaultValue: 0,
                    accent: accent,
                    showCenterTick: true,
                    inverted: false,
                    height: 108,
                    enabled: canPlay
                )
                .help("Pitch ±12% (duplo clique zera)")

                Button {
                    console.setPitchPct(deck.id, pct: 0)
                } label: {
                    Text(String(format: "%@%.1f%%", deck.pitchPct >= 0 ? "+" : "", deck.pitchPct))
                        .studioNumericFont(.caption2, weight: .bold)
                        .foregroundStyle(abs(deck.pitchPct) > 0.05 ? accent : Color.studioFG)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 3)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        active: abs(deck.pitchPct) > 0.05,
                        accent: accent,
                        cornerRadius: 5,
                        restingOnCard: false,
                        activeBorderOpacity: 0.65
                    )
                )
                .disabled(!canPlay || deck.pitchPct == 0)
                .help("Zerar pitch (0.0%)")
            }
            .frame(width: 58)
        }
        .padding(.vertical, 2)
    }

    private var cueHoldButton: some View {
        let dark = colorScheme == .dark
        let lit = canPlay
        let fillColor: Color = isCueHeld
            ? Color.studioCue.opacity(dark ? 0.24 : 0.16)
            : Color.studioRaised
        let ringColor: Color = isCueHeld
            ? Color.studioCue
            : Color.studioCue.opacity(lit ? 0.78 : 0.28)

        return ZStack {
            Circle()
                .fill(fillColor)
                .overlay(
                    Circle()
                        .inset(by: 3)
                        .strokeBorder(Color.studioLine, lineWidth: 0.75)
                )
                .overlay(
                    Circle()
                        .strokeBorder(ringColor, lineWidth: isCueHeld ? 2.0 : 1.5)
                )

            Text("CUE")
                .studioNumericFont(.caption2, weight: .bold)
                .foregroundStyle(Color.studioCue)
        }
        .frame(width: 48, height: 48)
        .scaleEffect(isCueHeld ? 0.96 : 1.0)
        .opacity(lit ? 1.0 : 0.38)
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard canPlay else { return }
                    if !isCueHeld {
                        isCueHeld = true
                        console.cuePress(deck.id)
                    }
                }
                .onEnded { _ in
                    if isCueHeld {
                        isCueHeld = false
                        console.cueRelease(deck.id)
                    }
                }
        )
        .help("CUE · Segure para pré-escutar ou clique pausado para marcar novo CUE")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("CUE Deck \(deck.id.rawValue)")
    }

    private var playPauseButton: some View {
        let dark = colorScheme == .dark
        let fillColor: Color = deck.playing
            ? Color.studioOK.opacity(dark ? 0.22 : 0.14)
            : Color.studioRaised
        let ringColor: Color = deck.playing
            ? Color.studioOK
            : Color.studioOK.opacity(canPlay ? 0.65 : 0.24)

        return Button {
            console.togglePlayDeck(deck.id)
        } label: {
            ZStack {
                Circle()
                    .fill(fillColor)
                    .overlay(
                        Circle()
                            .inset(by: 3)
                            .strokeBorder(Color.studioLine, lineWidth: 0.75)
                    )
                    .overlay(
                        Circle()
                            .strokeBorder(ringColor, lineWidth: deck.playing ? 2.0 : 1.5)
                    )

                Image(systemName: deck.playing ? "pause.fill" : "play.fill")
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(Color.studioOK)
                    .offset(x: deck.playing ? 0 : 1)
            }
            .frame(width: 52, height: 52)
        }
        .buttonStyle(.plain)
        .disabled(!canPlay)
        .opacity(canPlay ? 1.0 : 0.38)
        .help(deck.playing ? "Pausar Deck \(deck.id.rawValue)" : "Tocar Deck \(deck.id.rawValue)")
    }

    // MARK: Loop & Slip Roll

    private var loopAndSlipRollPanel: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Label("Auto Loop", systemImage: "repeat")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                Button {
                    console.halveLoop(deck.id)
                } label: {
                    Text("1/2×")
                        .studioNumericFont(.caption2, weight: .bold)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        active: deck.loop != nil,
                        accent: .studioWarn,
                        cornerRadius: 4,
                        restingOnCard: true,
                        activeBorderOpacity: 0.5
                    )
                )
                .disabled(deck.loop == nil)

                Button {
                    console.doubleLoop(deck.id)
                } label: {
                    Text("2×")
                        .studioNumericFont(.caption2, weight: .bold)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        active: deck.loop != nil,
                        accent: .studioOK,
                        cornerRadius: 4,
                        restingOnCard: true,
                        activeBorderOpacity: 0.5
                    )
                )
                .disabled(deck.loop == nil)

                if let loop = deck.loop {
                    Button {
                        console.clearLoop(deck.id)
                    } label: {
                        Text("SAIR (\(formatBeatLength(loop.beats))b)")
                            .studioNumericFont(.caption2, weight: .bold)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                    }
                    .buttonStyle(
                        ConsolePadButtonStyle(
                            active: true,
                            accent: .studioWarn,
                            cornerRadius: 4,
                            restingOnCard: true,
                            activeBorderOpacity: 0.75
                        )
                    )
                }
            }

            // 6 tamanhos de Loop: 1/4, 1/2, 1, 2, 4, 8
            HStack(spacing: 4) {
                ForEach(autoLoopLengths, id: \.self) { beats in
                    let active = deck.loop.map { !$0.isSlipRoll && abs($0.beats - beats) < 0.01 } ?? false
                    Button {
                        console.setBeatLoop(deck.id, beats: beats)
                    } label: {
                        Text("\(formatBeatLength(beats))b")
                            .studioNumericFont(.caption2, weight: .bold)
                            .frame(maxWidth: .infinity)
                            .frame(height: 26)
                    }
                    .buttonStyle(
                        ConsolePadButtonStyle(
                            active: active,
                            accent: accent,
                            cornerRadius: 6,
                            restingOnCard: true
                        )
                    )
                    .disabled(!canPlay)
                }
            }

            // Slip Roll (segurar para travar roll e voltar sincronizado)
            HStack(spacing: 5) {
                Text("SLIP ROLL")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(Color.studioCue)
                    .frame(width: 62, alignment: .leading)

                ForEach(slipRollLengths, id: \.self) { beats in
                    let active = deck.loop.map { $0.isSlipRoll && abs($0.beats - beats) < 0.01 } ?? false
                    SlipRollPad(
                        label: "\(formatBeatLength(beats))b",
                        active: active,
                        enabled: canPlay && deck.playing,
                        onPress: { console.startSlipRoll(deck.id, beats: beats) },
                        onRelease: { console.stopSlipRoll(deck.id) }
                    )
                }
            }
        }
        .padding(10)
        .studioCard(cornerRadius: 10)
    }

    // MARK: 8-Slot Hot Cue Pad Grid

    private var hotCuePadGrid: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Hot Cues (8 Pads)")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                Button {
                    deleteCueMode.toggle()
                } label: {
                    Label(deleteCueMode ? "Modo Limpar" : "Limpar", systemImage: deleteCueMode ? "trash.fill" : "trash")
                        .font(.caption2.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .tint(deleteCueMode ? Color.studioBad : nil)
                .controlSize(.mini)
                .help("Ative para apagar Hot Cues ao clicar (ou use Shift+clique / clique direito)")
            }

            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 5), count: 4), spacing: 5) {
                ForEach(0..<8, id: \.self) { idx in
                    let hc = deck.hotCues.first { $0.index == idx }
                    let padColor = hc.map { Color.studioAdaptiveHex($0.color) } ?? Color.studioSubtle
                    let letter = String(UnicodeScalar(65 + idx) ?? "A")

                    Button {
                        let shiftHeld = NSEvent.modifierFlags.contains(.shift)
                        if let hc {
                            if deleteCueMode || shiftHeld {
                                console.clearHotCue(deck.id, index: idx)
                            } else {
                                console.jumpToHotCue(deck.id, sec: hc.sec)
                            }
                        } else if !deleteCueMode {
                            console.setHotCue(deck.id, index: idx)
                        }
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 3) {
                                Text(hc.map { "\(letter) · B\(Int($0.beat.rounded()))" } ?? letter)
                                    .studioNumericFont(.caption2, weight: .bold)
                                    .foregroundStyle(hc != nil ? padColor : Color.studioSubtle)
                                Spacer(minLength: 0)
                                if deleteCueMode && hc != nil {
                                    Image(systemName: "xmark")
                                        .font(.caption2.weight(.bold))
                                        .foregroundStyle(Color.studioBad)
                                }
                            }

                            Text(hc?.label ?? "DEFINIR")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(hc != nil ? Color.studioFG : Color.studioSubtle)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity, minHeight: 38, alignment: .leading)
                    }
                    .buttonStyle(
                        ConsolePadButtonStyle(
                            active: hc != nil,
                            accent: deleteCueMode && hc != nil ? .studioBad : padColor,
                            cornerRadius: 7,
                            restingOnCard: true,
                            activeBorderOpacity: 0.65
                        )
                    )
                    .disabled(!canPlay)
                    .contextMenu {
                        if let hc {
                            Button("Pular para \(hc.label)") {
                                console.jumpToHotCue(deck.id, sec: hc.sec)
                            }
                        }
                        Button("Definir na posição atual") {
                            console.setHotCue(deck.id, index: idx)
                        }
                        if hc != nil {
                            Divider()
                            Button("Limpar Hot Cue \(letter)", role: .destructive) {
                                console.clearHotCue(deck.id, index: idx)
                            }
                        }
                    }
                }
            }
        }
        .padding(10)
        .studioCard(cornerRadius: 10)
    }

    // MARK: Performance FX (Backspin & Vinyl Brake)

    private var performanceTricksRow: some View {
        HStack(spacing: 6) {
            trickButton(
                title: "BACKSPIN",
                subtitle: "SPINBACK",
                icon: "arrow.uturn.backward.circle.fill",
                active: deck.trickActive == .backspin,
                accent: .studioCue
            ) {
                console.triggerBackspin(deck.id)
            }

            trickButton(
                title: "VINYL BRAKE",
                subtitle: "FREIO VINIL",
                icon: "record.circle",
                active: deck.trickActive == .brake,
                accent: .studioDeckB
            ) {
                console.triggerVinylBrake(deck.id)
            }
        }
    }

    private func trickButton(
        title: String,
        subtitle: String,
        icon: String,
        active: Bool,
        accent trickColor: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.callout)
                VStack(alignment: .leading, spacing: 0) {
                    Text(title)
                        .studioNumericFont(.caption2, weight: .bold)
                    Text(subtitle)
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(Color.studioMuted)
                }
                Spacer(minLength: 0)
                if active {
                    Text("ATIVO")
                        .studioNumericFont(.caption2, weight: .bold)
                }
            }
            .foregroundStyle(trickColor)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .frame(maxWidth: .infinity)
        }
        .buttonStyle(
            ConsolePadButtonStyle(
                active: active,
                accent: trickColor,
                cornerRadius: 8,
                restingOnCard: false,
                activeBorderOpacity: 0.95,
                restingBorderColor: trickColor.opacity(0.42)
            )
        )
        .disabled(!canPlay)
    }

    // MARK: Sincronizar CUE / Loop com MixPlan

    private var mixPlanSyncFooter: some View {
        HStack(spacing: 6) {
            Text("Sincronizar com Mix:")
                .font(.caption.weight(.medium))
                .foregroundStyle(Color.studioSubtle)

            Spacer(minLength: 4)

            Button("CUE → Entrada") {
                onPushCue(.cueIn)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button("CUE → Saída") {
                onPushCue(.cueOut)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            if let loop = deck.loop, !loop.isSlipRoll {
                Button {
                    onPushLoop()
                } label: {
                    ProminentAccentLabel(title: "Salvar Loop", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.studioAccent)
                .controlSize(.small)
            }
        }
        .padding(.top, 6)
        .overlay(alignment: .top) {
            Divider()
        }
    }
}

private struct SlipRollPad: View {
    let label: String
    let active: Bool
    let enabled: Bool
    let onPress: () -> Void
    let onRelease: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var isHeld = false

    var body: some View {
        let dark = colorScheme == .dark
        let lit = active || isHeld
        let fill = lit
            ? Color.studioWarn.opacity(dark ? 0.24 : 0.16)
            : Color.studioPanel

        VStack(spacing: 1) {
            Text(label)
                .studioNumericFont(.caption2, weight: .bold)
            Text("SEGURAR")
                .font(.caption2.weight(.medium))
                .foregroundStyle(Color.studioCue)
        }
        .foregroundStyle(lit ? Color.studioCue : Color.studioFG)
        .frame(maxWidth: .infinity)
        .frame(height: 30)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(fill)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(lit ? Color.studioCue : Color.studioCue.opacity(0.36), lineWidth: lit ? 1.25 : 1)
        )
        .opacity(enabled ? 1.0 : 0.38)
        .contentShape(RoundedRectangle(cornerRadius: 6))
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard enabled else { return }
                    if !isHeld {
                        isHeld = true
                        onPress()
                    }
                }
                .onEnded { _ in
                    if isHeld {
                        isHeld = false
                        onRelease()
                    }
                }
        )
        .onChange(of: enabled) { _, nowEnabled in
            if !nowEnabled && isHeld {
                isHeld = false
                onRelease()
            }
        }
        .help("Segure para travar Slip Roll; ao soltar, a música continua sincronizada")
    }
}

// MARK: - Mixer Central DJM-A9 (2 Canais + Color FX + Beat FX + Sampler)

private struct MixerCenterView: View {
    let console: DJConsoleEngine

    private var deckA: DeckState { console.deckA }
    private var deckB: DeckState { console.deckB }

    var body: some View {
        VStack(spacing: 10) {
            // 1. Isolador EQ 3 bandas + Kill + Color Knob
            eqAndColorSection

            // 2. Seletor de Sound Color FX
            soundColorFxSelector

            // 3. Faders de Canal + Ponte VU Estéreo (A | Master | B)
            fadersAndVuBridge

            // 4. Unidade Beat FX
            beatFxSection

            // 5. Crossfader + Curva + Auto-Fade
            crossfaderSection

            // 6. DJ Sampler + Volume Master
            samplerAndMasterSection
        }
        .padding(11)
        .studioPanel(cornerRadius: 12)
    }

    // MARK: 1. EQ Isolador + Color Knobs

    private var eqAndColorSection: some View {
        HStack(alignment: .center, spacing: 6) {
            ChannelEqColumnView(deck: deckA, accent: .studioAccent, console: console)
                .frame(maxWidth: .infinity)

            VStack(spacing: 0) {
                Spacer().frame(height: 22)
                Text("HI")
                    .frame(height: 50)
                Text("MID")
                    .frame(height: 50)
                Text("LOW")
                    .frame(height: 50)
                Text("CLR")
                    .foregroundStyle(Color.studioFX)
                    .frame(height: 46)
            }
            .studioNumericFont(.caption2, weight: .bold)
            .foregroundStyle(Color.studioSubtle)
            .frame(width: 28)

            ChannelEqColumnView(deck: deckB, accent: .studioDeckB, console: console)
                .frame(maxWidth: .infinity)
        }
    }

    // MARK: 2. Sound Color FX

    private var soundColorFxSelector: some View {
        let activeItem = colorFxItems.first { $0.type == console.state.colorFxType }
        return VStack(spacing: 6) {
            HStack {
                Text("Sound Color FX")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                Text(activeItem?.label ?? "FILTER")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(Color.studioFX)
            }

            HStack(spacing: 4) {
                ForEach(colorFxItems) { item in
                    let active = console.state.colorFxType == item.type
                    Button {
                        console.setColorFxType(item.type)
                    } label: {
                        Text(item.label)
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(active ? Color.studioFX : Color.studioMuted)
                            .frame(maxWidth: .infinity)
                            .frame(height: 24)
                    }
                    .buttonStyle(
                        ConsolePadButtonStyle(
                            active: active,
                            accent: .studioFX,
                            cornerRadius: 5,
                            restingOnCard: true
                        )
                    )
                    .help(item.hint)
                }
            }
        }
        .padding(8)
        .studioCard(cornerRadius: 8)
    }

    // MARK: 3. Faders de Canal + VU Meters (Deck A, Master, Deck B)

    private var fadersAndVuBridge: some View {
        HStack(alignment: .center, spacing: 8) {
            VStack(spacing: 4) {
                Text("CH A")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(Color.studioAccent)

                VerticalHardwareFader(
                    value: Binding(
                        get: { deckA.fader },
                        set: { console.setDeckFader(.A, value: $0) }
                    ),
                    range: 0...1,
                    defaultValue: 1,
                    accent: .studioAccent,
                    showCenterTick: false,
                    inverted: false,
                    height: 92,
                    enabled: true,
                    restingOnCard: true
                )

                Text("\(Int((deckA.fader * 100).rounded()))%")
                    .studioNumericFont(.caption2, weight: .medium)
                    .foregroundStyle(Color.studioSubtle)
            }
            .frame(maxWidth: .infinity)

            // Ponte VU Estéreo em cavidade recuada `studioWell`
            VStack(spacing: 4) {
                HStack(spacing: 8) {
                    vuChannelColumn(label: "A", color: .studioWellAccent, left: console.vuA.0, right: console.vuA.1)
                    vuChannelColumn(label: "MST", color: .studioWellOK, left: console.vuMaster.0, right: console.vuMaster.1)
                    vuChannelColumn(label: "B", color: .studioWellDeckB, left: console.vuB.0, right: console.vuB.1)
                }
                if console.supportsLoudnessMetering {
                    masterLoudnessReadout
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .studioWell(cornerRadius: 6)

            VStack(spacing: 4) {
                Text("CH B")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(Color.studioDeckB)

                VerticalHardwareFader(
                    value: Binding(
                        get: { deckB.fader },
                        set: { console.setDeckFader(.B, value: $0) }
                    ),
                    range: 0...1,
                    defaultValue: 1,
                    accent: .studioDeckB,
                    showCenterTick: false,
                    inverted: false,
                    height: 92,
                    enabled: true,
                    restingOnCard: true
                )

                Text("\(Int((deckB.fader * 100).rounded()))%")
                    .studioNumericFont(.caption2, weight: .medium)
                    .foregroundStyle(Color.studioSubtle)
            }
            .frame(maxWidth: .infinity)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 9)
        .studioCard(cornerRadius: 8)
    }

    /// Volume percebido do master nos últimos 3 s (LUFS short-term, Apple MusicUnderstanding).
    private var masterLoudnessReadout: some View {
        let shortTerm = console.masterLoudness.shortTermLUFS.flatMap { $0 > -70 ? $0 : nil }
        return Text(shortTerm.map { String(format: "%.1f LUFS", $0) } ?? "— LUFS")
            .studioNumericFont(.caption2, weight: .medium)
            .foregroundStyle(Color.studioWellMuted)
            .help("Volume percebido do master nos últimos 3 segundos. Referência de streaming: −14 LUFS.")
            .accessibilityLabel("Volume percebido do master")
    }

    private func vuChannelColumn(label: String, color: Color, left: Float, right: Float) -> some View {
        VStack(spacing: 4) {
            VUMeterView(left: left, right: right, orientation: .vertical)
                .frame(width: 14, height: 96)

            Text(label)
                .studioNumericFont(.caption2, weight: .bold)
                .foregroundStyle(color)
        }
    }

    // MARK: 4. Unidade Beat FX

    private var beatFxSection: some View {
        VStack(spacing: 7) {
            HStack {
                Label("Beat FX", systemImage: "sparkles")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioFX)

                Spacer()

                Picker(
                    "Destino Beat FX",
                    selection: Binding(
                        get: { console.state.beatFxTarget },
                        set: { console.setBeatFxTarget($0) }
                    )
                ) {
                    ForEach(BeatFxTarget.allCases) { target in
                        Text(target == .MASTER ? "MST" : target.rawValue)
                            .tag(target)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.mini)
                .fixedSize()
            }

            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 3), spacing: 4) {
                ForEach(beatFxItems) { item in
                    let selected = console.state.beatFxType == item.type
                    Button {
                        console.setBeatFxType(item.type)
                    } label: {
                        Text(item.label)
                            .studioNumericFont(.caption2, weight: .semibold)
                            .foregroundStyle(selected ? Color.studioFX : Color.studioMuted)
                            .frame(maxWidth: .infinity)
                            .frame(height: 24)
                    }
                    .buttonStyle(
                        ConsolePadButtonStyle(
                            active: selected,
                            accent: .studioFX,
                            cornerRadius: 5,
                            restingOnCard: true,
                            activeBorderOpacity: 0.75
                        )
                    )
                }
            }

            HStack(spacing: 6) {
                HStack(spacing: 2) {
                    ForEach(beatFxFractions, id: \.self) { beats in
                        let selected = abs(console.state.beatFxBeats - beats) < 0.01
                        Button {
                            console.setBeatFxBeats(beats)
                        } label: {
                            Text(formatBeatLength(beats))
                                .studioNumericFont(.caption2, weight: selected ? .bold : .medium)
                                .foregroundStyle(selected ? Color.studioAccent : Color.studioSubtle)
                                .padding(.horizontal, 5)
                                .frame(height: 22)
                        }
                        .buttonStyle(
                            ConsolePadButtonStyle(
                                active: selected,
                                accent: .studioAccent,
                                cornerRadius: 4,
                                restingOnCard: true,
                                activeBorderOpacity: 0.65
                            )
                        )
                    }
                }

                Spacer(minLength: 4)

                RotaryKnob(
                    value: Binding(
                        get: { console.state.beatFxDepth },
                        set: { console.setBeatFxDepth($0) }
                    ),
                    range: 0...1,
                    defaultValue: 0.55,
                    label: "DEPTH",
                    accent: .studioFX,
                    size: 32
                )

                Button {
                    console.toggleBeatFx()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "bolt.fill")
                            .font(.caption2)
                        Text(console.state.beatFxOn ? "ON" : "OFF")
                            .studioNumericFont(.caption2, weight: .bold)
                    }
                    .padding(.horizontal, 10)
                    .frame(height: 30)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        active: console.state.beatFxOn,
                        accent: .studioFX,
                        solidWhenActive: true,
                        cornerRadius: 7,
                        restingOnCard: true,
                        restingBorderColor: .studioLineStrong
                    )
                )
            }
        }
        .padding(9)
        .studioCard(cornerRadius: 8)
    }

    // MARK: 5. Crossfader + Curva + Auto-Fade

    private var crossfaderSection: some View {
        VStack(spacing: 7) {
            HStack {
                Label("Crossfader", systemImage: "arrow.left.arrow.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                Picker(
                    "Curva do Crossfader",
                    selection: Binding(
                        get: { console.state.crossfaderCurve },
                        set: { console.setCrossfaderCurve($0) }
                    )
                ) {
                    ForEach(CrossfaderCurve.allCases) { curve in
                        Text(curve.rawValue.uppercased())
                            .tag(curve)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.mini)
                .fixedSize()
            }

            HStack(spacing: 8) {
                Button("A") {
                    console.setCrossfader(-1)
                }
                .buttonStyle(.borderless)
                .studioNumericFont(.caption, weight: .bold)
                .foregroundStyle(Color.studioAccent)

                HorizontalCrossfader(
                    value: Binding(
                        get: { console.state.crossfader },
                        set: { console.setCrossfader($0) }
                    )
                )

                Button("B") {
                    console.setCrossfader(1)
                }
                .buttonStyle(.borderless)
                .studioNumericFont(.caption, weight: .bold)
                .foregroundStyle(Color.studioDeckB)
            }

            HStack(spacing: 5) {
                Button {
                    console.autoFadeTo(-1, durationSec: 4.0)
                } label: {
                    Text("← A")
                        .studioNumericFont(.caption2, weight: .bold)
                        .foregroundStyle(Color.studioAccent)
                        .frame(maxWidth: .infinity)
                        .frame(height: 24)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        cornerRadius: 5,
                        restingOnCard: true,
                        restingBorderColor: Color.studioAccent.opacity(0.35)
                    )
                )

                Button {
                    console.setCrossfader(0)
                } label: {
                    Text("CENTRO")
                        .studioNumericFont(.caption2, weight: .semibold)
                        .foregroundStyle(Color.studioMuted)
                        .frame(maxWidth: .infinity)
                        .frame(height: 24)
                }
                .buttonStyle(ConsolePadButtonStyle(cornerRadius: 5, restingOnCard: true))

                Button {
                    console.autoFadeTo(1, durationSec: 4.0)
                } label: {
                    Text("B →")
                        .studioNumericFont(.caption2, weight: .bold)
                        .foregroundStyle(Color.studioDeckB)
                        .frame(maxWidth: .infinity)
                        .frame(height: 24)
                }
                .buttonStyle(
                    ConsolePadButtonStyle(
                        cornerRadius: 5,
                        restingOnCard: true,
                        restingBorderColor: Color.studioDeckB.opacity(0.35)
                    )
                )
            }
        }
        .padding(9)
        .studioCard(cornerRadius: 8)
    }

    // MARK: 6. DJ Sampler + Volume Master

    private var samplerAndMasterSection: some View {
        let subDropColor = MusicMetadata.effectMeta[.sub_drop]?.swiftUIColor ?? .studioFX

        return HStack(spacing: 8) {
            samplerPadButton(
                title: "NOISE RISER (4b)",
                subtitle: "SAMPLER",
                color: .studioFX,
                help: "Disparar Noise Riser sincronizado em 4 batidas"
            ) {
                console.triggerNoiseRiser(beats: 4)
            }

            samplerPadButton(
                title: "SUB DROP 808",
                subtitle: "IMPACTO",
                color: subDropColor,
                help: "Disparar Sub Drop 808 no downbeat"
            ) {
                console.triggerSubDrop()
            }

            RotaryKnob(
                value: Binding(
                    get: { console.state.masterVolume },
                    set: { console.setMasterVolume($0) }
                ),
                range: 0...1,
                defaultValue: 0.9,
                label: "MASTER",
                accent: .studioAccent,
                size: 34
            )
        }
        .padding(8)
        .studioCard(cornerRadius: 8)
    }

    private func samplerPadButton(
        title: String,
        subtitle: String,
        color: Color,
        help: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(spacing: 1) {
                Text(title)
                    .studioNumericFont(.caption2, weight: .bold)
                Text(subtitle)
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
            }
            .foregroundStyle(color)
            .frame(maxWidth: .infinity)
            .frame(height: 36)
        }
        .buttonStyle(
            ConsolePadButtonStyle(
                active: true,
                accent: color,
                cornerRadius: 7,
                restingOnCard: true,
                activeBorderOpacity: 0.45
            )
        )
        .help(help)
    }
}

// MARK: - Coluna EQ + Kill + Color Knob por Canal

private struct ChannelEqColumnView: View {
    let deck: DeckState
    let accent: Color
    let console: DJConsoleEngine

    private var isDirty: Bool {
        deck.eqHigh != 0 ||
        deck.eqMid != 0 ||
        deck.eqLow != 0 ||
        deck.colorKnob != 0 ||
        deck.killHigh ||
        deck.killMid ||
        deck.killLow
    }

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 5) {
                Text("CH \(deck.id.rawValue)")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(accent)

                Button {
                    console.resetDeckEQ(deck.id)
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(isDirty ? Color.studioFG : Color.studioSubtle.opacity(0.45))
                }
                .buttonStyle(.borderless)
                .disabled(!isDirty)
                .help("Resetar EQ e Color do Canal \(deck.id.rawValue)")
            }
            .frame(height: 16)

            eqRow(band: .high, value: deck.eqHigh, killed: deck.killHigh, name: "Agudos Canal \(deck.id.rawValue)")
            eqRow(band: .mid, value: deck.eqMid, killed: deck.killMid, name: "Médios Canal \(deck.id.rawValue)")
            eqRow(band: .low, value: deck.eqLow, killed: deck.killLow, name: "Graves Canal \(deck.id.rawValue)")

            RotaryKnob(
                value: Binding(
                    get: { deck.colorKnob },
                    set: { console.setDeckColorKnob(deck.id, value: $0) }
                ),
                range: -1...1,
                defaultValue: 0,
                label: "",
                accent: .studioFX,
                size: 38
            )
            .accessibilityLabel("Sound Color FX Canal \(deck.id.rawValue)")
        }
    }

    private func eqRow(band: EQBand, value: Double, killed: Bool, name: String) -> some View {
        HStack(spacing: 6) {
            RotaryKnob(
                value: Binding(
                    get: { value },
                    set: { console.setDeckEQ(deck.id, band: band, value: $0) }
                ),
                range: -1...1,
                defaultValue: 0,
                label: "",
                accent: killed ? Color.studioSubtle.opacity(0.45) : accent,
                size: 36
            )
            .accessibilityLabel(name)

            Button {
                console.toggleDeckKill(deck.id, band: band)
            } label: {
                Text("KILL")
                    .studioNumericFont(.caption2, weight: .bold)
                    .foregroundStyle(killed ? Color.studioBad : Color.studioSubtle)
                    .frame(width: 34, height: 20)
            }
            .buttonStyle(
                ConsolePadButtonStyle(
                    active: killed,
                    accent: .studioBad,
                    cornerRadius: 4,
                    restingOnCard: false
                )
            )
            .help("Cortar totalmente \(band.rawValue.uppercased()) do Deck \(deck.id.rawValue)")
        }
        .frame(height: 42)
    }
}

// MARK: - Controles Físicos Vetoriais (Faders Verticais & Crossfader)

private struct VerticalHardwareFader: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let defaultValue: Double
    let accent: Color
    let showCenterTick: Bool
    let inverted: Bool
    let height: CGFloat
    let enabled: Bool
    var restingOnCard: Bool = false

    private var span: Double {
        max(1e-6, range.upperBound - range.lowerBound)
    }

    private var normalized: Double {
        let clamped = min(range.upperBound, max(range.lowerBound, value))
        let raw = (clamped - range.lowerBound) / span
        return inverted ? (1.0 - raw) : raw
    }

    var body: some View {
        GeometryReader { geo in
            let trackH = max(24, geo.size.height - 16)
            let capH: CGFloat = 14
            let yCenter = 8 + CGFloat(1.0 - normalized) * trackH

            ZStack {
                // Canaleta recuada do fader
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(Color.studioWell)
                    .frame(width: 6, height: trackH + 6)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.studioLine, lineWidth: 1)
                    )

                if showCenterTick {
                    Rectangle()
                        .fill(Color.studioLineStrong)
                        .frame(width: 22, height: 1)
                        .position(x: geo.size.width / 2, y: 8 + trackH * 0.5)
                }

                // Cap vetorial plano de precisão
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(restingOnCard ? Color.studioPanel : Color.studioRaised)
                    .frame(width: 26, height: capH)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                    )
                    .overlay {
                        Rectangle()
                            .fill(accent)
                            .frame(width: 16, height: 2)
                    }
                    .position(x: geo.size.width / 2, y: yCenter)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .opacity(enabled ? 1.0 : 0.38)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        guard enabled else { return }
                        let clampedY = min(8 + trackH, max(8, gesture.location.y))
                        let normFromBottom = 1.0 - Double((clampedY - 8) / trackH)
                        let rawNorm = inverted ? (1.0 - normFromBottom) : normFromBottom
                        var next = range.lowerBound + rawNorm * span
                        if showCenterTick && abs(next - defaultValue) < span * 0.015 {
                            next = defaultValue
                        }
                        value = min(range.upperBound, max(range.lowerBound, next))
                    }
            )
            .simultaneousGesture(
                TapGesture(count: 2)
                    .onEnded {
                        guard enabled else { return }
                        value = defaultValue
                    }
            )
        }
        .frame(width: 34, height: height)
    }
}

private struct HorizontalCrossfader: View {
    @Binding var value: Double

    private var normalized: Double {
        (min(1.0, max(-1.0, value)) + 1.0) * 0.5
    }

    var body: some View {
        GeometryReader { geo in
            let usableW = max(24, geo.size.width - 18)
            let xPos = 9 + CGFloat(normalized) * usableW

            ZStack {
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(Color.studioWell)
                    .frame(height: 6)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.studioLine, lineWidth: 1)
                    )

                Rectangle()
                    .fill(Color.studioLineStrong)
                    .frame(width: 1, height: 18)
                    .position(x: geo.size.width / 2, y: geo.size.height / 2)

                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(Color.studioPanel)
                    .frame(width: 14, height: 22)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                    )
                    .overlay {
                        Rectangle()
                            .fill(Color.studioFG)
                            .frame(width: 2, height: 14)
                    }
                    .position(x: xPos, y: geo.size.height / 2)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        let clampedX = min(9 + usableW, max(9, gesture.location.x))
                        let t = Double((clampedX - 9) / usableW)
                        var next = t * 2.0 - 1.0
                        if abs(next) < 0.03 {
                            next = 0
                        }
                        value = min(1.0, max(-1.0, next))
                    }
            )
            .simultaneousGesture(
                TapGesture(count: 2)
                    .onEnded {
                        value = 0
                    }
            )
        }
        .frame(height: 24)
        .help("Crossfader Deck A ↔ Deck B (duplo clique centraliza)")
    }
}

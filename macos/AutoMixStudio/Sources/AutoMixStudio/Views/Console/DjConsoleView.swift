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
        VStack(spacing: 16) {
            ZStack {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(Color.studioRaised)
                    .frame(width: 64, height: 64)
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(Color.studioAccent.opacity(0.35), lineWidth: 1)
                    )
                Image(systemName: "opticaldisc.fill")
                    .font(.system(size: 30, weight: .semibold))
                    .foregroundStyle(Color.studioAccent)
            }

            VStack(spacing: 6) {
                Text("Mesa de DJ aguardando músicas")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(Color.studioFG)

                Text("Adicione músicas na aba Músicas para carregar nos Decks A e B, mixar ao vivo com crossfader, loops, slip roll, isolador EQ e efeitos sincronizados ao BPM.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(Color.studioMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 460)
            }

            Button {
                store.setTab(.library)
            } label: {
                Label("Ir para Músicas", systemImage: "music.note.list")
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .lg))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(32)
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
                    .fill(Color.studioWell)
                    .frame(width: 34, height: 34)
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(Color.studioAccent.opacity(0.35), lineWidth: 1)
                    )
                    .overlay {
                        Image(systemName: "slider.vertical.3")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(Color.studioAccent)
                    }

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text("Mesa de DJ Ao Vivo")
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(Color.studioFG)

                        BadgePill("CDJ-3000 · DJM-A9", color: .studioAccent)
                    }

                    Text("Loops sem clique, Slip Roll, Hot Cues, Backspin, Isolador EQ, Color FX e Beat FX em tempo real.")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioSubtle)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            if !transitions.isEmpty {
                let safeIdx = max(0, min(transitions.count - 1, loadedTransitionIdx))
                HStack(spacing: 4) {
                    Button {
                        Task { await loadTransitionOntoDecks(safeIdx - 1) }
                    } label: {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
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
                    .frame(maxWidth: 250)

                    Button {
                        Task { await loadTransitionOntoDecks(safeIdx + 1) }
                    } label: {
                        Image(systemName: "chevron.right")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                    .disabled(safeIdx >= transitions.count - 1)
                    .help("Carregar próxima transição")

                    Button("Carregar Par") {
                        Task { await loadTransitionOntoDecks(safeIdx) }
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .studioWell(cornerRadius: 8)
            }

            // Master Volume rápido
            HStack(spacing: 6) {
                Image(systemName: "speaker.wave.2.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioMuted)

                Text("MST")
                    .studioMono(size: 10, weight: .semibold)
                    .foregroundStyle(Color.studioSubtle)

                Slider(
                    value: Binding(
                        get: { console.state.masterVolume },
                        set: { console.setMasterVolume($0) }
                    ),
                    in: 0...1
                )
                .tint(Color.studioAccent)
                .frame(width: 78)

                Text("\(Int((console.state.masterVolume * 100).rounded()))%")
                    .studioMono(size: 10.5, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(width: 36, alignment: .trailing)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .studioWell(cornerRadius: 8)

            Button {
                console.pauseAll()
            } label: {
                Label("Pausar tudo", systemImage: "stop.fill")
            }
            .buttonStyle(StudioButtonStyle(variant: anyPlaying ? .danger : .ghost, size: .sm))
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
                Text("WAVEFORMS RGB · GRADE DE BATIDAS (BEATMATCHING)")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)

                Spacer()

                HStack(spacing: 4) {
                    Text("ZOOM")
                        .studioMono(size: 9, weight: .semibold)
                        .foregroundStyle(Color.studioSubtle)

                    ForEach([6.0, 10.0, 16.0], id: \.self) { sec in
                        let selected = abs(zoomWindowSec - sec) < 0.1
                        Button("\(Int(sec))s") {
                            zoomWindowSec = sec
                        }
                        .buttonStyle(.plain)
                        .studioMono(size: 9.5, weight: .bold)
                        .foregroundStyle(selected ? Color.studioAccent : Color.studioMuted)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(selected ? Color.studioAccent.opacity(0.16) : Color.studioWell)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(selected ? Color.studioAccent.opacity(0.55) : Color.studioLine, lineWidth: 1)
                        )
                    }
                }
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
            // Identificação lateral do Deck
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
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(deck.trackId != nil ? Color.studioFG : Color.studioSubtle)
                    .lineLimit(1)
                    .truncationMode(.tail)

                if deck.trackId != nil {
                    let effBpm = deck.bpm * (1.0 + deck.pitchPct / 100.0)
                    HStack(spacing: 6) {
                        Text(String(format: "%.1f BPM", effBpm))
                            .studioMono(size: 10, weight: .bold)
                            .foregroundStyle(accent)
                        Text(MusicMetadata.formatTimePrecise(livePos))
                            .studioMono(size: 10, weight: .medium)
                            .foregroundStyle(Color.studioMuted)
                    }
                }
            }
            .frame(width: 162, alignment: .leading)

            // Stack: Zoomed Beat-Grid Scrolling Canvas + Overview Strip click-to-seek
            VStack(spacing: 4) {
                zoomedScrollingCanvas
                overviewStripCanvas
            }
            .overlay {
                if deck.loading {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.small)
                            .tint(Color.studioAccent)
                        Text("Decodificando áudio…")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(Color.studioAccent)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color.studioWell.opacity(0.84))
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            }
        }
        .padding(8)
        .studioWell(cornerRadius: 8)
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
                    .strokeBorder(Color.white.opacity(0.07), lineWidth: 1)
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
                    .strokeBorder(Color.white.opacity(0.06), lineWidth: 1)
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

        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(hex: "#05070C")))

        let midY = h / 2.0 + 1.0
        var centerAxis = Path()
        centerAxis.move(to: CGPoint(x: 0, y: midY))
        centerAxis.addLine(to: CGPoint(x: w, y: midY))
        context.stroke(centerAxis, with: .color(Color.white.opacity(0.06)), lineWidth: 1)

        guard deck.trackId != nil, deck.duration > 0 else {
            var centerLine = Path()
            centerLine.move(to: CGPoint(x: w / 2, y: 0))
            centerLine.addLine(to: CGPoint(x: w / 2, y: h))
            context.stroke(centerLine, with: .color(Color.white.opacity(0.18)), lineWidth: 1.5)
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
            let col = Color(hex: meta.color)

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
                    with: .color(isDownbeat ? Color.white.opacity(0.28) : Color.white.opacity(0.08)),
                    lineWidth: isDownbeat ? 1.2 : 0.75
                )
                if isDownbeat {
                    let barLabel = Text("B\(idx)")
                        .font(.system(size: 7.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color.studioSubtle.opacity(0.85))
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
                    with: .color(isDownbeat ? Color.white.opacity(0.25) : Color.white.opacity(0.07)),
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
                    let sum = l + m + hi + 1e-4
                    let wl = l / sum
                    let wm = m / sum
                    let wh = hi / sum

                    let r = min(1.0, (wl * 255.0 + wm * 34.0 + wh * 210.0) / 255.0)
                    let g = min(1.0, (wl * 110.0 + wm * 225.0 + wh * 225.0) / 255.0)
                    let b = min(1.0, (wl * 95.0 + wm * 238.0 + wh * 255.0) / 255.0)

                    let passed = x < centerX
                    let alpha = passed ? (0.45 + 0.35 * a) : (0.62 + 0.38 * a)
                    let rect = CGRect(x: x, y: midY - barH, width: barW, height: barH * 2)
                    context.fill(Path(rect), with: .color(Color(.sRGB, red: r, green: g, blue: b, opacity: alpha)))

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
            let loopCol: Color = loop.isSlipRoll ? .studioWarn : .studioAccent
            let rect = CGRect(x: lx0, y: 3, width: lw, height: h - 6)
            context.fill(Path(rect), with: .color(loopCol.opacity(0.22)))
            context.stroke(Path(rect.insetBy(dx: 0.5, dy: 0.5)), with: .color(loopCol), lineWidth: 1.4)
        }

        // 5. Hot cues na janela visível
        for hc in deck.hotCues where hc.sec >= winStart && hc.sec <= winEnd {
            let hx = secToX(hc.sec)
            let hcColor = Color(hex: hc.color)
            var line = Path()
            line.move(to: CGPoint(x: hx, y: 3))
            line.addLine(to: CGPoint(x: hx, y: h))
            context.stroke(line, with: .color(hcColor.opacity(0.85)), lineWidth: 1.2)

            let flagRect = CGRect(x: hx - 6, y: 2, width: 12, height: 10)
            context.fill(Path(roundedRect: flagRect, cornerRadius: 2), with: .color(hcColor))
            let letter = Text(String(UnicodeScalar(65 + (hc.index % 26)) ?? "A"))
                .font(.system(size: 7, weight: .bold, design: .monospaced))
                .foregroundStyle(Color(hex: "#06080D"))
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
                context.stroke(dropLine, with: .color(.studioWarn), style: StrokeStyle(lineWidth: 1.4, dash: [3, 2]))
            }
        }

        if deck.cuePoint >= winStart && deck.cuePoint <= winEnd {
            let cx = secToX(deck.cuePoint)
            var tri = Path()
            tri.move(to: CGPoint(x: cx - 5, y: h))
            tri.addLine(to: CGPoint(x: cx + 5, y: h))
            tri.addLine(to: CGPoint(x: cx, y: h - 7))
            tri.closeSubpath()
            context.fill(tri, with: .color(.studioCue))
        }

        // 7. Playhead central fixo (CDJ Performance)
        let centerX = w * 0.5
        var glowLine = Path()
        glowLine.move(to: CGPoint(x: centerX, y: 0))
        glowLine.addLine(to: CGPoint(x: centerX, y: h))
        context.stroke(glowLine, with: .color(accent.opacity(0.35)), lineWidth: 5)
        context.stroke(glowLine, with: .color(.white), lineWidth: 2)

        var topCap = Path()
        topCap.move(to: CGPoint(x: centerX - 4.5, y: 0))
        topCap.addLine(to: CGPoint(x: centerX + 4.5, y: 0))
        topCap.addLine(to: CGPoint(x: centerX, y: 5.5))
        topCap.closeSubpath()
        context.fill(topCap, with: .color(.white))
    }

    private func drawOverviewStrip(context: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        guard w > 0, h > 0 else { return }

        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color.studioWell))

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
            let col = Color(hex: meta.color)
            context.fill(Path(CGRect(x: x0, y: 0, width: spanW, height: h)), with: .color(col.opacity(0.10)))
            context.fill(Path(CGRect(x: x0, y: 0, width: max(1, spanW - 0.5), height: 2)), with: .color(col))
        }

        let midY = h / 2.0 + 0.5
        var centerLine = Path()
        centerLine.move(to: CGPoint(x: 0, y: midY))
        centerLine.addLine(to: CGPoint(x: w, y: midY))
        context.stroke(centerLine, with: .color(Color.white.opacity(0.06)), lineWidth: 1)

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

                let sum = l + m + hi + 1e-4
                let wl = l / sum
                let wm = m / sum
                let wh = hi / sum

                let r = min(1.0, (wl * 255.0 + wm * 34.0 + wh * 210.0) / 255.0)
                let g = min(1.0, (wl * 110.0 + wm * 225.0 + wh * 225.0) / 255.0)
                let b = min(1.0, (wl * 95.0 + wm * 238.0 + wh * 255.0) / 255.0)

                let passed = x < playX
                let alpha = passed ? (0.35 + 0.32 * a) : (0.55 + 0.42 * a)
                context.fill(
                    Path(CGRect(x: x, y: midY - barH, width: barW, height: barH * 2)),
                    with: .color(Color(.sRGB, red: r, green: g, blue: b, opacity: alpha))
                )
            }
        }

        // Loop ativo
        if let loop = deck.loop {
            let lx0 = secToX(loop.startSec)
            let lx1 = secToX(loop.endSec)
            let lw = max(4, lx1 - lx0)
            let loopCol: Color = loop.isSlipRoll ? .studioWarn : .studioAccent
            let rect = CGRect(x: lx0, y: 2, width: lw, height: h - 4)
            context.fill(Path(rect), with: .color(loopCol.opacity(0.24)))
            context.stroke(Path(rect.insetBy(dx: 0.5, dy: 0.5)), with: .color(loopCol), lineWidth: 1.2)
        }

        // Hot cues
        for hc in deck.hotCues {
            let hx = secToX(hc.sec)
            let hcColor = Color(hex: hc.color)
            var line = Path()
            line.move(to: CGPoint(x: hx, y: 2))
            line.addLine(to: CGPoint(x: hx, y: h))
            context.stroke(line, with: .color(hcColor.opacity(0.6)), lineWidth: 1)
            context.fill(Path(CGRect(x: hx - 1.5, y: 2, width: 3, height: 3)), with: .color(hcColor))
        }

        // Cue point principal (âmbar)
        if deck.trackId != nil {
            let cx = secToX(deck.cuePoint)
            var tri = Path()
            tri.move(to: CGPoint(x: cx - 3.5, y: h))
            tri.addLine(to: CGPoint(x: cx + 3.5, y: h))
            tri.addLine(to: CGPoint(x: cx, y: h - 5))
            tri.closeSubpath()
            context.fill(tri, with: .color(.studioCue))

            // Playhead 60fps
            var pLine = Path()
            pLine.move(to: CGPoint(x: playX, y: 0))
            pLine.addLine(to: CGPoint(x: playX, y: h))
            context.stroke(pLine, with: .color(accent.opacity(0.4)), lineWidth: 3.5)
            context.stroke(pLine, with: .color(.white), lineWidth: 1.8)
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

    @State private var isCueHeld = false
    @State private var deleteCueMode = false

    private var accent: Color {
        deck.id == .A ? .studioAccent : .studioDeckB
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
        .studioPanel(cornerRadius: 12, borderColor: accent.opacity(0.32))
        .overlay(alignment: .top) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(accent.opacity(0.75))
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
                        if deck.trackId != nil {
                            CamelotBadgeView(musicalKey: deck.musicalKey, compact: true)
                        }
                        Text(MusicMetadata.formatTimePrecise(livePos))
                            .studioMono(size: 13, weight: .bold)
                            .foregroundStyle(Color.studioFG)

                        Text("−\(MusicMetadata.formatTimePrecise(remaining))")
                            .studioMono(size: 11.5, weight: .medium)
                            .foregroundStyle(Color.studioSubtle)
                    }

                    HStack(spacing: 8) {
                        Text("CUE \(MusicMetadata.formatTimePrecise(deck.cuePoint))")
                            .studioMono(size: 10, weight: .medium)
                            .foregroundStyle(Color.studioSubtle)

                        if let drop = deck.drop {
                            HStack(spacing: 3) {
                                Image(systemName: "flame.fill")
                                    .font(.system(size: 9))
                                Text("DROP B\(drop)")
                                    .studioMono(size: 10, weight: .bold)
                            }
                            .foregroundStyle(Color.studioCue)
                        }

                        if let trick = deck.trickActive {
                            Text(trick == .backspin ? "BACKSPIN" : "BRAKE")
                                .studioMono(size: 10, weight: .bold)
                                .foregroundStyle(Color.studioWarn)
                        }
                    }
                }

                Spacer(minLength: 4)

                VStack(alignment: .trailing, spacing: 5) {
                    HStack(alignment: .firstTextBaseline, spacing: 3) {
                        Text(effectiveBpm > 0 ? String(format: "%.1f", effectiveBpm) : "---.-")
                            .studioMono(size: 18, weight: .bold)
                            .foregroundStyle(accent)

                        Text("BPM")
                            .studioMono(size: 9, weight: .semibold)
                            .foregroundStyle(Color.studioSubtle)
                    }

                    HStack(spacing: 4) {
                        Button {
                            console.setMasterDeck(deck.id)
                        } label: {
                            Text("MASTER")
                                .studioMono(size: 9.5, weight: .bold)
                                .foregroundStyle(isMaster ? Color.studioCue : Color.studioSubtle)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .fill(isMaster ? Color.studioCue.opacity(0.20) : Color.studioWell)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(isMaster ? Color.studioCue.opacity(0.65) : Color.studioLine, lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                        .disabled(!canPlay)

                        Button {
                            console.syncDeckToOther(deck.id)
                        } label: {
                            Text("SYNC")
                                .studioMono(size: 9.5, weight: .bold)
                                .foregroundStyle(isSyncedWithOther ? accent : Color.studioMuted)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .fill(isSyncedWithOther ? Color.studioRaised : Color.studioWell)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(isSyncedWithOther ? accent.opacity(0.55) : Color.studioLine, lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                        .disabled(!canPlay || otherDeck.trackId == nil)
                        .help("Sincronizar BPM com Deck \(otherDeck.id.rawValue)")
                    }
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .studioLCD(cornerRadius: 8)
        }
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
                        .studioMono(size: 9.5, weight: .semibold)
                        .foregroundStyle(Color.studioMuted)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(Color.studioWell)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(Color.studioLine, lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)
                .disabled(!canPlay)

                // Beat Jump (-8, -4, -1, +1, +4, +8)
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 3), count: 3), spacing: 3) {
                    ForEach(beatJumpSteps, id: \.self) { delta in
                        Button {
                            console.beatJump(deck.id, deltaBeats: delta)
                        } label: {
                            Text(delta > 0 ? "+\(Int(delta))" : "\(Int(delta))")
                                .studioMono(size: 9.5, weight: .semibold)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity)
                                .frame(height: 22)
                                .background(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .fill(Color.studioWell)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(Color.studioLine, lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                        .disabled(!canPlay)
                        .help("Saltar \(delta > 0 ? "+\(Int(delta))" : "\(Int(delta))") batidas")
                    }
                }
            }
            .frame(width: 126)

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
                    .studioMono(size: 9, weight: .bold)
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
                        .studioMono(size: 10, weight: .bold)
                        .foregroundStyle(abs(deck.pitchPct) > 0.05 ? accent : Color.studioFG)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 3)
                        .background(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .fill(Color.studioWell)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(abs(deck.pitchPct) > 0.05 ? accent.opacity(0.45) : Color.studioLine, lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)
                .disabled(!canPlay || deck.pitchPct == 0)
                .help("Zerar pitch (0.0%)")
            }
            .frame(width: 56)
        }
        .padding(.vertical, 2)
    }

    private var cueHoldButton: some View {
        let lit = canPlay
        return ZStack {
            Circle()
                .fill(
                    RadialGradient(
                        colors: [Color(hex: "#1D2638"), Color(hex: "#111622"), Color(hex: "#0B0E17")],
                        center: UnitPoint(x: 0.35, y: 0.30),
                        startRadius: 2,
                        endRadius: 28
                    )
                )
                .overlay(
                    Circle()
                        .strokeBorder(
                            isCueHeld ? Color.studioCue : Color.studioCue.opacity(lit ? 0.78 : 0.25),
                            lineWidth: 2
                        )
                )
                .shadow(color: isCueHeld ? Color.studioCue.opacity(0.55) : Color.studioCue.opacity(lit ? 0.22 : 0), radius: 7)

            Text("CUE")
                .studioMono(size: 10, weight: .bold)
                .foregroundStyle(Color.studioCue)
        }
        .frame(width: 48, height: 48)
        .scaleEffect(isCueHeld ? 0.94 : 1.0)
        .opacity(lit ? 1.0 : 0.35)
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
        Button {
            console.togglePlayDeck(deck.id)
        } label: {
            ZStack {
                Circle()
                    .fill(
                        RadialGradient(
                            colors: [Color(hex: "#1D2638"), Color(hex: "#111622"), Color(hex: "#0B0E17")],
                            center: UnitPoint(x: 0.35, y: 0.30),
                            startRadius: 2,
                            endRadius: 30
                        )
                    )
                    .overlay(
                        Circle()
                            .strokeBorder(
                                deck.playing ? Color.studioOK : Color.studioOK.opacity(canPlay ? 0.50 : 0.22),
                                lineWidth: 2
                            )
                    )
                    .shadow(color: deck.playing ? Color.studioOK.opacity(0.55) : .clear, radius: 9)

                Image(systemName: deck.playing ? "pause.fill" : "play.fill")
                    .font(.system(size: 17, weight: .bold))
                    .foregroundStyle(deck.playing ? Color.studioOK : Color.studioOK.opacity(0.85))
                    .offset(x: deck.playing ? 0 : 1)
            }
            .frame(width: 52, height: 52)
        }
        .buttonStyle(.plain)
        .disabled(!canPlay)
        .help(deck.playing ? "Pausar Deck \(deck.id.rawValue)" : "Tocar Deck \(deck.id.rawValue)")
    }

    // MARK: Loop & Slip Roll

    private var loopAndSlipRollPanel: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Label("AUTO LOOP", systemImage: "repeat")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)

                Spacer()

                Button("1/2×") {
                    console.halveLoop(deck.id)
                }
                .buttonStyle(.plain)
                .studioMono(size: 9.5, weight: .bold)
                .foregroundStyle(Color.studioWarn)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(RoundedRectangle(cornerRadius: 4).fill(Color.studioWarn.opacity(0.12)))
                .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(Color.studioWarn.opacity(0.40), lineWidth: 1))
                .disabled(deck.loop == nil)

                Button("2×") {
                    console.doubleLoop(deck.id)
                }
                .buttonStyle(.plain)
                .studioMono(size: 9.5, weight: .bold)
                .foregroundStyle(Color.studioOK)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(RoundedRectangle(cornerRadius: 4).fill(Color.studioOK.opacity(0.12)))
                .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(Color.studioOK.opacity(0.40), lineWidth: 1))
                .disabled(deck.loop == nil)

                if let loop = deck.loop {
                    Button {
                        console.clearLoop(deck.id)
                    } label: {
                        Text("SAIR (\(formatBeatLength(loop.beats))b)")
                            .studioMono(size: 9.5, weight: .bold)
                            .foregroundStyle(Color.studioWarn)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(RoundedRectangle(cornerRadius: 4).fill(Color.studioWarn.opacity(0.20)))
                            .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(Color.studioWarn.opacity(0.55), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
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
                            .studioMono(size: 10.5, weight: .bold)
                            .foregroundStyle(active ? accent : Color.studioFG)
                            .frame(maxWidth: .infinity)
                            .frame(height: 26)
                            .background(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .fill(active ? accent.opacity(0.22) : Color.studioPanel.opacity(0.85))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(active ? accent : Color.studioLine, lineWidth: 1)
                            )
                    }
                    .buttonStyle(.plain)
                    .disabled(!canPlay)
                }
            }

            // Slip Roll (segurar para travar roll e voltar sincronizado)
            HStack(spacing: 5) {
                Text("SLIP ROLL")
                    .studioMono(size: 9, weight: .bold)
                    .foregroundStyle(Color.studioWarn.opacity(0.85))
                    .frame(width: 58, alignment: .leading)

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
        .padding(9)
        .studioWell(cornerRadius: 10)
    }

    // MARK: 8-Slot Hot Cue Pad Grid

    private var hotCuePadGrid: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("HOT CUES (8 PADS)")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)

                Spacer()

                Button {
                    deleteCueMode.toggle()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: deleteCueMode ? "trash.fill" : "trash")
                            .font(.system(size: 9.5))
                        Text(deleteCueMode ? "MODO LIMPAR" : "LIMPAR")
                            .studioMono(size: 9, weight: .bold)
                    }
                    .foregroundStyle(deleteCueMode ? Color.studioBad : Color.studioSubtle)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(deleteCueMode ? Color.studioBad.opacity(0.18) : Color.clear)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(deleteCueMode ? Color.studioBad.opacity(0.55) : Color.clear, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
                .help("Ative para apagar Hot Cues ao clicar (ou use Shift+clique / clique direito)")
            }

            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 5), count: 4), spacing: 5) {
                ForEach(0..<8, id: \.self) { idx in
                    let hc = deck.hotCues.first { $0.index == idx }
                    let padColor = hc.map { Color(hex: $0.color) } ?? Color.studioSubtle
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
                                    .studioMono(size: 9, weight: .bold)
                                    .foregroundStyle(hc != nil ? padColor : Color.studioSubtle)
                                Spacer(minLength: 0)
                                if deleteCueMode && hc != nil {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 8, weight: .bold))
                                        .foregroundStyle(Color.studioBad)
                                }
                            }

                            Text(hc?.label ?? "DEFINIR")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundStyle(hc != nil ? Color.studioFG : Color.studioSubtle.opacity(0.75))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity, minHeight: 38, alignment: .leading)
                        .background(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .fill(
                                    hc != nil
                                        ? padColor.opacity(deleteCueMode ? 0.10 : 0.18)
                                        : Color.studioPanel.opacity(0.45)
                                )
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(
                                    deleteCueMode && hc != nil
                                        ? Color.studioBad.opacity(0.6)
                                        : (hc != nil ? padColor.opacity(0.55) : Color.studioLine),
                                    lineWidth: 1
                                )
                        )
                    }
                    .buttonStyle(.plain)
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
        .padding(9)
        .studioWell(cornerRadius: 10)
    }

    // MARK: Performance FX (Backspin & Vinyl Brake)

    private var performanceTricksRow: some View {
        HStack(spacing: 6) {
            let backspinActive = deck.trickActive == .backspin
            let brakeActive = deck.trickActive == .brake

            Button {
                console.triggerBackspin(deck.id)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "arrow.uturn.backward.circle.fill")
                        .font(.system(size: 13))
                    VStack(alignment: .leading, spacing: 0) {
                        Text("BACKSPIN")
                            .studioMono(size: 10, weight: .bold)
                        Text("SPINBACK")
                            .studioMono(size: 8, weight: .medium)
                            .opacity(0.8)
                    }
                    Spacer(minLength: 0)
                    if backspinActive {
                        Text("ATIVO")
                            .studioMono(size: 8.5, weight: .bold)
                    }
                }
                .foregroundStyle(Color(hex: "#FDBA74"))
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color(hex: "#F97316").opacity(backspinActive ? 0.34 : 0.14))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color(hex: "#F97316").opacity(backspinActive ? 0.95 : 0.45), lineWidth: backspinActive ? 1.5 : 1)
                )
            }
            .buttonStyle(.plain)
            .disabled(!canPlay)

            Button {
                console.triggerVinylBrake(deck.id)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "record.circle")
                        .font(.system(size: 13))
                    VStack(alignment: .leading, spacing: 0) {
                        Text("VINYL BRAKE")
                            .studioMono(size: 10, weight: .bold)
                        Text("FREIO VINIL")
                            .studioMono(size: 8, weight: .medium)
                            .opacity(0.8)
                    }
                    Spacer(minLength: 0)
                    if brakeActive {
                        Text("ATIVO")
                            .studioMono(size: 8.5, weight: .bold)
                    }
                }
                .foregroundStyle(Color.studioDeckB)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color.studioDeckB.opacity(brakeActive ? 0.34 : 0.14))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.studioDeckB.opacity(brakeActive ? 0.95 : 0.45), lineWidth: brakeActive ? 1.5 : 1)
                )
            }
            .buttonStyle(.plain)
            .disabled(!canPlay)
        }
    }

    // MARK: Sincronizar CUE / Loop com MixPlan

    private var mixPlanSyncFooter: some View {
        HStack(spacing: 6) {
            Text("SINCRONIZAR COM MIX:")
                .studioMono(size: 9, weight: .semibold)
                .foregroundStyle(Color.studioSubtle)

            Spacer(minLength: 4)

            Button("CUE → Entrada") {
                onPushCue(.cueIn)
            }
            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

            Button("CUE → Saída") {
                onPushCue(.cueOut)
            }
            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

            if let loop = deck.loop, !loop.isSlipRoll {
                Button {
                    onPushLoop()
                } label: {
                    Label("Salvar Loop", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
            }
        }
        .padding(.top, 4)
        .overlay(alignment: .top) {
            Divider().background(Color.studioLine)
        }
    }
}

private struct SlipRollPad: View {
    let label: String
    let active: Bool
    let enabled: Bool
    let onPress: () -> Void
    let onRelease: () -> Void

    @State private var isHeld = false

    var body: some View {
        VStack(spacing: 1) {
            Text(label)
                .studioMono(size: 10.5, weight: .bold)
            Text("SEGURAR")
                .studioMono(size: 7.5, weight: .medium)
                .foregroundStyle(Color.studioWarn.opacity(0.9))
        }
        .foregroundStyle(active || isHeld ? Color.studioWarn : Color.studioFG)
        .frame(maxWidth: .infinity)
        .frame(height: 30)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(active || isHeld ? Color.studioWarn.opacity(0.28) : Color.studioPanel.opacity(0.65))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(active || isHeld ? Color.studioWarn : Color.studioWarn.opacity(0.32), lineWidth: 1)
        )
        .opacity(enabled ? 1.0 : 0.35)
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
            .studioMono(size: 9, weight: .bold)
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
                Text("SOUND COLOR FX")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                Text(activeItem?.label ?? "FILTER")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioFX)
            }

            HStack(spacing: 4) {
                ForEach(colorFxItems) { item in
                    let active = console.state.colorFxType == item.type
                    Button(item.label) {
                        console.setColorFxType(item.type)
                    }
                    .buttonStyle(.plain)
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(active ? Color.studioFX : Color.studioMuted)
                    .frame(maxWidth: .infinity)
                    .frame(height: 24)
                    .background(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(active ? Color.studioFX.opacity(0.24) : Color.studioPanel.opacity(0.7))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(active ? Color.studioFX : Color.studioLine, lineWidth: 1)
                    )
                    .help(item.hint)
                }
            }
        }
        .padding(8)
        .studioWell(cornerRadius: 8)
    }

    // MARK: 3. Faders de Canal + VU Meters (Deck A, Master, Deck B)

    private var fadersAndVuBridge: some View {
        HStack(alignment: .center, spacing: 8) {
            VStack(spacing: 4) {
                Text("CH A")
                    .studioMono(size: 9.5, weight: .bold)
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
                    enabled: true
                )

                Text("\(Int((deckA.fader * 100).rounded()))%")
                    .studioMono(size: 9.5, weight: .medium)
                    .foregroundStyle(Color.studioSubtle)
            }
            .frame(maxWidth: .infinity)

            // Ponte VU Estéreo: Deck A | Master | Deck B
            HStack(spacing: 8) {
                vuChannelColumn(label: "A", color: .studioAccent, left: console.vuA.0, right: console.vuA.1)
                vuChannelColumn(label: "MST", color: .studioOK, left: console.vuMaster.0, right: console.vuMaster.1)
                vuChannelColumn(label: "B", color: .studioDeckB, left: console.vuB.0, right: console.vuB.1)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color(hex: "#04060A"))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )

            VStack(spacing: 4) {
                Text("CH B")
                    .studioMono(size: 9.5, weight: .bold)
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
                    enabled: true
                )

                Text("\(Int((deckB.fader * 100).rounded()))%")
                    .studioMono(size: 9.5, weight: .medium)
                    .foregroundStyle(Color.studioSubtle)
            }
            .frame(maxWidth: .infinity)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 9)
        .studioWell(cornerRadius: 8)
    }

    private func vuChannelColumn(label: String, color: Color, left: Float, right: Float) -> some View {
        VStack(spacing: 4) {
            VUMeterView(left: left, right: right, orientation: .vertical)
                .frame(width: 14, height: 96)

            Text(label)
                .studioMono(size: 8.5, weight: .bold)
                .foregroundStyle(color)
        }
    }

    // MARK: 4. Unidade Beat FX

    private var beatFxSection: some View {
        VStack(spacing: 7) {
            HStack {
                Label("BEAT FX", systemImage: "sparkles")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioFX)

                Spacer()

                HStack(spacing: 3) {
                    ForEach(BeatFxTarget.allCases) { target in
                        let selected = console.state.beatFxTarget == target
                        Button(target == .MASTER ? "MST" : target.rawValue) {
                            console.setBeatFxTarget(target)
                        }
                        .buttonStyle(.plain)
                        .studioMono(size: 9, weight: .bold)
                        .foregroundStyle(selected ? Color.studioAccent : Color.studioSubtle)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2.5)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(selected ? Color.studioAccent.opacity(0.22) : Color.clear)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(selected ? Color.studioAccent.opacity(0.55) : Color.clear, lineWidth: 1)
                        )
                    }
                }
            }

            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 3), spacing: 4) {
                ForEach(beatFxItems) { item in
                    let selected = console.state.beatFxType == item.type
                    Button(item.label) {
                        console.setBeatFxType(item.type)
                    }
                    .buttonStyle(.plain)
                    .studioMono(size: 9.5, weight: .semibold)
                    .foregroundStyle(selected ? Color.studioFG : Color.studioSubtle)
                    .frame(maxWidth: .infinity)
                    .frame(height: 24)
                    .background(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(selected ? Color.studioRaised : Color.studioPanel.opacity(0.55))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(selected ? Color.studioFX.opacity(0.65) : Color.studioLine, lineWidth: 1)
                    )
                }
            }

            HStack(spacing: 6) {
                HStack(spacing: 2) {
                    ForEach(beatFxFractions, id: \.self) { beats in
                        let selected = abs(console.state.beatFxBeats - beats) < 0.01
                        Button(formatBeatLength(beats)) {
                            console.setBeatFxBeats(beats)
                        }
                        .buttonStyle(.plain)
                        .studioMono(size: 9, weight: selected ? .bold : .medium)
                        .foregroundStyle(selected ? Color.studioAccent : Color.studioSubtle)
                        .padding(.horizontal, 5)
                        .frame(height: 22)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(selected ? Color.studioRaised : Color.studioPanel.opacity(0.4))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(selected ? Color.studioAccent.opacity(0.55) : Color.studioLine, lineWidth: 1)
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
                            .font(.system(size: 10))
                        Text(console.state.beatFxOn ? "ON" : "OFF")
                            .studioMono(size: 10.5, weight: .bold)
                    }
                    .foregroundStyle(console.state.beatFxOn ? Color(hex: "#0A0D14") : Color.studioMuted)
                    .padding(.horizontal, 10)
                    .frame(height: 30)
                    .background(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(console.state.beatFxOn ? Color.studioFX : Color.studioPanel)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .strokeBorder(console.state.beatFxOn ? Color.studioFX : Color.studioLineStrong, lineWidth: 1)
                    )
                    .shadow(color: console.state.beatFxOn ? Color.studioFX.opacity(0.65) : .clear, radius: 8)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(9)
        .studioWell(cornerRadius: 8)
    }

    // MARK: 5. Crossfader + Curva + Auto-Fade

    private var crossfaderSection: some View {
        VStack(spacing: 7) {
            HStack {
                Label("CROSSFADER", systemImage: "arrow.left.arrow.right")
                    .studioMono(size: 9.5, weight: .bold)
                    .foregroundStyle(Color.studioSubtle)

                Spacer()

                HStack(spacing: 3) {
                    ForEach(CrossfaderCurve.allCases) { curve in
                        let selected = console.state.crossfaderCurve == curve
                        Button(curve.rawValue.uppercased()) {
                            console.setCrossfaderCurve(curve)
                        }
                        .buttonStyle(.plain)
                        .studioMono(size: 8.5, weight: .bold)
                        .foregroundStyle(selected ? Color.studioFG : Color.studioSubtle)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(selected ? Color.studioRaised : Color.clear)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .strokeBorder(selected ? Color.studioLineStrong : Color.clear, lineWidth: 1)
                        )
                    }
                }
            }

            HStack(spacing: 8) {
                Button("A") {
                    console.setCrossfader(-1)
                }
                .buttonStyle(.plain)
                .studioMono(size: 10.5, weight: .bold)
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
                .buttonStyle(.plain)
                .studioMono(size: 10.5, weight: .bold)
                .foregroundStyle(Color.studioDeckB)
            }

            HStack(spacing: 5) {
                Button("← A") {
                    console.autoFadeTo(-1, durationSec: 4.0)
                }
                .buttonStyle(.plain)
                .studioMono(size: 9.5, weight: .bold)
                .foregroundStyle(Color.studioAccent)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.studioPanel.opacity(0.75)))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(Color.studioAccent.opacity(0.32), lineWidth: 1))

                Button("CENTRO") {
                    console.setCrossfader(0)
                }
                .buttonStyle(.plain)
                .studioMono(size: 9.5, weight: .semibold)
                .foregroundStyle(Color.studioMuted)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.studioPanel.opacity(0.75)))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(Color.studioLine, lineWidth: 1))

                Button("B →") {
                    console.autoFadeTo(1, durationSec: 4.0)
                }
                .buttonStyle(.plain)
                .studioMono(size: 9.5, weight: .bold)
                .foregroundStyle(Color.studioDeckB)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.studioPanel.opacity(0.75)))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(Color.studioDeckB.opacity(0.32), lineWidth: 1))
            }
        }
        .padding(9)
        .studioWell(cornerRadius: 8)
    }

    // MARK: 6. DJ Sampler + Volume Master

    private var samplerAndMasterSection: some View {
        HStack(spacing: 8) {
            Button {
                console.triggerNoiseRiser(beats: 4)
            } label: {
                VStack(spacing: 1) {
                    Text("NOISE RISER (4b)")
                        .studioMono(size: 9.5, weight: .bold)
                    Text("SAMPLER")
                        .studioMono(size: 8, weight: .medium)
                        .opacity(0.75)
                }
                .foregroundStyle(Color.studioFX)
                .frame(maxWidth: .infinity)
                .frame(height: 36)
                .background(RoundedRectangle(cornerRadius: 7).fill(Color.studioFX.opacity(0.14)))
                .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Color.studioFX.opacity(0.45), lineWidth: 1))
            }
            .buttonStyle(.plain)
            .help("Disparar Noise Riser sincronizado em 4 batidas")

            Button {
                console.triggerSubDrop()
            } label: {
                VStack(spacing: 1) {
                    Text("SUB DROP 808")
                        .studioMono(size: 9.5, weight: .bold)
                    Text("IMPACTO")
                        .studioMono(size: 8, weight: .medium)
                        .opacity(0.75)
                }
                .foregroundStyle(Color(hex: "#A5B4FC"))
                .frame(maxWidth: .infinity)
                .frame(height: 36)
                .background(RoundedRectangle(cornerRadius: 7).fill(Color(hex: "#6366F1").opacity(0.15)))
                .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Color(hex: "#6366F1").opacity(0.48), lineWidth: 1))
            }
            .buttonStyle(.plain)
            .help("Disparar Sub Drop 808 no downbeat")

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
        .studioWell(cornerRadius: 8)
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
                    .studioMono(size: 10, weight: .bold)
                    .foregroundStyle(accent)

                Button {
                    console.resetDeckEQ(deck.id)
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(isDirty ? Color.studioFG : Color.studioSubtle.opacity(0.45))
                }
                .buttonStyle(.plain)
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
                    .studioMono(size: 8.5, weight: .bold)
                    .foregroundStyle(killed ? Color.studioBad : Color.studioSubtle)
                    .frame(width: 30, height: 20)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(killed ? Color.studioBad.opacity(0.24) : Color.studioWell)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(killed ? Color.studioBad : Color.studioLine, lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .help("Cortar totalmente \(band.rawValue.uppercased()) do Deck \(deck.id.rawValue)")
        }
        .frame(height: 42)
    }
}

// MARK: - Controles Físicos Customizados (Faders Verticais & Crossfader)

private struct VerticalHardwareFader: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let defaultValue: Double
    let accent: Color
    let showCenterTick: Bool
    let inverted: Bool
    let height: CGFloat
    let enabled: Bool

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
                // Canaleta do fader
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(Color(hex: "#05070B"))
                    .frame(width: 6, height: trackH + 6)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.08), lineWidth: 1)
                    )

                if showCenterTick {
                    Rectangle()
                        .fill(Color.white.opacity(0.32))
                        .frame(width: 22, height: 1)
                        .position(x: geo.size.width / 2, y: 8 + trackH * 0.5)
                }

                // Cap metálico deslizante
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(hex: "#2B3448"), Color(hex: "#1A202E")],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .frame(width: 26, height: capH)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.22), lineWidth: 1)
                    )
                    .overlay {
                        Rectangle()
                            .fill(accent)
                            .frame(width: 16, height: 2)
                    }
                    .shadow(color: .black.opacity(0.65), radius: 3, y: 1)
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
                    .fill(Color(hex: "#05070B"))
                    .frame(height: 6)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.08), lineWidth: 1)
                    )

                Rectangle()
                    .fill(Color.white.opacity(0.28))
                    .frame(width: 1, height: 18)
                    .position(x: geo.size.width / 2, y: geo.size.height / 2)

                RoundedRectangle(cornerRadius: 3, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(hex: "#2D374C"), Color(hex: "#19202E")],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(width: 14, height: 22)
                    .overlay(
                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.24), lineWidth: 1)
                    )
                    .overlay {
                        Rectangle()
                            .fill(Color.studioFG)
                            .frame(width: 2, height: 14)
                    }
                    .shadow(color: .black.opacity(0.65), radius: 3, y: 1)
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

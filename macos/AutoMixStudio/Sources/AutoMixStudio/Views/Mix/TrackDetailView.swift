import AutoMixCore
import SwiftUI

public struct TrackDetailView: View {
    public let store: StudioStore
    public let index: Int

    @State private var newLoopStart: Int = 16
    @State private var newLoopLen: Int = 4
    @State private var newLoopRepeats: Int = 2
    @State private var newLoopMode: LoopMode = .repeat

    @State private var newCutFrom: Int = 32
    @State private var newCutTo: Int = 48

    @State private var draftGainDb: Double = 0.0
    @State private var isEditingGain = false

    public init(store: StudioStore, index: Int) {
        self.store = store
        self.index = index
    }

    private static let highlightLabels: [String: String] = [
        "buildup_to_drop": "Subida + Drop",
        "main_drop": "Drop Principal",
        "peak_chorus": "Refrão / Pico",
        "peak_energy": "Máxima Energia",
    ]

    private static let loopCandidateLabels: [LoopCandidateKind: String] = [
        .instrumental_groove: "Groove Instrumental",
        .vocal_hook: "Hook Vocal",
        .buildup_groove: "Groove de Subida",
    ]

    private var entry: PlanTrackEntry? {
        guard let plan = store.plan, plan.tracks.indices.contains(index) else { return nil }
        return plan.tracks[index]
    }

    private var totalTracks: Int {
        store.plan?.tracks.count ?? 0
    }

    private var summary: TrackSummary? {
        guard let tid = entry?.trackId else { return nil }
        return store.tracks.first { $0.trackId == tid }
    }

    private var waveform: TrackWaveformData? {
        guard let tid = entry?.trackId else { return nil }
        return store.waveformCache[tid]
    }

    public var body: some View {
        if let entry {
            let lastBeat = max(entry.cueOut, max(summary?.beatsCount ?? 0, entry.totalBeats) - 1)
            let trackIssues = AuditTranslator.issuesFor(store.audit, target: "track:\(entry.id)")
            let trackAudioURL = entry.trackId.map { store.api.trackAudioURL(trackId: $0).absoluteString }
            let isPlayingThis = store.audioEngine.playing && trackAudioURL != nil && store.playingUrl == trackAudioURL
            let playheadSec: Double = (trackAudioURL != nil && store.playingUrl == trackAudioURL)
                ? store.audioEngine.currentTime
                : 0
            let highlights = (entry.highlights?.isEmpty == false ? entry.highlights : summary?.highlights) ?? []
            let loopCandidates = (entry.loopCandidates?.isEmpty == false ? entry.loopCandidates : summary?.loopCandidates) ?? []
            let cueInCandidates = waveform?.cueInCandidates ?? summary?.cueInCandidates ?? []
            let cueOutCandidates = waveform?.cueOutCandidates ?? summary?.cueOutCandidates ?? []

            VStack(alignment: .leading, spacing: 20) {
                headerCard(entry: entry, isPlayingThis: isPlayingThis)

                if store.audit != nil && !trackIssues.isEmpty {
                    AuditIssueListView(issues: trackIssues, okText: "")
                }

                waveformSection(entry: entry, playheadSec: playheadSec)

                cueAndToneSection(
                    entry: entry,
                    lastBeat: lastBeat,
                    cueInCandidates: cueInCandidates,
                    cueOutCandidates: cueOutCandidates,
                    highlights: highlights
                )

                loopsSection(entry: entry, loopCandidates: loopCandidates)

                cutsSection(entry: entry)

                fxSection(entry: entry)
            }
            .onAppear { syncLocalDefaults(for: entry) }
            .onChange(of: entry.id) { _, _ in syncLocalDefaults(for: entry) }
            .onChange(of: entry.gainDb) { _, next in
                if !isEditingGain { draftGainDb = next }
            }
            .task(id: entry.trackId) {
                if let tid = entry.trackId, store.waveformCache[tid] == nil {
                    _ = await store.loadWaveform(tid)
                }
            }
        }
    }

    // MARK: - Header

    @ViewBuilder
    private func headerCard(entry: PlanTrackEntry, isPlayingThis: Bool) -> some View {
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    BadgePill("Faixa \(index + 1) / \(totalTracks)", color: .studioAccent)
                    CamelotBadgeView(musicalKey: entry.key, subtitle: summary?.keyName)
                    BadgePill(String(format: "%.1f BPM", entry.bpm), color: .studioFG)
                    Text(String(format: "%.1f LUFS", entry.lufs))
                        .studioMono(size: 11.5)
                        .foregroundStyle(Color.studioMuted)
                    if let drop = entry.drop {
                        BadgePill("Drop B\(drop)", color: .studioCue, icon: "flame.fill")
                    }
                }

                Text(entry.name)
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                    .lineLimit(2)

                let keyDesc = (summary?.keyName).flatMap { $0.isEmpty ? nil : "\($0) · " } ?? ""
                Text("\(keyDesc)toca \(MusicMetadata.formatTime(entry.playableSec)) de \(MusicMetadata.formatTime(entry.durationSec))")
                    .studioMono(size: 11.5)
                    .foregroundStyle(Color.studioSubtle)
            }

            Spacer()

            HStack(spacing: 8) {
                if let summary {
                    Button {
                        sendToDeck(.A, track: summary, cueInSec: entry.cueInSec)
                    } label: {
                        Label("Deck A", systemImage: "record.circle")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                    .help("Carregar faixa no Deck A da Mesa de DJ")

                    Button {
                        sendToDeck(.B, track: summary, cueInSec: entry.cueInSec)
                    } label: {
                        Label("Deck B", systemImage: "record.circle")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                    .help("Carregar faixa no Deck B da Mesa de DJ")
                }

                Button {
                    if isPlayingThis {
                        store.audioEngine.pause()
                    } else if let summary {
                        store.playTrack(summary, at: entry.cueInSec)
                    }
                } label: {
                    Label(isPlayingThis ? "Pausar" : "Ouvir da entrada", systemImage: isPlayingThis ? "pause.fill" : "play.fill")
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
                .disabled(summary == nil)
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Waveform

    @ViewBuilder
    private func waveformSection(entry: PlanTrackEntry, playheadSec: Double) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Clique em qualquer ponto da forma de onda para ouvir no Player.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioMuted)

                Spacer()

                HStack(spacing: 10) {
                    ForEach(SectionLabel.allCases, id: \.self) { label in
                        if let meta = MusicMetadata.sectionMeta[label] {
                            HStack(spacing: 4) {
                                RoundedRectangle(cornerRadius: 2, style: .continuous)
                                    .fill(Color(hex: meta.color))
                                    .frame(width: 7, height: 7)
                                Text(meta.label)
                                    .studioMono(size: 9.5)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                        }
                    }
                }
            }

            if let wf = waveform {
                let loopRanges: [(Double, Double)] = entry.loops.map { lp in
                    (beatToSec(lp.atBeat, wf: wf, bpm: entry.bpm), beatToSec(lp.atBeat + lp.lengthBeats, wf: wf, bpm: entry.bpm))
                }
                let downbeatSecs: [Double] = wf.downbeats.compactMap { bIdx in
                    guard wf.beats.indices.contains(bIdx) else { return nil }
                    return wf.beats[bIdx]
                }

                WaveformCanvasView(
                    waveform: wf.waveform,
                    duration: max(0.1, wf.duration),
                    currentTime: playheadSec,
                    beats: wf.beats,
                    downbeats: downbeatSecs,
                    sections: wf.sections,
                    dropBeat: wf.drop ?? entry.drop,
                    cueInSec: entry.cueInSec,
                    cueOutSec: entry.cueOutSec,
                    loopRanges: loopRanges,
                    height: 186,
                    onSeek: { sec in
                        if let summary {
                            store.playTrack(summary, at: sec)
                        }
                    }
                )
            } else {
                HStack {
                    Spacer()
                    if summary != nil {
                        ProgressView()
                            .controlSize(.small)
                        Text("Carregando forma de onda RGB…")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Color.studioSubtle)
                    } else {
                        Text("Esta música não está na biblioteca.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Color.studioSubtle)
                    }
                    Spacer()
                }
                .frame(height: 186)
                .studioWell(cornerRadius: 10)
            }
        }
    }

    // MARK: - Cue In / Cue Out / Pitch / Gain / Highlights

    @ViewBuilder
    private func cueAndToneSection(
        entry: PlanTrackEntry,
        lastBeat: Int,
        cueInCandidates: [Int],
        cueOutCandidates: [Int],
        highlights: [HighlightSegment]
    ) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 16) {
                CueNudgeControl(
                    title: "Entrada (Cue In)",
                    accent: .studioAccent,
                    beat: entry.cueIn,
                    seconds: entry.cueInSec,
                    minBeat: 0,
                    maxBeat: max(0, entry.cueOut - 8),
                    candidates: cueInCandidates,
                    onSelectBeat: { next in
                        Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cueIn: next)) }
                    }
                )

                CueNudgeControl(
                    title: "Saída (Cue Out)",
                    accent: .studioDeckB,
                    beat: entry.cueOut,
                    seconds: entry.cueOutSec,
                    minBeat: entry.cueIn + 8,
                    maxBeat: lastBeat,
                    candidates: cueOutCandidates,
                    onSelectBeat: { next in
                        Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cueOut: next)) }
                    }
                )
            }

            Divider().background(Color.studioLine)

            // Pitch Shift (-6..+6 st) & Gain (-12..+6 dB)
            HStack(alignment: .top, spacing: 24) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Ajuste de tom (Semitons)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(entry.pitchShiftSemitones == 0 ? "Original (0 st)" : "\(entry.pitchShiftSemitones > 0 ? "+" : "")\(entry.pitchShiftSemitones) st")
                            .studioMono(size: 11.5, weight: .semibold)
                            .foregroundStyle(entry.pitchShiftSemitones == 0 ? Color.studioFG : Color.studioCue)
                    }

                    HStack(spacing: 6) {
                        Button("−1") {
                            let next = max(-6, entry.pitchShiftSemitones - 1)
                            Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(pitchShiftSemitones: next)) }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                        .disabled(entry.pitchShiftSemitones <= -6)

                        ForEach([-2, -1, 0, 1, 2], id: \.self) { st in
                            let active = entry.pitchShiftSemitones == st
                            Button(st == 0 ? "0" : (st > 0 ? "+\(st)" : "\(st)")) {
                                Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(pitchShiftSemitones: st)) }
                            }
                            .buttonStyle(StudioButtonStyle(variant: active ? .primary : .secondary, size: .sm))
                        }

                        Button("+1") {
                            let next = min(6, entry.pitchShiftSemitones + 1)
                            Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(pitchShiftSemitones: next)) }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                        .disabled(entry.pitchShiftSemitones >= 6)

                        Stepper(
                            "",
                            value: Binding(
                                get: { entry.pitchShiftSemitones },
                                set: { next in
                                    let clamped = max(-6, min(6, next))
                                    if clamped != entry.pitchShiftSemitones {
                                        Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(pitchShiftSemitones: clamped)) }
                                    }
                                }
                            ),
                            in: -6...6
                        )
                        .labelsHidden()
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Ganho da faixa (dB)")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Text(String(format: "%+.1f dB", draftGainDb))
                            .studioMono(size: 11.5, weight: .semibold)
                            .foregroundStyle(abs(draftGainDb) < 0.05 ? Color.studioFG : Color.studioAccent)
                    }

                    HStack(spacing: 10) {
                        Slider(value: $draftGainDb, in: -12.0...6.0, step: 0.5) { editing in
                            isEditingGain = editing
                            if !editing && abs(draftGainDb - entry.gainDb) > 0.01 {
                                let committed = draftGainDb
                                Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(gainDb: committed)) }
                            }
                        }
                        .tint(.studioAccent)

                        Button("0 dB") {
                            draftGainDb = 0.0
                            Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(gainDb: 0.0)) }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                        .disabled(abs(entry.gainDb) < 0.05)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            if !highlights.isEmpty {
                Divider().background(Color.studioLine)

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Seleção rápida de trecho (Highlights detectados)", systemImage: "sparkles")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color.studioMuted)
                        Spacer()
                        Button("Usar música inteira") {
                            Task {
                                await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cueIn: 0, cueOut: lastBeat))
                            }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                    }

                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 8)], spacing: 8) {
                        ForEach(Array(highlights.prefix(4).enumerated()), id: \.offset) { _, hl in
                            let active = entry.cueIn == hl.startBeat && entry.cueOut == hl.endBeat
                            HStack(spacing: 6) {
                                Button {
                                    let clampedOut = min(lastBeat, max(hl.startBeat + 8, hl.endBeat))
                                    Task {
                                        await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cueIn: hl.startBeat, cueOut: clampedOut))
                                    }
                                } label: {
                                    HStack(spacing: 6) {
                                        Text(Self.highlightLabels[hl.label] ?? hl.label)
                                            .font(.system(size: 12, weight: .medium))
                                            .foregroundStyle(Color.studioFG)
                                        Text("B\(hl.startBeat)→B\(hl.endBeat)")
                                            .studioMono(size: 10.5)
                                            .foregroundStyle(Color.studioSubtle)
                                        Text("\(Int((hl.score * 100).rounded()))%")
                                            .studioMono(size: 10, weight: .semibold)
                                            .foregroundStyle(Color.studioAccent)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                }
                                .buttonStyle(.plain)

                                if let summary {
                                    Button {
                                        let sec = beatToSec(Double(hl.startBeat), wf: waveform, bpm: entry.bpm)
                                        store.playTrack(summary, at: sec)
                                    } label: {
                                        Image(systemName: "play.fill")
                                            .font(.system(size: 10))
                                            .foregroundStyle(Color.studioAccent)
                                            .frame(width: 24, height: 24)
                                    }
                                    .buttonStyle(.plain)
                                    .help("Ouvir início deste highlight")
                                }
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(active ? Color.studioAccentSoft : Color.studioWell.opacity(0.85))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .strokeBorder(active ? Color.studioAccent.opacity(0.6) : Color.studioLine, lineWidth: 1)
                            )
                        }
                    }
                }
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Loops & Candidatos

    @ViewBuilder
    private func loopsSection(entry: PlanTrackEntry, loopCandidates: [LoopCandidate]) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Loops & Repetições nesta música", systemImage: "repeat")
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("\(entry.loops.count) agendado(s)")
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioSubtle)
            }

            if entry.loops.isEmpty {
                Text("Nenhum loop solo agendado. Escolha um groove detectado ou adicione abaixo.")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 8)], alignment: .leading, spacing: 8) {
                    ForEach(Array(entry.loops.enumerated()), id: \.offset) { idx, lp in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(Color.studioAccent)
                                .frame(width: 6, height: 6)
                            Text(MusicMetadata.loopModeLabels[lp.mode] ?? lp.mode.rawValue)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                                .lineLimit(1)
                            Text("B\(Int(lp.atBeat)) · \(Int(lp.lengthBeats))b ×\(lp.repeats)")
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            if let summary {
                                Button {
                                    let sec = beatToSec(lp.atBeat, wf: waveform, bpm: entry.bpm)
                                    store.playTrack(summary, at: sec)
                                } label: {
                                    Image(systemName: "play.fill")
                                        .font(.system(size: 10))
                                        .foregroundStyle(Color.studioAccent)
                                }
                                .buttonStyle(.plain)
                                .help("Ouvir trecho do loop")
                            }
                            Button {
                                var next = entry.loops
                                next.remove(at: idx)
                                Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(loops: next)) }
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            .buttonStyle(.plain)
                            .help("Remover loop")
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .studioWell(cornerRadius: 8, borderColor: Color.studioAccent.opacity(0.28))
                    }
                }
            }

            if !loopCandidates.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Grooves detectados (clique para aplicar ou pré-ouvir):")
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color.studioSubtle)

                    HStack(spacing: 6) {
                        ForEach(Array(loopCandidates.prefix(4).enumerated()), id: \.offset) { _, cand in
                            HStack(spacing: 4) {
                                Button {
                                    let newLoop = LoopSpec(
                                        atBeat: Double(cand.startBeat),
                                        lengthBeats: Double(cand.lengthBeats),
                                        repeats: 2,
                                        mode: cand.kind == .buildup_groove ? .ramp_hpf : .repeat,
                                        role: cand.kind == .buildup_groove ? .buildup_roll : .solo_hook
                                    )
                                    Task {
                                        await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(loops: entry.loops + [newLoop]))
                                    }
                                } label: {
                                    Text("+ \(Self.loopCandidateLabels[cand.kind] ?? cand.kind.rawValue) (B\(cand.startBeat), \(cand.lengthBeats)b)")
                                        .font(.system(size: 11))
                                        .foregroundStyle(Color.studioMuted)
                                }
                                .buttonStyle(.plain)

                                if let summary {
                                    Button {
                                        let sec = beatToSec(Double(cand.startBeat), wf: waveform, bpm: entry.bpm)
                                        store.playTrack(summary, at: sec)
                                    } label: {
                                        Image(systemName: "play.circle")
                                            .font(.system(size: 11))
                                            .foregroundStyle(Color.studioAccent)
                                    }
                                    .buttonStyle(.plain)
                                    .help("Pré-ouvir groove em B\(cand.startBeat)")
                                }
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .studioWell(cornerRadius: 6)
                        }
                    }
                }
            }

            Divider().background(Color.studioLine)

            // Adicionar Loop manual
            HStack(alignment: .bottom, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Batida início")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    HStack(spacing: 4) {
                        TextField("", value: $newLoopStart, format: .number)
                            .textFieldStyle(.plain)
                            .studioMono(size: 12)
                            .frame(width: 60)
                            .studioFieldChrome()
                        Stepper("", value: $newLoopStart, in: entry.cueIn...max(entry.cueIn, entry.cueOut - 4), step: 4)
                            .labelsHidden()
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Tamanho")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    Picker("", selection: $newLoopLen) {
                        ForEach([1, 2, 4, 8, 16], id: \.self) { n in
                            Text("\(n) batida\(n > 1 ? "s" : "")").tag(n)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 110)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Repetições")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    Picker("", selection: $newLoopRepeats) {
                        ForEach([2, 3, 4, 6, 8], id: \.self) { r in
                            Text("×\(r)").tag(r)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 72)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Modo")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    Picker("", selection: $newLoopMode) {
                        ForEach(LoopMode.allCases) { m in
                            Text(MusicMetadata.loopModeLabels[m] ?? m.rawValue).tag(m)
                        }
                    }
                    .labelsHidden()
                    .frame(minWidth: 160)
                }

                Spacer()

                Button("+ Loop") {
                    let clampedBeat = max(entry.cueIn, min(max(entry.cueIn, entry.cueOut - newLoopLen), newLoopStart))
                    let spec = LoopSpec(
                        atBeat: Double(clampedBeat),
                        lengthBeats: Double(newLoopLen),
                        repeats: newLoopRepeats,
                        mode: newLoopMode,
                        role: newLoopMode == .roll_halving ? .buildup_roll : .solo_hook
                    )
                    Task {
                        await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(loops: entry.loops + [spec]))
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Cortes Internos

    @ViewBuilder
    private func cutsSection(entry: PlanTrackEntry) -> some View {
        let canAddCut = newCutTo - newCutFrom >= 4 && newCutFrom > entry.cueIn && newCutTo < entry.cueOut

        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Cortes Internos (pular trechos parados)", systemImage: "scissors")
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Text("\(entry.cuts.count) corte(s)")
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioSubtle)
            }

            if entry.cuts.isEmpty {
                Text("Nenhum corte interno. Pule breakdowns ou pontes longas alinhando exatamente no compasso.")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 8)], alignment: .leading, spacing: 8) {
                    ForEach(Array(entry.cuts.enumerated()), id: \.offset) { idx, cut in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(Color.studioDeckB)
                                .frame(width: 6, height: 6)
                            Text("B\(cut.startBeat) → B\(cut.endBeat)")
                                .studioMono(size: 11.5, weight: .semibold)
                                .foregroundStyle(Color.studioFG)
                            Text("(\(cut.endBeat - cut.startBeat)b)")
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioSubtle)
                            if let reason = cut.reason, !reason.isEmpty {
                                Text("· \(reason)")
                                    .font(.system(size: 11))
                                    .foregroundStyle(Color.studioSubtle)
                                    .lineLimit(1)
                            }
                            Spacer()
                            Button {
                                var next = entry.cuts
                                next.remove(at: idx)
                                Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cuts: next)) }
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            .buttonStyle(.plain)
                            .help("Remover corte")
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .studioWell(cornerRadius: 8, borderColor: Color.studioDeckB.opacity(0.30))
                    }
                }
            }

            Divider().background(Color.studioLine)

            HStack(alignment: .bottom, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Pular da batida")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    HStack(spacing: 4) {
                        TextField("", value: $newCutFrom, format: .number)
                            .textFieldStyle(.plain)
                            .studioMono(size: 12)
                            .frame(width: 64)
                            .studioFieldChrome()
                        Stepper("", value: $newCutFrom, in: (entry.cueIn + 4)...max(entry.cueIn + 4, entry.cueOut - 8), step: 4)
                            .labelsHidden()
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Até a batida")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                    HStack(spacing: 4) {
                        TextField("", value: $newCutTo, format: .number)
                            .textFieldStyle(.plain)
                            .studioMono(size: 12)
                            .frame(width: 64)
                            .studioFieldChrome()
                        Stepper("", value: $newCutTo, in: (newCutFrom + 4)...max(newCutFrom + 4, entry.cueOut - 4), step: 4)
                            .labelsHidden()
                    }
                }

                Spacer()

                Button("+ Adicionar corte") {
                    guard canAddCut else { return }
                    let cut = BeatCut(startBeat: newCutFrom, endBeat: newCutTo, reason: "corte manual")
                    let next = (entry.cuts + [cut]).sorted { $0.startBeat < $1.startBeat }
                    Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(cuts: next)) }
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                .disabled(!canAddCut)
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Efeitos na Faixa

    @ViewBuilder
    private func fxSection(entry: PlanTrackEntry) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Efeitos nesta música", systemImage: "wand.and.stars")
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(Color.studioFG)

                Spacer()

                if let summary {
                    Button {
                        store.openFxForTrack(summary.trackId)
                    } label: {
                        Label("Abrir FX Lab", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                }
            }

            if entry.fx.isEmpty {
                Text("Nenhum efeito agendado nesta faixa.")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 8)], alignment: .leading, spacing: 8) {
                    ForEach(Array(entry.fx.enumerated()), id: \.offset) { idx, fx in
                        let meta = MusicMetadata.effectMeta[fx.kind]
                        let dotColor = Color(hex: meta?.color ?? "#A78BFA")
                        HStack(spacing: 6) {
                            Circle()
                                .fill(dotColor)
                                .frame(width: 7, height: 7)
                            Text(meta?.title ?? fx.kind.rawValue)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                                .lineLimit(1)
                            Text("B\(Int(fx.atBeat)) · \(Int(fx.durationBeats))b")
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Button {
                                var next = entry.fx
                                next.remove(at: idx)
                                Task { await store.updatePlanTrack(index, patch: UpdatePlanTrackPatch(fx: next)) }
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            .buttonStyle(.plain)
                            .help("Remover efeito")
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .studioWell(cornerRadius: 8)
                    }
                }
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Helpers

    private func sendToDeck(_ deck: DeckId, track: TrackSummary, cueInSec: Double) {
        let wf = store.waveformCache[track.trackId]
        Task {
            await store.djConsole.loadTrack(deck, track: track, waveform: wf, startSec: cueInSec, cueSec: cueInSec)
            if wf == nil, let loaded = await store.loadWaveform(track.trackId) {
                store.djConsole.updateDeckWaveform(deck, trackId: track.trackId, waveform: loaded)
            }
        }
        store.setTab(.console)
    }

    private func syncLocalDefaults(for entry: PlanTrackEntry) {
        newLoopStart = max(entry.cueIn + 8, min(max(entry.cueIn + 8, entry.cueOut - 8), entry.cueIn + 16))
        let mid = (entry.cueIn + entry.cueOut) / 2
        newCutFrom = max(entry.cueIn + 8, mid - 8)
        newCutTo = min(max(entry.cueIn + 12, entry.cueOut - 8), mid + 8)
        draftGainDb = entry.gainDb
    }

    private func beatToSec(_ beat: Double, wf: TrackWaveformData?, bpm: Double) -> Double {
        if let wf, !wf.beats.isEmpty {
            let clamped = max(0.0, min(Double(wf.beats.count - 1), beat))
            let lo = Int(floor(clamped))
            let hi = min(wf.beats.count - 1, lo + 1)
            let frac = clamped - Double(lo)
            return wf.beats[lo] * (1.0 - frac) + wf.beats[hi] * frac
        }
        return (beat * 60.0) / max(40.0, bpm)
    }
}

private struct CueNudgeControl: View {
    let title: String
    let accent: Color
    let beat: Int
    let seconds: Double
    let minBeat: Int
    let maxBeat: Int
    let candidates: [Int]
    let onSelectBeat: (Int) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Circle()
                    .fill(accent)
                    .frame(width: 7, height: 7)
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                Text("\(MusicMetadata.formatTime(seconds)) · B\(beat)")
                    .studioMono(size: 12, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
            }

            HStack(spacing: 4) {
                ForEach([-16, -4, -1, 1, 4, 16], id: \.self) { delta in
                    let target = max(minBeat, min(maxBeat, beat + delta))
                    let disabled = target == beat || (delta < 0 && beat <= minBeat) || (delta > 0 && beat >= maxBeat)
                    Button(delta > 0 ? "+\(delta)" : "\(delta)") {
                        onSelectBeat(target)
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                    .disabled(disabled)
                }
            }

            if !candidates.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 5) {
                        Text("Sugestões:")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Color.studioSubtle)
                        ForEach(candidates.prefix(6), id: \.self) { cand in
                            let valid = cand >= minBeat && cand <= maxBeat
                            let active = cand == beat
                            Button("B\(cand)") {
                                onSelectBeat(cand)
                            }
                            .buttonStyle(StudioButtonStyle(variant: active ? .primary : .ghost, size: .sm))
                            .disabled(!valid)
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .studioWell(cornerRadius: 10)
    }
}

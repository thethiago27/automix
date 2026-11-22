import AutoMixCore
import SwiftUI
import UniformTypeIdentifiers

/// Biblioteca ("Crate de Músicas") com tabela nativa ordenável, drag-and-drop,
/// importação via NSOpenPanel, estado vazio com Pack Demo e inspetor de waveform da faixa selecionada.
public struct LibraryView: View {
    @Bindable private var store: StudioStore
    private let onOpenCreateMix: () -> Void

    @State private var searchQuery = ""
    @State private var sortOrder: [KeyPathComparator<TrackSummary>] = []
    @State private var isDropTargeted = false
    @State private var pendingDeleteTrack: TrackSummary?

    public init(store: StudioStore, onOpenCreateMix: @escaping () -> Void) {
        self.store = store
        self.onOpenCreateMix = onOpenCreateMix
    }

    private var inPlanTrackIds: Set<String> {
        Set(store.plan?.tracks.compactMap(\.trackId) ?? [])
    }

    private var filteredTracks: [TrackSummary] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let base: [TrackSummary]
        if q.isEmpty {
            base = store.tracks
        } else {
            base = store.tracks.filter { track in
                track.name.lowercased().contains(q)
                    || track.key.lowercased().contains(q)
                    || track.keyName.lowercased().contains(q)
                    || String(Int(track.bpm.rounded())).contains(q)
            }
        }
        return sortOrder.isEmpty ? base : base.sorted(using: sortOrder)
    }

    private var stats: (totalSec: Double, minBpm: Double, maxBpm: Double, avgEnergy: Double) {
        guard !store.tracks.isEmpty else { return (0, 0, 0, 0) }
        let total = store.tracks.reduce(0.0) { $0 + $1.duration }
        let bpms = store.tracks.map(\.bpm)
        let avgEnergy = store.tracks.reduce(0.0) { $0 + $1.meanEnergy } / Double(store.tracks.count)
        return (total, bpms.min() ?? 0, bpms.max() ?? 0, avgEnergy)
    }

    private var tableSelection: Binding<TrackSummary.ID?> {
        Binding(
            get: { store.selectedTrack?.trackId },
            set: { next in
                if let next {
                    store.selectedTrackId = next
                }
            }
        )
    }

    public var body: some View {
        ZStack {
            if store.tracks.isEmpty {
                emptyStateView
            } else {
                populatedLibraryView
            }

            if isDropTargeted {
                dropOverlay
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDroppedProviders(providers)
        }
        .task(id: store.selectedTrack?.trackId) {
            if let tid = store.selectedTrack?.trackId,
               store.waveformCache[tid] == nil,
               store.backendConnected {
                _ = await store.loadWaveform(tid)
            }
        }
        .confirmationDialog(
            "Remover música da biblioteca?",
            isPresented: Binding(
                get: { pendingDeleteTrack != nil },
                set: { if !$0 { pendingDeleteTrack = nil } }
            ),
            presenting: pendingDeleteTrack
        ) { track in
            Button("Remover \(track.name)", role: .destructive) {
                Task { await store.deleteTrack(track.trackId) }
                pendingDeleteTrack = nil
            }
            Button("Cancelar", role: .cancel) {
                pendingDeleteTrack = nil
            }
        } message: { track in
            Text("A música \"\(track.name)\" será removida deste projeto. O arquivo original no disco não é apagado.")
        }
    }

    // MARK: - Empty State

    private var emptyStateView: some View {
        ScrollView {
            VStack {
                Spacer(minLength: 40)
                VStack(spacing: 20) {
                    if let project = store.project {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(Color.studioAccent)
                                .frame(width: 6, height: 6)
                            Text("Projeto: \(project.name)")
                                .studioMono(size: 11)
                                .foregroundStyle(Color.studioMuted)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .studioWell(cornerRadius: 20)
                    }

                    ZStack {
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(Color.studioWell)
                            .frame(width: 64, height: 64)
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .strokeBorder(Color.studioAccent.opacity(0.38), lineWidth: 1)
                            )
                            .shadow(color: Color.studioAccent.opacity(0.25), radius: 16)
                        Image(systemName: "opticaldisc")
                            .font(.system(size: 28, weight: .semibold))
                            .foregroundStyle(Color.studioAccent)
                    }

                    VStack(spacing: 8) {
                        Text("Monte seu crate de músicas")
                            .font(.system(size: 24, weight: .semibold))
                            .foregroundStyle(Color.studioFG)

                        Text("Arraste arquivos ou pastas para cá, ou importe do Finder. Tudo fica salvo automaticamente neste projeto para você continuar de onde parou.")
                            .font(.system(size: 13.5))
                            .foregroundStyle(Color.studioMuted)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 460)
                    }

                    HStack(spacing: 10) {
                        Button {
                            Task { await store.pickAndImportAudioFiles() }
                        } label: {
                            Label("Adicionar músicas", systemImage: "plus")
                        }
                        .buttonStyle(StudioButtonStyle(variant: .primary, size: .lg))
                        .disabled(store.isBusy)

                        Button {
                            Task { await store.pickAndImportAudioFolder() }
                        } label: {
                            Label("Importar pasta", systemImage: "folder.badge.plus")
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .lg))
                        .disabled(store.isBusy)

                        Button {
                            Task { await store.loadDemoPack() }
                        } label: {
                            Label("Carregar Pack Demo", systemImage: "sparkles")
                        }
                        .buttonStyle(StudioButtonStyle(variant: .ghost, size: .lg))
                        .disabled(store.isBusy)
                    }

                    if store.otherProjectsCount > 0 {
                        Button {
                            store.projectsStartCreating = false
                            store.projectsOpen = true
                        } label: {
                            Text(
                                "Ou abrir um dos seus \(store.otherProjectsCount) \(store.otherProjectsCount == 1 ? "outro projeto" : "outros projetos")…"
                            )
                            .font(.system(size: 12))
                            .foregroundStyle(Color.studioMuted)
                            .underline()
                        }
                        .buttonStyle(.plain)
                    }

                    Divider().overlay(Color.studioLine).padding(.top, 4)

                    HStack(spacing: 8) {
                        ForEach(["WAV", "FLAC", "MP3", "M4A", "OGG", "AIFF"], id: \.self) { fmt in
                            BadgePill(fmt, color: .studioSubtle)
                        }
                    }
                }
                .padding(32)
                .frame(maxWidth: 640)
                .studioPanel(cornerRadius: 16)
                Spacer(minLength: 40)
            }
            .frame(maxWidth: .infinity, minHeight: 520)
            .padding(24)
        }
    }

    // MARK: - Populated Crate + Inspector

    private var populatedLibraryView: some View {
        VStack(spacing: 14) {
            headerBar

            if store.tracks.count > 3 {
                searchBar
            }

            // Tabela nativa de músicas
            Table(filteredTracks, selection: tableSelection, sortOrder: $sortOrder) {
                TableColumn("Título", sortUsing: KeyPathComparator(\TrackSummary.name)) { track in
                    trackTitleCell(track)
                }
                .width(min: 220, ideal: 340)

                TableColumn("BPM", sortUsing: KeyPathComparator(\TrackSummary.bpm)) { track in
                    Text(String(format: "%.1f", track.bpm))
                        .studioMono(size: 12.5, weight: .medium)
                        .foregroundStyle(Color.studioFG)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                }
                .width(min: 56, ideal: 68, max: 80)

                TableColumn("Tom", sortUsing: KeyPathComparator(\TrackSummary.camelotSortOrder)) { track in
                    CamelotBadgeView(
                        musicalKey: track.key,
                        subtitle: "\(track.key) · \(track.keyName)"
                    )
                    .frame(maxWidth: .infinity, alignment: .center)
                }
                .width(min: 56, ideal: 66, max: 78)

                TableColumn("Energia", sortUsing: KeyPathComparator(\TrackSummary.meanEnergy)) { track in
                    EnergyMeterView(energy: track.meanEnergy)
                        .frame(maxWidth: .infinity, alignment: .center)
                }
                .width(min: 60, ideal: 72, max: 84)

                TableColumn("LUFS", sortUsing: KeyPathComparator(\TrackSummary.lufs)) { track in
                    Text(String(format: "%.1f", track.lufs))
                        .studioMono(size: 11.5)
                        .foregroundStyle(Color.studioMuted)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                }
                .width(min: 56, ideal: 66, max: 78)

                TableColumn("Duração", sortUsing: KeyPathComparator(\TrackSummary.duration)) { track in
                    Text(MusicMetadata.formatTime(track.duration))
                        .studioMono(size: 12)
                        .foregroundStyle(Color.studioMuted)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                }
                .width(min: 54, ideal: 64, max: 78)

                TableColumn("Ações") { track in
                    trackActionsCell(track)
                }
                .width(min: 132, ideal: 146, max: 162)
            }
            .tableStyle(.inset(alternatesRowBackgrounds: false))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )
            .frame(minHeight: 210)

            // Cartão inspetor da faixa selecionada
            if let track = store.selectedTrack {
                selectedTrackInspector(track)
            }
        }
        .padding(18)
    }

    private var headerBar: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text("Crate de Músicas")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(Color.studioFG)

                    BadgePill("\(store.tracks.count)", color: .studioAccent)
                }

                HStack(spacing: 10) {
                    Text("\(MusicMetadata.formatTime(stats.totalSec)) total")
                        .studioMono(size: 11.5)
                        .foregroundStyle(Color.studioMuted)

                    Text("·").foregroundStyle(Color.studioSubtle)

                    Text(
                        abs(stats.minBpm - stats.maxBpm) < 0.5
                            ? String(format: "%.0f BPM", stats.minBpm)
                            : String(format: "%.0f–%.0f BPM", stats.minBpm, stats.maxBpm)
                    )
                    .studioMono(size: 11.5)
                    .foregroundStyle(Color.studioMuted)

                    Text("·").foregroundStyle(Color.studioSubtle)

                    HStack(spacing: 5) {
                        Text("energia média")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Color.studioMuted)
                        EnergyMeterView(energy: stats.avgEnergy)
                    }
                }
            }

            Spacer()

            HStack(spacing: 8) {
                Button {
                    Task { await store.pickAndImportAudioFiles() }
                } label: {
                    Label("Adicionar", systemImage: "plus")
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                .disabled(store.isBusy)

                Button {
                    Task { await store.pickAndImportAudioFolder() }
                } label: {
                    Label("Pasta", systemImage: "folder.badge.plus")
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                .disabled(store.isBusy)

                Button {
                    Task { await store.loadDemoPack() }
                } label: {
                    Label("+ Demo", systemImage: "sparkles")
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .md))
                .disabled(store.isBusy)
                .help("Adicionar 4 faixas de demonstração")

                if store.plan != nil {
                    Button {
                        store.setTab(.mix)
                    } label: {
                        Label("Abrir Mix", systemImage: "slider.horizontal.3")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .md))
                }

                Button {
                    onOpenCreateMix()
                } label: {
                    Label(store.plan == nil ? "Criar Mix" : "Refazer Mix", systemImage: "wand.and.stars")
                }
                .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
                .disabled(store.tracks.count < 2 || store.isBusy)
            }
        }
    }

    private var searchBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 13))
                .foregroundStyle(Color.studioSubtle)

            TextField("Filtrar por nome, BPM ou tom Camelot (ex.: 8A, 126)…", text: $searchQuery)
                .textFieldStyle(.plain)
                .font(.system(size: 13))
                .foregroundStyle(Color.studioFG)

            if !searchQuery.isEmpty {
                Button {
                    searchQuery = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioSubtle)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .studioWell(cornerRadius: 8)
    }

    private func trackTitleCell(_ track: TrackSummary) -> some View {
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isLoaded = store.playingUrl == trackURL
        let isPlayingThis = isLoaded && store.audioEngine.playing
        let outOfPlan = store.plan != nil && !inPlanTrackIds.contains(track.trackId)

        return HStack(spacing: 8) {
            if isPlayingThis {
                PlayingBarsView()
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(track.name)
                        .font(.system(size: 13, weight: isLoaded ? .semibold : .medium))
                        .foregroundStyle(isLoaded ? Color.studioAccent : Color.studioFG)
                        .lineLimit(1)

                    if outOfPlan {
                        BadgePill("fora do mix", color: .studioSubtle)
                    }
                }

                HStack(spacing: 8) {
                    if let drop = track.drop {
                        Label("drop B\(drop)", systemImage: "flame.fill")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Color.studioCue)
                    }
                    if track.vocalDensity >= 0.42 {
                        Label("vocal \(Int((track.vocalDensity * 100).rounded()))%", systemImage: "mic.fill")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Color.studioFX)
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }

    private func trackActionsCell(_ track: TrackSummary) -> some View {
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isPlayingThis = store.playingUrl == trackURL && store.audioEngine.playing

        return HStack(spacing: 6) {
            Button {
                store.playTrack(track)
            } label: {
                Image(systemName: isPlayingThis ? "pause.fill" : "play.fill")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(isPlayingThis ? Color.studioAccentFG : Color.studioFG)
                    .frame(width: 24, height: 24)
                    .background(
                        Circle().fill(isPlayingThis ? Color.studioAccent : Color.studioRaised)
                    )
            }
            .buttonStyle(.plain)
            .help(isPlayingThis ? "Pausar" : "Tocar no Player")

            Button {
                loadIntoConsoleDeck(.A, track: track)
            } label: {
                Text("A")
                    .studioMono(size: 10, weight: .bold)
                    .foregroundStyle(Color.studioAccent)
                    .frame(width: 22, height: 22)
                    .background(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(Color.studioAccent.opacity(0.14))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(Color.studioAccent.opacity(0.4), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .help("Carregar no Deck A do DJ Console")

            Button {
                loadIntoConsoleDeck(.B, track: track)
            } label: {
                Text("B")
                    .studioMono(size: 10, weight: .bold)
                    .foregroundStyle(Color.studioDeckB)
                    .frame(width: 22, height: 22)
                    .background(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(Color.studioDeckB.opacity(0.14))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(Color.studioDeckB.opacity(0.4), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .help("Carregar no Deck B do DJ Console")

            Button {
                pendingDeleteTrack = track
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioSubtle)
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .help("Remover música do projeto")
        }
    }

    // MARK: - Inspetor & Waveform da Música Selecionada

    private func selectedTrackInspector(_ track: TrackSummary) -> some View {
        let wf = store.waveformCache[track.trackId]
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isLoaded = store.playingUrl == trackURL
        let isPlayingThis = isLoaded && store.audioEngine.playing
        let beats = wf?.beats ?? []
        let downbeatsSec: [Double] = (wf?.downbeats ?? []).compactMap { idx in
            beats.indices.contains(idx) ? beats[idx] : nil
        }

        return VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(track.name)
                            .font(.system(size: 14.5, weight: .semibold))
                            .foregroundStyle(Color.studioFG)
                            .lineLimit(1)

                        CamelotBadgeView(musicalKey: track.key, subtitle: "\(track.key) · \(track.keyName)")
                        if !track.keyName.isEmpty {
                            Text(track.keyName)
                                .font(.system(size: 11.5))
                                .foregroundStyle(Color.studioMuted)
                        }
                    }

                    HStack(spacing: 10) {
                        Text(String(format: "%.1f BPM", track.bpm))
                        Text("·")
                        Text(String(format: "%.1f LUFS", track.lufs))
                        Text("·")
                        Text(String(format: "pico %.1f dBTP", track.truePeakDb))
                        Text("·")
                        Text("\(track.beatsCount) batidas")
                        if let drop = track.drop {
                            Text("·")
                            Text("drop B\(drop)")
                                .foregroundStyle(Color.studioCue)
                        }
                    }
                    .studioMono(size: 11)
                    .foregroundStyle(Color.studioSubtle)
                }

                Spacer()

                HStack(spacing: 6) {
                    Button {
                        store.playTrack(track)
                    } label: {
                        Label(isPlayingThis ? "Pausar" : "Ouvir", systemImage: isPlayingThis ? "pause.fill" : "play.fill")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))

                    Button {
                        loadIntoConsoleDeck(.A, track: track)
                        store.setTab(.console)
                    } label: {
                        Text("Deck A")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

                    Button {
                        loadIntoConsoleDeck(.B, track: track)
                        store.setTab(.console)
                    } label: {
                        Text("Deck B")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))

                    Button {
                        store.openFxForTrack(track.trackId)
                    } label: {
                        Label("FX Lab", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                }
            }

            WaveformCanvasView(
                waveform: wf?.waveform,
                duration: wf?.duration ?? track.duration,
                currentTime: isLoaded ? store.audioEngine.currentTime : 0,
                beats: beats,
                downbeats: downbeatsSec,
                sections: wf?.sections ?? track.sections,
                dropBeat: wf?.drop ?? track.drop,
                height: 82,
                onSeek: { sec in
                    store.playTrack(track, at: sec)
                }
            )

            // Seções, Candidatos a Loop & Destaques
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    let sections = wf?.sections ?? track.sections
                    ForEach(Array(sections.enumerated()), id: \.offset) { _, sec in
                        let meta = MusicMetadata.sectionMeta[sec.label] ?? MusicMetadata.sectionMeta[.verse]!
                        let color = Color(hex: meta.color)
                        Button {
                            let targetSec = beatToSec(Double(sec.startBeat), beats: beats, bpm: track.bpm)
                            store.playTrack(track, at: targetSec)
                        } label: {
                            HStack(spacing: 4) {
                                Circle().fill(color).frame(width: 6, height: 6)
                                Text("\(meta.label) B\(sec.startBeat)")
                                    .studioMono(size: 10, weight: .semibold)
                                    .foregroundStyle(color)
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(RoundedRectangle(cornerRadius: 5).fill(color.opacity(0.12)))
                            .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(color.opacity(0.32), lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                        .help("Ouvir seção \(meta.label) a partir da batida \(sec.startBeat)")
                    }

                    let loops = wf?.loopCandidates ?? track.loopCandidates ?? []
                    ForEach(Array(loops.prefix(3).enumerated()), id: \.offset) { _, cand in
                        Button {
                            let startSec = beatToSec(Double(cand.startBeat), beats: beats, bpm: track.bpm)
                            let endSec = beatToSec(Double(cand.startBeat + cand.lengthBeats), beats: beats, bpm: track.bpm)
                            store.playTrack(track, at: startSec)
                            store.audioEngine.setLoopRegion(
                                LoopRegion(start: startSec, end: max(startSec + 0.5, endSec), label: "Loop \(cand.lengthBeats)b")
                            )
                        } label: {
                            BadgePill(
                                "Loop \(cand.lengthBeats)b @ B\(cand.startBeat)",
                                color: .studioAccent,
                                icon: "repeat"
                            )
                        }
                        .buttonStyle(.plain)
                        .help("Ouvir loop candidato (\(cand.kind.rawValue))")
                    }

                    let highlights = wf?.highlights ?? track.highlights ?? []
                    ForEach(Array(highlights.prefix(3).enumerated()), id: \.offset) { _, hl in
                        Button {
                            let startSec = beatToSec(Double(hl.startBeat), beats: beats, bpm: track.bpm)
                            store.playTrack(track, at: startSec)
                        } label: {
                            BadgePill(
                                "\(hl.label) B\(hl.startBeat)–\(hl.endBeat)",
                                color: .studioFX,
                                icon: "star.fill"
                            )
                        }
                        .buttonStyle(.plain)
                        .help("Ouvir destaque \(hl.label)")
                    }
                }
            }
        }
        .padding(14)
        .studioPanel(cornerRadius: 12)
    }

    // MARK: - Drag & Drop

    private var dropOverlay: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color.studioBase.opacity(0.88))
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(style: StrokeStyle(lineWidth: 2, dash: [8, 5]))
                .foregroundStyle(Color.studioAccent)
            VStack(spacing: 10) {
                Image(systemName: "arrow.down.doc.fill")
                    .font(.system(size: 32))
                    .foregroundStyle(Color.studioAccent)
                Text("Solte suas faixas ou pastas aqui")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("Análise automática de BPM, tom Camelot, drops, seções e energia")
                    .font(.system(size: 12.5))
                    .foregroundStyle(Color.studioMuted)
            }
        }
        .padding(18)
        .allowsHitTesting(false)
    }

    private func handleDroppedProviders(_ providers: [NSItemProvider]) -> Bool {
        let typeId = UTType.fileURL.identifier
        let matching = providers.filter { $0.hasItemConformingToTypeIdentifier(typeId) }
        guard !matching.isEmpty else { return false }

        Task {
            var paths: [String] = []
            for provider in matching {
                if let url = await loadFileURL(from: provider, typeId: typeId) {
                    paths.append(url.path)
                }
            }
            if !paths.isEmpty {
                await store.importPaths(paths)
            }
        }
        return true
    }

    private func loadFileURL(from provider: NSItemProvider, typeId: String) async -> URL? {
        await withCheckedContinuation { continuation in
            provider.loadItem(forTypeIdentifier: typeId, options: nil) { item, _ in
                if let data = item as? Data,
                   let url = URL(dataRepresentation: data, relativeTo: nil) {
                    continuation.resume(returning: url)
                } else if let url = item as? URL {
                    continuation.resume(returning: url)
                } else {
                    continuation.resume(returning: nil)
                }
            }
        }
    }

    // MARK: - Helpers

    private func loadIntoConsoleDeck(_ deckId: DeckId, track: TrackSummary) {
        let cachedWf = store.waveformCache[track.trackId]
        let planEntry = store.plan?.tracks.first(where: { $0.trackId == track.trackId })
        let startSec = planEntry?.cueInSec ?? 0
        Task {
            await store.djConsole.loadTrack(
                deckId,
                track: track,
                waveform: cachedWf,
                startSec: startSec,
                cueSec: startSec
            )
            if cachedWf == nil, let loaded = await store.loadWaveform(track.trackId) {
                store.djConsole.updateDeckWaveform(deckId, trackId: track.trackId, waveform: loaded)
            }
            store.pushToast("\(track.name) carregada no Deck \(deckId.rawValue)")
        }
    }

    private func beatToSec(_ beat: Double, beats: [Double], bpm: Double) -> Double {
        if !beats.isEmpty {
            let clamped = max(0, min(Double(beats.count - 1), beat))
            let lo = Int(floor(clamped))
            let hi = min(beats.count - 1, lo + 1)
            let frac = clamped - Double(lo)
            return beats[lo] * (1.0 - frac) + beats[hi] * frac
        }
        return beat * (60.0 / max(40.0, bpm))
    }
}

private extension TrackSummary {
    var camelotSortOrder: Int {
        MusicMetadata.parseCamelotNumber(key) * 2 + (key.uppercased().hasSuffix("B") ? 1 : 0)
    }
}

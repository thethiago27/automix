import AutoMixCore
import SwiftUI
import UniformTypeIdentifiers

/// Biblioteca ("Crate de Músicas") com tabela nativa ordenável, drag-and-drop,
/// importação via NSOpenPanel, estado vazio com Pack Demo e inspetor lateral nativo da faixa selecionada.
public struct LibraryView: View {
    @Bindable private var store: StudioStore
    private let onOpenCreateMix: () -> Void

    @State private var searchQuery = ""
    @State private var sortOrder: [KeyPathComparator<TrackSummary>] = []
    @State private var isDropTargeted = false
    @State private var pendingDeleteTrack: TrackSummary?
    @State private var showInspector = true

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

    private var reanalyzablePaths: [String] {
        store.tracks.map(\.path).filter { !$0.isEmpty }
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
        ContentUnavailableView {
            Label("Monte seu crate de músicas", systemImage: "music.note.list")
        } description: {
            VStack(spacing: 8) {
                if let project = store.project {
                    BadgePill("Projeto: \(project.name)", color: .studioAccent, icon: "folder")
                }

                Text("Arraste arquivos ou pastas para cá, ou importe do Finder. Tudo fica salvo automaticamente neste projeto para você continuar de onde parou.")
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: 460)

                Text("Formatos suportados: WAV, FLAC, MP3, M4A, OGG e AIFF")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } actions: {
            VStack(spacing: 12) {
                HStack(spacing: 10) {
                    Button {
                        Task { await store.pickAndImportAudioFiles() }
                    } label: {
                        Label("Adicionar músicas", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(store.isBusy)

                    Button {
                        Task { await store.pickAndImportAudioFolder() }
                    } label: {
                        Label("Importar pasta", systemImage: "folder.badge.plus")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                    .disabled(store.isBusy)

                    Button {
                        Task { await store.loadDemoPack() }
                    } label: {
                        Label("Carregar Pack Demo", systemImage: "sparkles")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                    .disabled(store.isBusy)
                }
                .fixedSize(horizontal: true, vertical: false)

                if store.otherProjectsCount > 0 {
                    Button {
                        store.projectsStartCreating = false
                        store.projectsOpen = true
                    } label: {
                        Text(
                            "Ou abrir um dos seus \(store.otherProjectsCount) \(store.otherProjectsCount == 1 ? "outro projeto" : "outros projetos")…"
                        )
                    }
                    .buttonStyle(.link)
                    .font(.callout)
                    .fixedSize(horizontal: true, vertical: false)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(24)
    }

    // MARK: - Populated Crate + Inspector

    private var populatedLibraryView: some View {
        VStack(spacing: 0) {
            headerBar
                .padding(.horizontal, 18)
                .padding(.vertical, 12)

            Divider()

            if filteredTracks.isEmpty {
                ContentUnavailableView.search(text: searchQuery)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                tracksTable
            }
        }
        .searchable(text: $searchQuery, prompt: "Buscar por título, tom ou BPM…")
        .inspector(isPresented: $showInspector) {
            inspectorView
                .inspectorColumnWidth(min: 280, ideal: 320, max: 380)
        }
    }

    private var tracksTable: some View {
        Table(filteredTracks, selection: tableSelection, sortOrder: $sortOrder) {
            TableColumn("Título", sortUsing: KeyPathComparator(\TrackSummary.name)) { track in
                trackTitleCell(track)
            }
            .width(min: 220, ideal: 320)

            TableColumn("BPM", sortUsing: KeyPathComparator(\TrackSummary.bpm)) { track in
                Text(String(format: "%.1f", track.bpm))
                    .studioNumericFont(.callout, weight: .medium)
                    .foregroundStyle(Color.studioFG)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .width(min: 58, ideal: 70, max: 82)

            TableColumn("Tom", sortUsing: KeyPathComparator(\TrackSummary.camelotSortOrder)) { track in
                CamelotBadgeView(
                    musicalKey: track.key,
                    subtitle: "\(track.key) · \(track.keyName)"
                )
                .frame(maxWidth: .infinity, alignment: .center)
            }
            .width(min: 56, ideal: 68, max: 80)

            TableColumn("Energia", sortUsing: KeyPathComparator(\TrackSummary.meanEnergy)) { track in
                EnergyMeterView(energy: track.meanEnergy)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
            .width(min: 62, ideal: 74, max: 86)

            TableColumn("LUFS", sortUsing: KeyPathComparator(\TrackSummary.lufs)) { track in
                Text(String(format: "%.1f", track.lufs))
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .width(min: 56, ideal: 66, max: 78)

            TableColumn("Duração", sortUsing: KeyPathComparator(\TrackSummary.duration)) { track in
                Text(MusicMetadata.formatTime(track.duration))
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .width(min: 56, ideal: 66, max: 78)

            TableColumn("") { track in
                trackQuickPlayCell(track)
            }
            .width(min: 40, ideal: 46, max: 54)
        }
        .tableStyle(.inset(alternatesRowBackgrounds: true))
        .studioScrollEdgeEffect()
        .contextMenu(forSelectionType: TrackSummary.ID.self) { ids in
            if let id = ids.first,
               let track = store.tracks.first(where: { $0.trackId == id }) {
                trackContextMenu(track)
            }
        } primaryAction: { ids in
            if let id = ids.first,
               let track = store.tracks.first(where: { $0.trackId == id }) {
                store.playTrack(track)
            }
        }
    }

    private var headerBar: some View {
        HStack(alignment: .center, spacing: 12) {
            HStack(spacing: 10) {
                BadgePill(
                    "\(store.tracks.count) \(store.tracks.count == 1 ? "música" : "músicas")",
                    color: .studioAccent,
                    icon: "music.note"
                )

                Text("·")
                    .foregroundStyle(Color.studioSubtle)

                Text("\(MusicMetadata.formatTime(stats.totalSec)) total")
                    .studioNumericFont(.caption)
                    .foregroundStyle(Color.studioMuted)

                Text("·")
                    .foregroundStyle(Color.studioSubtle)

                Text(
                    abs(stats.minBpm - stats.maxBpm) < 0.5
                        ? String(format: "%.0f BPM", stats.minBpm)
                        : String(format: "%.0f–%.0f BPM", stats.minBpm, stats.maxBpm)
                )
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioMuted)

                Text("·")
                    .foregroundStyle(Color.studioSubtle)

                HStack(spacing: 5) {
                    Text("Energia média")
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                    EnergyMeterView(energy: stats.avgEnergy)
                }
            }
            .lineLimit(1)

            Spacer(minLength: 8)

            HStack(spacing: 8) {
                Button {
                    Task { await store.pickAndImportAudioFiles() }
                } label: {
                    Label("Adicionar", systemImage: "plus")
                }
                .buttonStyle(.bordered)
                .disabled(store.isBusy)

                Button {
                    Task { await store.pickAndImportAudioFolder() }
                } label: {
                    Label("Pasta", systemImage: "folder.badge.plus")
                }
                .buttonStyle(.bordered)
                .disabled(store.isBusy)

                Button {
                    let paths = reanalyzablePaths
                    guard !paths.isEmpty else { return }
                    Task { await store.importPaths(paths, reanalyze: true) }
                } label: {
                    Label("Reanalisar", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .disabled(store.isBusy || reanalyzablePaths.isEmpty)
                .help("Reanalisar BPM, tom, energia e seções das músicas do projeto")

                Menu {
                    Button {
                        Task { await store.loadDemoPack() }
                    } label: {
                        Label("Carregar Pack Demo", systemImage: "sparkles")
                    }
                    .disabled(store.isBusy)

                    if store.tracks.count >= 2 {
                        Button {
                            onOpenCreateMix()
                        } label: {
                            Label(store.plan == nil ? "Criar Mix…" : "Refazer Mix…", systemImage: "wand.and.stars")
                        }
                        .disabled(store.isBusy)
                    }

                    if store.plan != nil {
                        Button {
                            store.setTab(.mix)
                        } label: {
                            Label("Abrir Mix", systemImage: "slider.horizontal.3")
                        }
                    }
                } label: {
                    Label("Mais ações", systemImage: "ellipsis")
                        .labelStyle(.iconOnly)
                }
                .menuStyle(.button)
                .buttonStyle(.bordered)
                .menuIndicator(.hidden)
                .help("Mais ações da biblioteca")

                Toggle(isOn: $showInspector.animation(.snappy(duration: 0.2))) {
                    Label("Inspetor", systemImage: "sidebar.trailing")
                        .labelStyle(.iconOnly)
                }
                .toggleStyle(.button)
                .buttonStyle(.bordered)
                .help(showInspector ? "Ocultar inspetor da faixa" : "Mostrar inspetor da faixa")
            }
        }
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
                        .font(.callout.weight(isLoaded ? .semibold : .medium))
                        .foregroundStyle(Color.studioFG)
                        .lineLimit(1)

                    if outOfPlan {
                        BadgePill("fora do mix", color: .studioSubtle)
                    }
                }

                if track.drop != nil || track.vocalDensity >= 0.42 {
                    HStack(spacing: 8) {
                        if let drop = track.drop {
                            Label("drop B\(drop)", systemImage: "flame.fill")
                                .font(.caption2)
                                .foregroundStyle(Color.studioCue)
                        }
                        if track.vocalDensity >= 0.42 {
                            Label("vocal \(Int((track.vocalDensity * 100).rounded()))%", systemImage: "mic.fill")
                                .font(.caption2)
                                .foregroundStyle(Color.studioFX)
                        }
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }

    private func trackQuickPlayCell(_ track: TrackSummary) -> some View {
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isPlayingThis = store.playingUrl == trackURL && store.audioEngine.playing

        return Button {
            store.playTrack(track)
        } label: {
            Image(systemName: isPlayingThis ? "pause.circle.fill" : "play.circle")
                .font(.title3)
                .foregroundStyle(isPlayingThis ? Color.studioAccent : Color.studioMuted)
        }
        .buttonStyle(.borderless)
        .frame(maxWidth: .infinity, alignment: .center)
        .help(isPlayingThis ? "Pausar" : "Ouvir no Deck")
        .accessibilityLabel(isPlayingThis ? "Pausar \(track.name)" : "Ouvir \(track.name)")
    }

    @ViewBuilder
    private func trackContextMenu(_ track: TrackSummary) -> some View {
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isPlayingThis = store.playingUrl == trackURL && store.audioEngine.playing

        Button {
            store.playTrack(track)
        } label: {
            Label(isPlayingThis ? "Pausar" : "Ouvir no Deck", systemImage: isPlayingThis ? "pause.fill" : "play.fill")
        }

        Divider()

        Button {
            loadIntoConsoleDeck(.A, track: track)
        } label: {
            Label("Carregar no Deck A", systemImage: "a.square")
        }

        Button {
            loadIntoConsoleDeck(.B, track: track)
        } label: {
            Label("Carregar no Deck B", systemImage: "b.square")
        }

        Button {
            store.openFxForTrack(track.trackId)
        } label: {
            Label("Abrir no FX Lab", systemImage: "wand.and.stars")
        }

        Divider()

        Button(role: .destructive) {
            pendingDeleteTrack = track
        } label: {
            Label("Remover…", systemImage: "trash")
        }
    }

    // MARK: - Inspetor Lateral Nativo

    @ViewBuilder
    private var inspectorView: some View {
        if let track = store.selectedTrack {
            selectedTrackInspector(track)
        } else {
            ContentUnavailableView(
                "Nenhuma música selecionada",
                systemImage: "music.note",
                description: Text("Selecione uma faixa na tabela para ver a forma de onda e as especificações de áudio.")
            )
        }
    }

    private func selectedTrackInspector(_ track: TrackSummary) -> some View {
        let wf = store.waveformCache[track.trackId]
        let trackURL = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isLoaded = store.playingUrl == trackURL
        let isPlayingThis = isLoaded && store.audioEngine.playing
        let beats = wf?.beats ?? []
        let downbeatsSec: [Double] = (wf?.downbeats ?? []).compactMap { idx in
            beats.indices.contains(idx) ? beats[idx] : nil
        }
        let sections = wf?.sections ?? track.sections
        let loops = wf?.loopCandidates ?? track.loopCandidates ?? []
        let highlights = wf?.highlights ?? track.highlights ?? []

        return Form {
            Section {
                VStack(alignment: .leading, spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(track.name)
                            .font(.headline)
                            .foregroundStyle(Color.studioFG)
                            .fixedSize(horizontal: false, vertical: true)

                        if !track.filename.isEmpty && track.filename != track.name {
                            Text(track.filename)
                                .font(.caption)
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }

                    HStack(spacing: 8) {
                        Button {
                            store.playTrack(track)
                        } label: {
                            Label(
                                isPlayingThis ? "Pausar" : "Ouvir",
                                systemImage: isPlayingThis ? "pause.fill" : "play.fill"
                            )
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)

                        Button {
                            store.openFxForTrack(track.trackId)
                        } label: {
                            Label("FX Lab", systemImage: "wand.and.stars")
                        }
                        .buttonStyle(.bordered)
                    }

                    HStack(spacing: 8) {
                        Button {
                            loadIntoConsoleDeck(.A, track: track)
                            store.setTab(.console)
                        } label: {
                            Text("Deck A")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)

                        Button {
                            loadIntoConsoleDeck(.B, track: track)
                            store.setTab(.console)
                        } label: {
                            Text("Deck B")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }

            Section("Forma de onda") {
                WaveformCanvasView(
                    waveform: wf?.waveform,
                    duration: wf?.duration ?? track.duration,
                    currentTime: isLoaded ? store.audioEngine.currentTime : 0,
                    beats: beats,
                    downbeats: downbeatsSec,
                    sections: sections,
                    dropBeat: wf?.drop ?? track.drop,
                    height: 86,
                    onSeek: { sec in
                        store.playTrack(track, at: sec)
                    }
                )
            }

            Section("Especificações de áudio") {
                LabeledContent("BPM") {
                    Text(String(format: "%.1f", track.bpm))
                        .studioNumericFont(.callout, weight: .semibold)
                }

                LabeledContent("Tom") {
                    HStack(spacing: 6) {
                        if !track.keyName.isEmpty {
                            Text(track.keyName)
                                .font(.callout)
                                .foregroundStyle(Color.studioMuted)
                        }
                        CamelotBadgeView(
                            musicalKey: track.key,
                            subtitle: "\(track.key) · \(track.keyName)"
                        )
                    }
                }

                LabeledContent("Energia") {
                    HStack(spacing: 6) {
                        Text("\(Int((track.meanEnergy * 100).rounded()))%")
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioMuted)
                        EnergyMeterView(energy: track.meanEnergy)
                    }
                }

                LabeledContent("LUFS") {
                    Text(String(format: "%.1f LUFS", track.lufs))
                        .studioNumericFont(.callout)
                }

                LabeledContent("Pico máximo") {
                    Text(String(format: "%.1f dBTP", track.truePeakDb))
                        .studioNumericFont(.callout)
                        .foregroundStyle(Color.studioMuted)
                }

                LabeledContent("Duração") {
                    Text(MusicMetadata.formatTime(track.duration))
                        .studioNumericFont(.callout)
                }

                LabeledContent("Batidas") {
                    Text("\(track.beatsCount)")
                        .studioNumericFont(.callout)
                        .foregroundStyle(Color.studioMuted)
                }

                if let drop = track.drop {
                    LabeledContent("Drop") {
                        BadgePill("Batida \(drop)", color: .studioCue, icon: "flame.fill")
                    }
                }

                if track.vocalDensity >= 0.42 {
                    LabeledContent("Vocais") {
                        BadgePill("\(Int((track.vocalDensity * 100).rounded()))%", color: .studioFX, icon: "mic.fill")
                    }
                }
            }

            if !sections.isEmpty || !loops.isEmpty || !highlights.isEmpty {
                Section("Seções e marcadores") {
                    if !sections.isEmpty {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 98), spacing: 6)], alignment: .leading, spacing: 6) {
                            ForEach(Array(sections.enumerated()), id: \.offset) { _, sec in
                                let meta = MusicMetadata.sectionMeta[sec.label] ?? MusicMetadata.sectionMeta[.verse]!
                                let color = meta.swiftUIColor
                                Button {
                                    let targetSec = beatToSec(Double(sec.startBeat), beats: beats, bpm: track.bpm)
                                    store.playTrack(track, at: targetSec)
                                } label: {
                                    HStack(spacing: 5) {
                                        Circle()
                                            .fill(color)
                                            .frame(width: 6, height: 6)
                                        Text("\(meta.label) B\(sec.startBeat)")
                                            .studioNumericFont(.caption2, weight: .semibold)
                                            .foregroundStyle(color)
                                            .lineLimit(1)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(
                                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                                            .fill(color.opacity(0.12))
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                                            .strokeBorder(color.opacity(0.32), lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)
                                .help("Ouvir seção \(meta.label) a partir da batida \(sec.startBeat)")
                            }
                        }
                    }

                    if !loops.isEmpty {
                        ForEach(Array(loops.prefix(3).enumerated()), id: \.offset) { _, cand in
                            Button {
                                let startSec = beatToSec(Double(cand.startBeat), beats: beats, bpm: track.bpm)
                                let endSec = beatToSec(Double(cand.startBeat + cand.lengthBeats), beats: beats, bpm: track.bpm)
                                store.playTrack(track, at: startSec)
                                store.audioEngine.setLoopRegion(
                                    LoopRegion(start: startSec, end: max(startSec + 0.5, endSec), label: "Loop \(cand.lengthBeats)b")
                                )
                            } label: {
                                HStack {
                                    Label("Loop \(cand.lengthBeats)b @ B\(cand.startBeat)", systemImage: "repeat")
                                        .font(.caption.weight(.medium))
                                    Spacer()
                                    Text("Ouvir")
                                        .font(.caption2)
                                        .foregroundStyle(Color.studioMuted)
                                }
                            }
                            .buttonStyle(.bordered)
                            .help("Ouvir loop candidato (\(cand.kind.rawValue))")
                        }
                    }

                    if !highlights.isEmpty {
                        ForEach(Array(highlights.prefix(3).enumerated()), id: \.offset) { _, hl in
                            Button {
                                let startSec = beatToSec(Double(hl.startBeat), beats: beats, bpm: track.bpm)
                                store.playTrack(track, at: startSec)
                            } label: {
                                HStack {
                                    Label("\(hl.label) B\(hl.startBeat)–\(hl.endBeat)", systemImage: "star.fill")
                                        .font(.caption.weight(.medium))
                                    Spacer()
                                    Text("Ouvir")
                                        .font(.caption2)
                                        .foregroundStyle(Color.studioMuted)
                                }
                            }
                            .buttonStyle(.bordered)
                            .help("Ouvir destaque \(hl.label)")
                        }
                    }
                }
            }

            Section("Arquivo") {
                if !track.path.isEmpty {
                    Text(track.path)
                        .studioNumericFont(.caption2)
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(2)
                        .truncationMode(.middle)
                        .textSelection(.enabled)

                    Button {
                        NativeDialogs.revealInFinder(track.path)
                    } label: {
                        Label("Mostrar no Finder", systemImage: "folder")
                    }
                    .buttonStyle(.bordered)
                }

                Button(role: .destructive) {
                    pendingDeleteTrack = track
                } label: {
                    Label("Remover do projeto…", systemImage: "trash")
                }
                .buttonStyle(.bordered)
            }
        }
        .formStyle(.grouped)
        .studioScrollEdgeEffect()
    }

    // MARK: - Drag & Drop

    private var dropOverlay: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color.studioBase.opacity(0.90))
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(style: StrokeStyle(lineWidth: 2, dash: [8, 5]))
                .foregroundStyle(Color.studioAccent)
            VStack(spacing: 10) {
                Image(systemName: "arrow.down.doc.fill")
                    .font(.largeTitle)
                    .foregroundStyle(Color.studioAccent)
                Text("Solte suas faixas ou pastas aqui")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
                Text("Análise automática de BPM, tom Camelot, drops, seções e energia")
                    .font(.subheadline)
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

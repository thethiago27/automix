import AutoMixCore
import SwiftUI

/// Roda interativa de Camelot (24 setores harmônicos) com contagem de faixas,
/// destaque de tons compatíveis, trajetória do setlist e tabela de pares compatíveis.
public struct CamelotWheelView: View {
    public let store: StudioStore

    @State private var selectedKey: String = "8A"
    @State private var hoveredKey: String?
    @State private var pairFilterScope: PairFilterScope = .selectedKey
    @State private var didInitializeKey = false

    private enum PairFilterScope: String, CaseIterable, Identifiable {
        case selectedKey
        case all
        var id: String { rawValue }
        var label: String {
            switch self {
            case .selectedKey: return "Do tom"
            case .all: return "Todos"
            }
        }
    }

    public init(store: StudioStore) {
        self.store = store
    }

    // MARK: - Dados Derivados

    private var tracksByKey: [String: [TrackSummary]] {
        var map: [String: [TrackSummary]] = [:]
        for track in store.tracks {
            let norm = normalizedCamelotCode(track.key)
            map[norm, default: []].append(track)
        }
        return map
    }

    private var tracksById: [String: TrackSummary] {
        Dictionary(uniqueKeysWithValues: store.tracks.map { ($0.trackId, $0) })
    }

    private var matchingTracks: [(track: TrackSummary, relation: String, isExact: Bool)] {
        store.tracks
            .compactMap { track -> (TrackSummary, String, Bool)? in
                guard let rel = Self.harmonicNeighborDescription(selected: selectedKey, candidate: track.key) else {
                    return nil
                }
                let exact = normalizedCamelotCode(track.key) == normalizedCamelotCode(selectedKey)
                return (track, rel, exact)
            }
            .sorted { lhs, rhs in
                if lhs.2 != rhs.2 { return lhs.2 }
                return lhs.0.name.localizedCaseInsensitiveCompare(rhs.0.name) == .orderedAscending
            }
    }

    private var exactKeyTracksCount: Int {
        tracksByKey[normalizedCamelotCode(selectedKey)]?.count ?? 0
    }

    private var filteredPairs: [CamelotCompatiblePair] {
        let pairs = store.camelotMatrixData?.compatiblePairs ?? []
        let filtered: [CamelotCompatiblePair]
        switch pairFilterScope {
        case .selectedKey:
            let sel = normalizedCamelotCode(selectedKey)
            filtered = pairs.filter { pair in
                let kA = tracksById[pair.fromId].map { normalizedCamelotCode($0.key) }
                let kB = tracksById[pair.toId].map { normalizedCamelotCode($0.key) }
                return kA == sel || kB == sel
            }
        case .all:
            filtered = pairs
        }
        return filtered.sorted { lhs, rhs in
            if abs(lhs.score - rhs.score) > 0.001 {
                return lhs.score > rhs.score
            }
            return lhs.fromId < rhs.fromId
        }
    }

    // MARK: - Body

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                headerSection

                HStack(alignment: .top, spacing: 20) {
                    wheelPanel
                        .frame(minWidth: 420, maxWidth: .infinity)

                    VStack(spacing: 16) {
                        compatibleTracksPanel
                        compatiblePairsPanel
                        mixPathPanel
                    }
                    .frame(width: 440)
                }
            }
            .padding(24)
            .frame(maxWidth: 1240)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(Color.studioBase)
        .task {
            syncInitialKeyIfNeeded()
            await store.camelotMatrix()
        }
        .onChange(of: store.tracks.map(\.trackId)) { _, _ in
            syncInitialKeyIfNeeded()
            Task { await store.camelotMatrix() }
        }
        .onChange(of: store.project?.id) { _, _ in
            didInitializeKey = false
            syncInitialKeyIfNeeded()
            Task { await store.camelotMatrix() }
        }
    }

    // MARK: - Cabeçalho

    private var headerSection: some View {
        HStack(alignment: .bottom, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("HARMONIC MIXING")
                    .studioMono(size: 10, weight: .bold)
                    .tracking(1.4)
                    .foregroundStyle(Color.studioAccent)
                Text("Roda de Camelot")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("Músicas em tons vizinhos na roda de Camelot soam perfeitas juntas. Clique num setor para inspecionar faixas compatíveis e ouvir no Deck DJ.")
                    .font(.system(size: 13))
                    .foregroundStyle(Color.studioMuted)
            }

            Spacer()

            HStack(spacing: 8) {
                BadgePill("\(store.tracks.count) músicas", color: .studioAccent, icon: "music.note.list")
                if let pairCount = store.camelotMatrixData?.compatiblePairs.count {
                    BadgePill("\(pairCount) pares harmônicos", color: .studioOK, icon: "link")
                }
            }
        }
    }

    // MARK: - Roda Interativa (Canvas)

    private var wheelPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Anel interno: tons menores (A) · anel externo: tons maiores (B)")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                if let hoveredKey {
                    let note = MusicMetadata.camelotKeysMap[hoveredKey] ?? ""
                    Text("\(hoveredKey) · \(note)")
                        .studioMono(size: 11, weight: .semibold)
                        .foregroundStyle(MusicMetadata.camelotStyle(hoveredKey).foregroundColor)
                }
            }

            GeometryReader { geo in
                let side = min(geo.size.width, geo.size.height)
                let center = CGPoint(x: geo.size.width / 2, y: geo.size.height / 2)
                let scale = side / 500.0

                Canvas { context, size in
                    drawWheel(context: context, size: size)
                }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let loc):
                        hoveredKey = hitTestSector(point: loc, center: center, scale: scale)
                    case .ended:
                        hoveredKey = nil
                    }
                }
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onEnded { gesture in
                            if let code = hitTestSector(point: gesture.location, center: center, scale: scale) {
                                selectedKey = code
                            }
                        }
                )
            }
            .aspectRatio(1, contentMode: .fit)
            .frame(maxWidth: 520)
            .frame(maxWidth: .infinity)

            legendBar
        }
        .padding(20)
        .studioPanel()
    }

    private var legendBar: some View {
        HStack(spacing: 12) {
            legendItem(color: .studioAccent, text: "Selecionado")
            legendItem(color: .studioOK, text: "±1 / Relativo A·B")
            legendItem(color: .studioCue, text: "Sobe energia (+2)")
            Spacer()
            if store.plan != nil {
                HStack(spacing: 5) {
                    Circle()
                        .fill(Color.white)
                        .frame(width: 7, height: 7)
                    Text("Ordem do mix")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioMuted)
                }
            }
        }
        .padding(.top, 4)
    }

    private func legendItem(color: Color, text: String) -> some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 2)
                .fill(color.opacity(0.65))
                .frame(width: 10, height: 10)
            Text(text)
                .font(.system(size: 11))
                .foregroundStyle(Color.studioMuted)
        }
    }

    private func drawWheel(context: GraphicsContext, size: CGSize) {
        let side = min(size.width, size.height)
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let scale = side / 500.0

        // 12 setores x 2 anéis (externo B, interno A)
        for idx in 0..<12 {
            let num = idx + 1
            let startDeg = Double(idx) * 30.0 - 14.2
            let endDeg = Double(idx) * 30.0 + 14.2
            let col = MusicMetadata.camelotColors[num] ?? MusicMetadata.camelotColors[8]!
            let baseColor = Color(hex: col.hex)
            let textColor = Color(hex: col.text)

            for letter in ["B", "A"] {
                let code = "\(num)\(letter)"
                let rInner: CGFloat = (letter == "A" ? 88.0 : 158.0) * scale
                let rOuter: CGFloat = (letter == "A" ? 154.0 : 224.0) * scale

                let sectorPath = arcSectorPath(
                    center: center,
                    rInner: rInner,
                    rOuter: rOuter,
                    startDeg: startDeg,
                    endDeg: endDeg
                )

                let isSelected = normalizedCamelotCode(selectedKey) == code
                let isHovered = hoveredKey == code
                let neighborRel = Self.harmonicNeighborDescription(selected: selectedKey, candidate: code)
                let count = tracksByKey[code]?.count ?? 0

                let fillOpacity: Double
                let strokeOpacity: Double
                if isSelected {
                    fillOpacity = 0.58
                    strokeOpacity = 1.0
                } else if isHovered {
                    fillOpacity = neighborRel != nil ? 0.42 : 0.28
                    strokeOpacity = 0.85
                } else if neighborRel != nil {
                    fillOpacity = 0.30
                    strokeOpacity = 0.65
                } else if count > 0 {
                    fillOpacity = 0.22
                    strokeOpacity = 0.45
                } else {
                    fillOpacity = 0.08
                    strokeOpacity = 0.14
                }

                context.fill(sectorPath, with: .color(baseColor.opacity(fillOpacity)))
                context.stroke(
                    sectorPath,
                    with: .color(baseColor.opacity(strokeOpacity)),
                    lineWidth: isSelected ? 2.4 : (isHovered ? 1.8 : 1.1)
                )

                // Rótulo do código Camelot + tom musical
                let labelRadius = (rInner + rOuter) / 2.0
                let labelPos = polarPoint(center: center, radius: labelRadius, angleDeg: Double(idx) * 30.0)
                let codeFontSize = (letter == "A" ? 12.0 : 13.0) * scale
                let codeText = Text(code)
                    .font(.system(size: max(9, codeFontSize), weight: .bold, design: .monospaced))
                    .foregroundStyle(isSelected || count > 0 ? Color.white : textColor)
                context.draw(
                    context.resolve(codeText),
                    at: CGPoint(x: labelPos.x, y: labelPos.y - 5.5 * scale),
                    anchor: .center
                )

                let musicalName = MusicMetadata.camelotKeysMap[code] ?? ""
                let noteText = Text(musicalName)
                    .font(.system(size: max(7.5, 9.5 * scale), weight: .medium, design: .monospaced))
                    .foregroundStyle(Color(hex: "#E2E8F0").opacity(0.74))
                context.draw(
                    context.resolve(noteText),
                    at: CGPoint(x: labelPos.x, y: labelPos.y + 8.5 * scale),
                    anchor: .center
                )

                // Badge com quantidade de músicas na biblioteca para esse tom
                if count > 0 {
                    let bp = polarPoint(
                        center: center,
                        radius: rOuter - 11.0 * scale,
                        angleDeg: Double(idx) * 30.0 + 9.2
                    )
                    let badgeRadius = 7.5 * scale
                    let badgeRect = CGRect(
                        x: bp.x - badgeRadius,
                        y: bp.y - badgeRadius,
                        width: badgeRadius * 2,
                        height: badgeRadius * 2
                    )
                    context.fill(Path(ellipseIn: badgeRect), with: .color(Color(hex: "#11141B")))
                    context.stroke(Path(ellipseIn: badgeRect), with: .color(baseColor), lineWidth: 1.3)
                    let countText = Text("\(count)")
                        .font(.system(size: max(7, 8.5 * scale), weight: .bold, design: .monospaced))
                        .foregroundStyle(Color.white)
                    context.draw(context.resolve(countText), at: bp, anchor: .center)
                }
            }
        }

        // Overlay da trajetória harmônica do MixPlan
        if let plan = store.plan, plan.tracks.count >= 2 {
            let positions = planNodePositions(plan: plan, center: center, scale: scale)
            for idx in 0..<(plan.tracks.count - 1) {
                let p1 = positions[idx]
                let p2 = positions[idx + 1]
                let ctrl = CGPoint(
                    x: (p1.x + p2.x) * 0.5 * 0.76 + center.x * 0.24,
                    y: (p1.y + p2.y) * 0.5 * 0.76 + center.y * 0.24
                )
                var curve = Path()
                curve.move(to: p1)
                curve.addQuadCurve(to: p2, control: ctrl)
                context.stroke(
                    curve,
                    with: .color(Color.white.opacity(0.82)),
                    style: StrokeStyle(lineWidth: 2.0, dash: [5, 4])
                )

                // Seta direcional perto do destino
                drawArrowHead(context: context, from: ctrl, to: p2, tipInset: 12.0 * scale, size: 6.0 * scale)
            }

            for (idx, pos) in positions.enumerated() {
                let nodeR = 10.5 * scale
                let nodeRect = CGRect(x: pos.x - nodeR, y: pos.y - nodeR, width: nodeR * 2, height: nodeR * 2)
                context.fill(Path(ellipseIn: nodeRect), with: .color(Color(hex: "#ECEFF5")))
                context.stroke(Path(ellipseIn: nodeRect), with: .color(Color(hex: "#0A0C11")), lineWidth: 2.0)
                let numText = Text("\(idx + 1)")
                    .font(.system(size: max(8, 9.5 * scale), weight: .heavy, design: .monospaced))
                    .foregroundStyle(Color(hex: "#0A0C11"))
                context.draw(context.resolve(numText), at: pos, anchor: .center)
            }
        }

        // Hub central
        let hubR = 72.0 * scale
        let hubRect = CGRect(x: center.x - hubR, y: center.y - hubR, width: hubR * 2, height: hubR * 2)
        context.fill(Path(ellipseIn: hubRect), with: .color(Color(hex: "#11141B")))
        context.stroke(Path(ellipseIn: hubRect), with: .color(Color.white.opacity(0.12)), lineWidth: 1.5)

        let selStyle = MusicMetadata.camelotStyle(selectedKey)
        let hubCodeText = Text(normalizedCamelotCode(selectedKey))
            .font(.system(size: max(18, 26 * scale), weight: .heavy, design: .monospaced))
            .foregroundStyle(selStyle.foregroundColor)
        context.draw(
            context.resolve(hubCodeText),
            at: CGPoint(x: center.x, y: center.y - 17 * scale),
            anchor: .center
        )

        let musicalNote = MusicMetadata.camelotKeysMap[normalizedCamelotCode(selectedKey)] ?? ""
        let hubNoteText = Text(musicalNote)
            .font(.system(size: max(10, 12 * scale), weight: .semibold))
            .foregroundStyle(Color(hex: "#E2E8F0"))
        context.draw(
            context.resolve(hubNoteText),
            at: CGPoint(x: center.x, y: center.y + 6 * scale),
            anchor: .center
        )

        let countLabel = "\(matchingTracks.count) \(matchingTracks.count == 1 ? "música combina" : "músicas combinam")"
        let hubCountText = Text(countLabel)
            .font(.system(size: max(8.5, 10 * scale)))
            .foregroundStyle(Color(hex: "#A6AEBD"))
        context.draw(
            context.resolve(hubCountText),
            at: CGPoint(x: center.x, y: center.y + 24 * scale),
            anchor: .center
        )
    }

    // MARK: - Painel Direito: Faixas Compatíveis

    private var compatibleTracksPanel: some View {
        let selCode = normalizedCamelotCode(selectedKey)
        let musicalName = MusicMetadata.camelotKeysMap[selCode] ?? ""

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 8) {
                CamelotBadgeView(musicalKey: selCode)
                Text("Combinam com \(selCode)")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                if !musicalName.isEmpty {
                    Text("(\(musicalName))")
                        .font(.system(size: 13))
                        .foregroundStyle(Color.studioMuted)
                }
                Spacer()
                if exactKeyTracksCount > 0 {
                    BadgePill("\(exactKeyTracksCount) no tom", color: Color(hex: MusicMetadata.camelotStyle(selCode).hex))
                }
            }

            if matchingTracks.isEmpty {
                Text("Nenhuma música sua está num tom que combina com \(selCode).")
                    .font(.system(size: 13))
                    .foregroundStyle(Color.studioSubtle)
                    .padding(.vertical, 6)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(Array(matchingTracks.enumerated()), id: \.element.track.trackId) { idx, item in
                            trackMatchRow(track: item.track, relation: item.relation, isExact: item.isExact)
                            if idx < matchingTracks.count - 1 {
                                Divider().overlay(Color.studioLine)
                            }
                        }
                    }
                }
                .frame(maxHeight: 240)
            }
        }
        .padding(16)
        .studioPanel()
    }

    private func trackMatchRow(track: TrackSummary, relation: String, isExact: Bool) -> some View {
        let trackUrl = store.api.trackAudioURL(trackId: track.trackId).absoluteString
        let isThisPlaying = store.audioEngine.playing && store.playingUrl == trackUrl

        return HStack(spacing: 10) {
            Button {
                store.playTrack(track)
            } label: {
                ZStack {
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(isThisPlaying ? Color.studioAccentSoft : Color.studioRaised.opacity(0.65))
                        .frame(width: 30, height: 30)
                    if isThisPlaying {
                        PlayingBarsView(color: .studioAccent)
                    } else {
                        Image(systemName: "play.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(Color.studioMuted)
                    }
                }
            }
            .buttonStyle(.plain)
            .help("Ouvir \(track.name)")

            Button {
                navigateToTrack(track.trackId)
            } label: {
                VStack(alignment: .leading, spacing: 2) {
                    Text(track.name)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(Color.studioFG)
                        .lineLimit(1)
                    Text(relation)
                        .font(.system(size: 11))
                        .foregroundStyle(isExact ? Color.studioOK : Color.studioSubtle)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Abrir música no estúdio")

            CamelotBadgeView(musicalKey: track.key, compact: true)

            Text(String(format: "%.0f BPM", track.bpm))
                .studioMono(size: 12)
                .foregroundStyle(Color.studioMuted)
                .frame(width: 58, alignment: .trailing)

            Button {
                store.openConsoleWithTrack(track.trackId)
            } label: {
                Image(systemName: "dial.medium")
                    .font(.system(size: 12))
                    .foregroundStyle(Color.studioSubtle)
            }
            .buttonStyle(.plain)
            .help("Abrir no Deck DJ")
        }
        .padding(.vertical, 7)
    }

    // MARK: - Painel Direito: Pares Compatíveis (Matriz)

    private var compatiblePairsPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text("Pares compatíveis")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                Picker("Filtro de pares", selection: $pairFilterScope) {
                    ForEach(PairFilterScope.allCases) { scope in
                        Text(scope.label).tag(scope)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 150)
            }

            if filteredPairs.isEmpty {
                Text(
                    store.tracks.count < 2
                        ? "Adicione pelo menos 2 músicas para calcular a matriz harmônica."
                        : "Nenhum par harmônico compatível para este filtro."
                )
                .font(.system(size: 12.5))
                .foregroundStyle(Color.studioSubtle)
                .padding(.vertical, 4)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(Array(filteredPairs.enumerated()), id: \.element.id) { idx, pair in
                            compatiblePairRow(pair: pair)
                            if idx < filteredPairs.count - 1 {
                                Divider().overlay(Color.studioLine)
                            }
                        }
                    }
                }
                .frame(maxHeight: 220)
            }
        }
        .padding(16)
        .studioPanel()
    }

    private func compatiblePairRow(pair: CamelotCompatiblePair) -> some View {
        let fromTrack = tracksById[pair.fromId]
        let toTrack = tracksById[pair.toId]
        let scorePct = Int((pair.score * 100).rounded())
        let scoreColor: Color = scorePct >= 90 ? .studioOK : (scorePct >= 78 ? .studioAccent : .studioWarn)

        return HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Button {
                        if let fromTrack { store.playTrack(fromTrack) }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "play.fill")
                                .font(.system(size: 8.5))
                                .foregroundStyle(Color.studioAccent)
                            Text(fromTrack?.name ?? pair.fromId)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                                .lineLimit(1)
                        }
                    }
                    .buttonStyle(.plain)
                    .help("Ouvir faixa de origem")

                    Image(systemName: "arrow.right")
                        .font(.system(size: 10))
                        .foregroundStyle(Color.studioSubtle)

                    Button {
                        if let toTrack { store.playTrack(toTrack) }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "play.fill")
                                .font(.system(size: 8.5))
                                .foregroundStyle(Color.studioDeckB)
                            Text(toTrack?.name ?? pair.toId)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(Color.studioFG)
                                .lineLimit(1)
                        }
                    }
                    .buttonStyle(.plain)
                    .help("Ouvir faixa de destino")
                }

                HStack(spacing: 6) {
                    if let fromTrack, let toTrack {
                        Text("\(fromTrack.key) → \(toTrack.key)")
                            .studioMono(size: 10.5, weight: .semibold)
                            .foregroundStyle(Color.studioMuted)
                    }
                    Text(pair.relation)
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioSubtle)
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            if pair.pitchShift != 0 {
                let sign = pair.pitchShift > 0 ? "+" : ""
                BadgePill("\(sign)\(pair.pitchShift) st", color: .studioCue)
            } else {
                BadgePill("0 st", color: .studioSubtle)
            }

            BadgePill("\(scorePct)%", color: scoreColor)
        }
        .padding(.vertical, 7)
    }

    // MARK: - Painel Direito: Caminho do Mix

    private var mixPathPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Caminho do mix")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Color.studioFG)

            if let plan = store.plan, !plan.tracks.isEmpty {
                VStack(spacing: 0) {
                    ForEach(Array(plan.tracks.enumerated()), id: \.element.id) { idx, entry in
                        let cs = MusicMetadata.camelotStyle(entry.key)
                        let trNext = plan.transitions.indices.contains(idx) ? plan.transitions[idx] : nil

                        HStack(spacing: 10) {
                            Text("\(idx + 1)")
                                .studioMono(size: 11, weight: .semibold)
                                .foregroundStyle(Color.studioMuted)
                                .frame(width: 22, height: 22)
                                .background(Circle().fill(Color.studioHover))

                            Button {
                                if let tid = entry.trackId {
                                    navigateToTrack(tid)
                                }
                            } label: {
                                Text(entry.name)
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundStyle(Color.studioFG)
                                    .lineLimit(1)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .buttonStyle(.plain)

                            let pitchText = entry.pitchShiftSemitones != 0
                                ? " (\(entry.pitchShiftSemitones > 0 ? "+" : "−")\(abs(entry.pitchShiftSemitones)))"
                                : ""
                            Text("\(entry.key)\(pitchText)")
                                .studioMono(size: 12, weight: .semibold)
                                .foregroundStyle(cs.foregroundColor)

                            if let trNext {
                                Text("combina \(Int((trNext.camelotScore * 100).rounded()))%")
                                    .studioMono(size: 11)
                                    .foregroundStyle(Color.studioSubtle)
                                    .frame(width: 88, alignment: .trailing)
                            }
                        }
                        .padding(.vertical, 6)

                        if idx < plan.tracks.count - 1 {
                            Divider().overlay(Color.studioLine)
                        }
                    }
                }
            } else {
                Text("Crie o mix para ver o caminho dele desenhado na roda.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(16)
        .studioPanel()
    }

    // MARK: - Helpers Geométricos e Harmônicos

    private func syncInitialKeyIfNeeded() {
        guard !didInitializeKey else { return }
        if let firstPlan = store.plan?.tracks.first {
            selectedKey = normalizedCamelotCode(firstPlan.key)
            didInitializeKey = true
        } else if let firstTrack = store.tracks.first {
            selectedKey = normalizedCamelotCode(firstTrack.key)
            didInitializeKey = true
        }
    }

    private func navigateToTrack(_ trackId: String) {
        store.selectedTrackId = trackId
        if let plan = store.plan,
           let idx = plan.tracks.firstIndex(where: { $0.trackId == trackId }) {
            store.selectInMix(.track(index: idx))
            store.setTab(.mix)
        } else {
            store.setTab(.library)
        }
    }

    private func normalizedCamelotCode(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        let num = MusicMetadata.parseCamelotNumber(trimmed)
        let suffix = trimmed.last == "B" ? "B" : "A"
        return "\(num)\(suffix)"
    }

    private func polarPoint(center: CGPoint, radius: CGFloat, angleDeg: Double) -> CGPoint {
        let rad = (angleDeg - 90.0) * .pi / 180.0
        return CGPoint(
            x: center.x + radius * CGFloat(cos(rad)),
            y: center.y + radius * CGFloat(sin(rad))
        )
    }

    private func arcSectorPath(
        center: CGPoint,
        rInner: CGFloat,
        rOuter: CGFloat,
        startDeg: Double,
        endDeg: Double
    ) -> Path {
        var path = Path()
        let pOuterStart = polarPoint(center: center, radius: rOuter, angleDeg: startDeg)
        let pInnerEnd = polarPoint(center: center, radius: rInner, angleDeg: endDeg)
        path.move(to: pOuterStart)
        path.addArc(
            center: center,
            radius: rOuter,
            startAngle: .degrees(startDeg - 90.0),
            endAngle: .degrees(endDeg - 90.0),
            clockwise: false
        )
        path.addLine(to: pInnerEnd)
        path.addArc(
            center: center,
            radius: rInner,
            startAngle: .degrees(endDeg - 90.0),
            endAngle: .degrees(startDeg - 90.0),
            clockwise: true
        )
        path.closeSubpath()
        return path
    }

    private func hitTestSector(point: CGPoint, center: CGPoint, scale: CGFloat) -> String? {
        let dx = point.x - center.x
        let dy = point.y - center.y
        let r = hypot(dx, dy)

        let innerMin: CGFloat = 86.0 * scale
        let innerMax: CGFloat = 155.0 * scale
        let outerMin: CGFloat = 157.0 * scale
        let outerMax: CGFloat = 226.0 * scale

        let letter: String
        if r >= innerMin && r <= innerMax {
            letter = "A"
        } else if r >= outerMin && r <= outerMax {
            letter = "B"
        } else {
            return nil
        }

        // Ângulo 0° fica às 12h, crescendo em sentido horário
        var deg = atan2(dy, dx) * 180.0 / .pi + 90.0
        while deg < 0 { deg += 360.0 }
        while deg >= 360.0 { deg -= 360.0 }

        let shifted = (deg + 15.0).truncatingRemainder(dividingBy: 360.0)
        let idx = Int(shifted / 30.0) % 12
        let num = idx + 1
        return "\(num)\(letter)"
    }

    private func planNodePositions(plan: MixPlanData, center: CGPoint, scale: CGFloat) -> [CGPoint] {
        var groups: [String: [Int]] = [:]
        for (idx, track) in plan.tracks.enumerated() {
            let code = normalizedCamelotCode(track.key)
            groups[code, default: []].append(idx)
        }

        return plan.tracks.enumerated().map { idx, track in
            let code = normalizedCamelotCode(track.key)
            let num = MusicMetadata.parseCamelotNumber(code)
            let letter = code.last == "B" ? "B" : "A"
            let siblings = groups[code] ?? [idx]
            let rank = siblings.firstIndex(of: idx) ?? 0
            let spreadDeg = siblings.count > 1 ? Double(rank) - Double(siblings.count - 1) / 2.0 : 0.0
            let angle = Double(num - 1) * 30.0 + spreadDeg * 11.0
            let radius = (letter == "A" ? 132.0 : 194.0) * scale
            return polarPoint(center: center, radius: radius, angleDeg: angle)
        }
    }

    private func drawArrowHead(
        context: GraphicsContext,
        from: CGPoint,
        to: CGPoint,
        tipInset: CGFloat,
        size: CGFloat
    ) {
        let dx = to.x - from.x
        let dy = to.y - from.y
        let len = hypot(dx, dy)
        guard len > 1e-3 else { return }
        let ux = dx / len
        let uy = dy / len
        let tip = CGPoint(x: to.x - ux * tipInset, y: to.y - uy * tipInset)
        let back = CGPoint(x: tip.x - ux * size * 1.6, y: tip.y - uy * size * 1.6)
        let perpX = -uy * size * 0.85
        let perpY = ux * size * 0.85

        var arrow = Path()
        arrow.move(to: tip)
        arrow.addLine(to: CGPoint(x: back.x + perpX, y: back.y + perpY))
        arrow.addLine(to: CGPoint(x: back.x - perpX, y: back.y - perpY))
        arrow.closeSubpath()
        context.fill(arrow, with: .color(.white))
    }

    private static func harmonicNeighborDescription(selected: String, candidate: String) -> String? {
        let sTrim = selected.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        let cTrim = candidate.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        let n1 = MusicMetadata.parseCamelotNumber(sTrim)
        let l1 = sTrim.last == "B" ? "B" : "A"
        let n2 = MusicMetadata.parseCamelotNumber(cTrim)
        let l2 = cTrim.last == "B" ? "B" : "A"

        if n1 == n2 && l1 == l2 {
            return "Mesmo tom"
        }

        var diff = (n2 - n1) % 12
        if diff > 6 { diff -= 12 }
        if diff < -5 { diff += 12 }

        if diff == 0 && l1 != l2 { return "Relativo maior/menor" }
        if diff == 1 && l1 == l2 { return "Tom vizinho (+1 energia)" }
        if diff == -1 && l1 == l2 { return "Tom vizinho (−1)" }
        if diff == 2 && l1 == l2 { return "Sobe a energia (+2)" }
        if abs(diff) == 1 && l1 != l2 { return "Diagonal, combina com cuidado" }
        return nil
    }
}

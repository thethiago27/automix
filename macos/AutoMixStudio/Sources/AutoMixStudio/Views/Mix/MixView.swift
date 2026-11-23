import AutoMixCore
import SwiftUI
import UniformTypeIdentifiers

public struct MixView: View {
    public let store: StudioStore

    @State private var auditioningIndex: Int?
    @State private var draggedTrackId: String?
    @State private var dropTargetTrackId: String?
    @State private var isReauditing = false
    @State private var isSavingPlan = false
    @State private var isResolvingPendingReview = false

    public init(store: StudioStore) {
        self.store = store
    }

    private var trackById: [String: TrackSummary] {
        Dictionary(uniqueKeysWithValues: store.tracks.map { ($0.trackId, $0) })
    }

    public var body: some View {
        if let plan = store.plan, !plan.tracks.isEmpty {
            let safeSelection = resolvedSelection(for: plan)
            let byId = trackById

            VStack(spacing: 0) {
                topHeaderAndTimeline(plan: plan, selection: safeSelection)

                Divider()

                HSplitView {
                    setlistColumn(plan: plan, selection: safeSelection, byId: byId)
                        .frame(minWidth: 320, idealWidth: 370, maxWidth: 440)

                    detailPane(plan: plan, selection: safeSelection)
                        .frame(minWidth: 500, maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .background(Color.studioBase)
        } else {
            emptyStateView
        }
    }

    // MARK: - Estado Vazio

    private var emptyStateView: some View {
        ContentUnavailableView {
            Label("Ainda não há mix montado", systemImage: "slider.horizontal.3")
        } description: {
            Text(
                store.tracks.count >= 2
                    ? "Você tem \(store.tracks.count) músicas prontas no crate. Crie o mix automático ou abra um arquivo mix.yaml existente."
                    : "Adicione pelo menos 2 músicas na biblioteca para o AutoMix montar o set ou abra um arquivo mix.yaml."
            )
        } actions: {
            Button {
                if store.tracks.count >= 2 {
                    NotificationCenter.default.post(name: .studioOpenCreateMix, object: nil)
                } else {
                    store.setTab(.library)
                }
            } label: {
                Label("Criar Mix Automático", systemImage: "wand.and.stars")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)

            Button {
                Task { await store.pickAndLoadPlan() }
            } label: {
                Label("Abrir YAML", systemImage: "doc.text")
            }
            .buttonStyle(.bordered)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.studioBase)
    }

    // MARK: - Cabeçalho + Auditoria + Timeline Panorâmica

    @ViewBuilder
    private func topHeaderAndTimeline(
        plan: MixPlanData,
        selection: MixSelection
    ) -> some View {
        let transitionIssues = plan.transitions.indices.map {
            AuditTranslator.issuesFor(store.audit, target: "transition:\($0)")
        }
        let needAttention = transitionIssues.filter { AuditTranslator.worstLevel($0) != nil }.count
        let setlistIssues = AuditTranslator.issuesFor(store.audit, target: "setlist")

        VStack(alignment: .leading, spacing: 10) {
            if let pending = store.pendingReview {
                pendingReviewBanner(pending: pending)
            }

            HStack(alignment: .center, spacing: 10) {
                HStack(spacing: 8) {
                    if let mode = plan.master.mixMode {
                        let modeShort = MusicMetadata.mixModes.first { $0.value == mode }?.short ?? mode.rawValue
                        BadgePill(modeShort, color: .studioAccent)
                    }

                    Text("\(plan.tracks.count) faixas · \(MusicMetadata.formatTime(plan.estimatedDurationSec)) · \(MusicMetadata.energyArcTitle(plan.master.energyArc))")
                        .studioNumericFont(.subheadline)
                        .foregroundStyle(Color.studioMuted)
                        .lineLimit(1)
                }

                if let audit = store.audit {
                    auditSummaryStrip(
                        audit: audit,
                        needAttention: needAttention
                    )
                }

                if let lastReview = store.lastReview {
                    Button {
                        store.reviewOpen = true
                    } label: {
                        BadgePill(
                            "IA \(Int(lastReview.scoreBefore.rounded()))→\(Int(lastReview.scoreAfter.rounded()))",
                            color: .studioFX,
                            icon: "sparkles"
                        )
                    }
                    .buttonStyle(.plain)
                    .help("Ver relatório da última revisão por IA")
                }

                Spacer(minLength: 8)

                headerActionButtons(plan: plan)
            }

            if let first = setlistIssues.first {
                Label(first.title, systemImage: first.level == .info ? "info.circle.fill" : "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(first.level.studioColor)
                    .lineLimit(1)
            }

            // Ribbon panorâmico clicável do setlist
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(Array(plan.tracks.enumerated()), id: \.element.id) { i, entry in
                        let cs = MusicMetadata.camelotStyle(entry.key)
                        let keyAccent = Color.studioAdaptiveHex(cs.hex)
                        let isSelected = selection == .track(index: i)
                        let url = entry.trackId.map { store.api.trackAudioURL(trackId: $0).absoluteString }
                        let isPlayingThis = store.audioEngine.playing && url != nil && store.playingUrl == url

                        Button {
                            store.selectInMix(.track(index: i))
                        } label: {
                            VStack(alignment: .leading, spacing: 3) {
                                Rectangle()
                                    .fill(keyAccent.opacity(isSelected ? 1.0 : 0.65))
                                    .frame(height: 2.5)

                                HStack(spacing: 4) {
                                    Text("\(i + 1)")
                                        .studioNumericFont(.caption2, weight: .bold)
                                        .foregroundStyle(Color.studioSubtle)
                                    if isPlayingThis {
                                        PlayingBarsView()
                                    }
                                    Text(entry.name)
                                        .font(.caption.weight(.medium))
                                        .foregroundStyle(isSelected || isPlayingThis ? Color.studioFG : Color.studioFG.opacity(0.88))
                                        .lineLimit(1)
                                    Spacer(minLength: 4)
                                    Text(entry.key)
                                        .studioNumericFont(.caption2, weight: .semibold)
                                        .foregroundStyle(cs.foregroundColor)
                                }
                                .padding(.horizontal, 8)

                                HStack {
                                    Text("\(Int(entry.bpm.rounded())) BPM")
                                    Spacer()
                                    Text(MusicMetadata.formatTime(entry.playableSec))
                                }
                                .studioNumericFont(.caption2)
                                .foregroundStyle(Color.studioSubtle)
                                .padding(.horizontal, 8)
                                .padding(.bottom, 5)
                            }
                            .frame(width: max(120, min(204, CGFloat(entry.playableSec) * 0.9)))
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.studioPanel)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .strokeBorder(isSelected ? Color.accentColor : Color.studioLine, lineWidth: isSelected ? 1.5 : 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        .buttonStyle(.plain)

                        if plan.transitions.indices.contains(i) {
                            let tr = plan.transitions[i]
                            let trSelected = selection == .transition(index: i)
                            let trLevel = AuditTranslator.worstLevel(transitionIssues[i])
                            let trMeta = MusicMetadata.transitionStyleMeta[tr.style]
                            let trColor = trMeta?.swiftUIColor ?? .studioAccent
                            let dotColor: Color = trLevel == .critical
                                ? .studioBad
                                : (trLevel == .warning ? .studioWarn : trColor)

                            Button {
                                store.selectInMix(.transition(index: i))
                            } label: {
                                VStack(spacing: 3) {
                                    Circle()
                                        .fill(dotColor)
                                        .frame(width: 7, height: 7)
                                    Text("\(tr.beats)b")
                                        .studioNumericFont(.caption2, weight: .bold)
                                        .foregroundStyle(trSelected ? Color.accentColor : Color.studioMuted)
                                }
                                .frame(width: 36, height: 42)
                                .background(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .fill(trSelected ? Color.accentColor.opacity(0.14) : Color.studioPanel)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(trSelected ? Color.accentColor : Color.studioLine, lineWidth: trSelected ? 1.5 : 1)
                                )
                            }
                            .buttonStyle(.plain)
                            .help("Transição \(i + 1): \(trMeta?.title ?? tr.style.rawValue) (\(tr.beats) batidas)")
                        }
                    }
                }
                .padding(6)
            }
            .studioCard(cornerRadius: 10)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(Color.studioPanel)
    }

    @ViewBuilder
    private func headerActionButtons(plan: MixPlanData) -> some View {
        HStack(spacing: 6) {
            HStack(spacing: 4) {
                Button {
                    Task { await store.undoPlan() }
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(plan.canUndo != true || store.isBusy)
                .help(plan.undoLabel.map { "Desfazer: \($0) (⌘Z)" } ?? "Desfazer (⌘Z)")
                .accessibilityLabel("Desfazer")

                Button {
                    Task { await store.redoPlan() }
                } label: {
                    Image(systemName: "arrow.uturn.forward")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(plan.canRedo != true || store.isBusy)
                .help(plan.redoLabel.map { "Refazer: \($0) (⇧⌘Z)" } ?? "Refazer (⇧⌘Z)")
                .accessibilityLabel("Refazer")
            }

            Divider()
                .frame(height: 18)

            Button {
                Task {
                    isReauditing = true
                    defer { isReauditing = false }
                    await store.refreshAudit()
                }
            } label: {
                HStack(spacing: 4) {
                    if isReauditing {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: "arrow.clockwise")
                    }
                    Text("Reauditar")
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(store.isBusy || isReauditing)
            .help("Executar nova auditoria automática do mix")

            Button {
                Task {
                    isSavingPlan = true
                    defer { isSavingPlan = false }
                    await store.savePlan()
                }
            } label: {
                HStack(spacing: 4) {
                    if isSavingPlan {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: "square.and.arrow.down")
                    }
                    Text("Salvar")
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(store.isBusy || isSavingPlan)
            .help("Salvar alterações no mix.yaml do projeto")
        }
    }

    @ViewBuilder
    private func pendingReviewBanner(pending: PendingReviewData) -> some View {
        let diffCount = pending.review.changes.count
        let userDiffCount = pending.userChanges.count
        let hasConflict = !pending.userChanges.isEmpty

        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(Color.studioWarn)

            VStack(alignment: .leading, spacing: 2) {
                Text(
                    hasConflict
                        ? "Revisão por IA pendente · conflito com edições recentes"
                        : "Revisão por IA pronta para aplicar"
                )
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Color.studioFG)

                Text(
                    "\(diffCount) \(diffCount == 1 ? "sugestão" : "sugestões") da IA"
                        + (userDiffCount > 0 ? " vs \(userDiffCount) \(userDiffCount == 1 ? "alteração sua" : "alterações suas")" : "")
                        + " · nota \(Int(pending.review.scoreBefore.rounded())) → \(Int(pending.review.scoreAfter.rounded()))"
                )
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioMuted)
            }

            Spacer()

            HStack(spacing: 6) {
                Button("Descartar", role: .destructive) {
                    Task {
                        isResolvingPendingReview = true
                        defer { isResolvingPendingReview = false }
                        await store.discardPendingReview()
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(store.isBusy || isResolvingPendingReview)

                if hasConflict {
                    Button("Ver e Resolver…") {
                        store.reviewOpen = true
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(isResolvingPendingReview)
                } else {
                    Button("Detalhes…") {
                        store.reviewOpen = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(isResolvingPendingReview)

                    Button("Aplicar Revisão") {
                        Task {
                            isResolvingPendingReview = true
                            defer { isResolvingPendingReview = false }
                            await store.applyPendingReview(overwrite: false)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(store.isBusy || isResolvingPendingReview)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .fill(Color.studioWarn.opacity(0.11))
                .overlay(
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .strokeBorder(Color.studioWarn.opacity(0.42), lineWidth: 1)
                )
        )
    }

    @ViewBuilder
    private func auditSummaryStrip(
        audit: MixAuditData,
        needAttention: Int
    ) -> some View {
        let score = Int(audit.overallScore.rounded())
        let scoreColor: Color = score >= 85 ? .studioOK : (score >= 70 ? .studioWarn : .studioBad)
        let isClean = audit.criticalCount == 0 && audit.warningCount == 0 && needAttention == 0

        HStack(spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 1) {
                Text("\(score)")
                    .studioNumericFont(.caption, weight: .bold)
                    .foregroundStyle(scoreColor)
                Text("/100")
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioSubtle)
            }

            Divider()
                .frame(height: 12)

            if isClean {
                Label("Limpo", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Color.studioOK)
            } else {
                HStack(spacing: 6) {
                    if audit.criticalCount > 0 {
                        Label("\(audit.criticalCount)", systemImage: "xmark.octagon.fill")
                            .studioNumericFont(.caption, weight: .medium)
                            .foregroundStyle(Color.studioBad)
                    }
                    if audit.warningCount > 0 {
                        Label("\(audit.warningCount)", systemImage: "exclamationmark.triangle.fill")
                            .studioNumericFont(.caption, weight: .medium)
                            .foregroundStyle(Color.studioWarn)
                    }
                }
            }

            Text("· H \(Int((audit.averageHarmonicCompat * 100).rounded()))% · BPM \(Int((audit.averageBpmCompat * 100).rounded()))%")
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioMuted)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(
            Capsule()
                .fill(scoreColor.opacity(0.10))
        )
        .overlay(
            Capsule()
                .strokeBorder(scoreColor.opacity(0.30), lineWidth: 1)
        )
        .fixedSize()
        .help(
            "Nota geral \(score)/100 · Harmonia \(Int((audit.averageHarmonicCompat * 100).rounded()))% · BPM \(Int((audit.averageBpmCompat * 100).rounded()))% · \(audit.criticalCount) crítico(s), \(audit.warningCount) atenção"
        )
    }

    // MARK: - Coluna Esquerda (Setlist / Timeline)

    @ViewBuilder
    private func setlistColumn(
        plan: MixPlanData,
        selection: MixSelection,
        byId: [String: TrackSummary]
    ) -> some View {
        ScrollView {
            LazyVStack(spacing: 2) {
                ForEach(Array(plan.tracks.enumerated()), id: \.element.id) { i, entry in
                    setlistTrackCard(
                        plan: plan,
                        entry: entry,
                        index: i,
                        summary: entry.trackId.flatMap { byId[$0] },
                        selected: selection == .track(index: i)
                    )

                    if plan.transitions.indices.contains(i) {
                        setlistTransitionConnector(
                            tr: plan.transitions[i],
                            index: i,
                            selected: selection == .transition(index: i)
                        )
                    }
                }
            }
            .padding(12)
        }
        .studioScrollEdgeEffect()
        .background(Color.studioPanel.opacity(0.65))
    }

    @ViewBuilder
    private func setlistTrackCard(
        plan: MixPlanData,
        entry: PlanTrackEntry,
        index: Int,
        summary: TrackSummary?,
        selected: Bool
    ) -> some View {
        let trackURL = entry.trackId.map { store.api.trackAudioURL(trackId: $0).absoluteString }
        let playingThis = store.audioEngine.playing && trackURL != nil && store.playingUrl == trackURL
        let trackIssues = AuditTranslator.issuesFor(store.audit, target: "track:\(entry.id)")
        let trackSeverity = AuditTranslator.worstLevel(trackIssues)
        let isDropTarget = dropTargetTrackId == entry.id && draggedTrackId != entry.id

        HStack(spacing: 6) {
            Button {
                store.selectInMix(.track(index: index))
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "line.3.horizontal")
                        .font(.caption2)
                        .foregroundStyle(Color.studioSubtle)
                        .help("Arraste para reordenar a faixa no setlist")

                    ZStack {
                        Circle()
                            .fill(selected ? Color.accentColor : Color.studioRaised)
                            .frame(width: 24, height: 24)
                            .overlay(
                                Circle()
                                    .strokeBorder(selected ? Color.accentColor : Color.studioLine, lineWidth: 1)
                            )
                        Text("\(index + 1)")
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(selected ? Color.white : Color.studioMuted)
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            if playingThis {
                                PlayingBarsView()
                            }
                            Text(entry.name)
                                .font(.body.weight(.medium))
                                .foregroundStyle(playingThis ? Color.studioAccent : Color.studioFG)
                                .lineLimit(1)

                            if let trackSeverity {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .font(.caption)
                                    .foregroundStyle(trackSeverity.studioColor)
                            }
                        }

                        HStack(spacing: 6) {
                            CamelotBadgeView(musicalKey: entry.key, compact: true)

                            if entry.pitchShiftSemitones != 0 {
                                Text("\(entry.pitchShiftSemitones > 0 ? "+" : "")\(entry.pitchShiftSemitones)st")
                                    .studioNumericFont(.caption2, weight: .semibold)
                                    .foregroundStyle(Color.studioCue)
                            }

                            Text("\(Int(entry.bpm.rounded())) BPM · \(MusicMetadata.formatTime(entry.playableSec))")
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioSubtle)

                            if !entry.fx.isEmpty {
                                Label("\(entry.fx.count)", systemImage: "wand.and.stars")
                                    .studioNumericFont(.caption2)
                                    .foregroundStyle(Color.studioFX)
                            }
                            if !entry.loops.isEmpty {
                                Label("\(entry.loops.count)", systemImage: "repeat")
                                    .studioNumericFont(.caption2)
                                    .foregroundStyle(Color.studioAccent)
                            }
                            if !entry.cuts.isEmpty {
                                Label("\(entry.cuts.count)", systemImage: "scissors")
                                    .studioNumericFont(.caption2)
                                    .foregroundStyle(Color.studioDeckB)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.vertical, 8)
                .padding(.leading, 8)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            HStack(spacing: 2) {
                Button {
                    moveTrack(from: index, delta: -1, in: plan, selection: store.mixSelection)
                } label: {
                    Image(systemName: "arrow.up")
                        .frame(width: 20, height: 20)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .disabled(index == 0 || store.isBusy)
                .help("Subir \(entry.name)")

                Button {
                    moveTrack(from: index, delta: 1, in: plan, selection: store.mixSelection)
                } label: {
                    Image(systemName: "arrow.down")
                        .frame(width: 20, height: 20)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .disabled(index == plan.tracks.count - 1 || store.isBusy)
                .help("Descer \(entry.name)")

                Button {
                    if playingThis {
                        store.audioEngine.pause()
                    } else if let summary {
                        store.playTrack(summary, at: entry.cueInSec)
                    }
                } label: {
                    Image(systemName: playingThis ? "pause.circle.fill" : "play.circle")
                        .font(.body)
                        .foregroundStyle(playingThis ? Color.studioAccent : Color.studioMuted)
                        .frame(width: 24, height: 24)
                }
                .buttonStyle(.borderless)
                .disabled(summary == nil)
                .help(playingThis ? "Pausar \(entry.name)" : "Ouvir \(entry.name)")
            }
            .padding(.trailing, 8)
        }
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(selected ? Color.accentColor.opacity(0.14) : Color.clear)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(
                    isDropTarget ? Color.accentColor : (selected ? Color.accentColor.opacity(0.45) : Color.clear),
                    lineWidth: isDropTarget ? 1.5 : 1
                )
        )
        .overlay(alignment: .top) {
            if isDropTarget {
                Capsule()
                    .fill(Color.accentColor)
                    .frame(height: 2)
                    .padding(.horizontal, 6)
                    .offset(y: -1)
            }
        }
        .onDrag {
            draggedTrackId = entry.id
            return NSItemProvider(object: entry.id as NSString)
        }
        .onDrop(
            of: [UTType.text, UTType.plainText],
            delegate: TrackReorderDropDelegate(
                targetId: entry.id,
                plan: plan,
                draggedTrackId: $draggedTrackId,
                dropTargetTrackId: $dropTargetTrackId,
                onReorder: { newOrder, movedFrom, movedTo in
                    Task {
                        await store.reorderPlanTracks(newOrder)
                        if case .track(let selIdx) = store.mixSelection {
                            if selIdx == movedFrom {
                                store.selectInMix(.track(index: movedTo))
                            }
                        }
                    }
                }
            )
        )
    }

    @ViewBuilder
    private func setlistTransitionConnector(
        tr: PlanTransition,
        index: Int,
        selected: Bool
    ) -> some View {
        let issues = AuditTranslator.issuesFor(store.audit, target: "transition:\(index)")
        let severity = AuditTranslator.worstLevel(issues)
        let meta = MusicMetadata.transitionStyleMeta[tr.style]
        let styleColor = meta?.swiftUIColor ?? .studioAccent
        let audUrl = tr.audition.map { store.api.resolveURL($0.audioUrl)?.absoluteString ?? $0.audioUrl }
        let isPlayingTr = store.audioEngine.playing && audUrl != nil && store.playingUrl == audUrl

        HStack(spacing: 0) {
            ZStack {
                RoundedRectangle(cornerRadius: 1)
                    .fill(selected ? Color.accentColor : Color.studioLineStrong)
                    .frame(width: 2)
                    .padding(.vertical, 2)
            }
            .frame(width: 34)

            HStack(spacing: 6) {
                Button {
                    store.selectInMix(.transition(index: index))
                } label: {
                    HStack(spacing: 8) {
                        if let severity {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.caption)
                                .foregroundStyle(severity.studioColor)
                        } else if store.audit != nil {
                            Image(systemName: "checkmark.circle.fill")
                                .font(.caption)
                                .foregroundStyle(Color.studioOK)
                        } else {
                            Circle()
                                .fill(styleColor)
                                .frame(width: 7, height: 7)
                        }

                        Text(meta?.title ?? tr.style.rawValue)
                            .font(.subheadline.weight(selected ? .semibold : .regular))
                            .foregroundStyle(selected ? Color.studioFG : Color.studioMuted)
                            .lineLimit(1)

                        Text("· \(tr.beats)b")
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioSubtle)

                        Spacer()

                        Text("\(Int((tr.camelotScore * 100).rounded()))%")
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioSubtle)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                Button {
                    if isPlayingTr {
                        store.audioEngine.pause()
                    } else {
                        Task {
                            auditioningIndex = index
                            defer { auditioningIndex = nil }
                            _ = await store.auditionTransition(index)
                        }
                    }
                } label: {
                    Group {
                        if auditioningIndex == index {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: isPlayingTr ? "pause.circle.fill" : "play.circle")
                                .font(.subheadline)
                                .foregroundStyle(isPlayingTr ? Color.studioFX : Color.studioMuted)
                        }
                    }
                    .frame(width: 24, height: 24)
                }
                .buttonStyle(.borderless)
                .disabled(auditioningIndex != nil && auditioningIndex != index)
                .padding(.trailing, 6)
                .help(isPlayingTr ? "Pausar transição" : "Ouvir transição \(index + 1)")
            }
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(selected ? Color.accentColor.opacity(0.14) : Color.studioRaised)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(selected ? Color.accentColor.opacity(0.55) : Color.studioLine, lineWidth: 1)
            )
            .padding(.vertical, 3)
        }
    }

    // MARK: - Painel de Detalhes

    @ViewBuilder
    private func detailPane(plan: MixPlanData, selection: MixSelection) -> some View {
        ScrollView {
            VStack(alignment: .leading) {
                switch selection {
                case .transition(let idx) where plan.transitions.indices.contains(idx):
                    TransitionDetailView(
                        store: store,
                        index: idx,
                        auditioningIndex: $auditioningIndex
                    )
                    .id("transition-\(plan.transitions[idx].fromId)-\(plan.transitions[idx].toId)")

                case .track(let idx) where plan.tracks.indices.contains(idx):
                    TrackDetailView(store: store, index: idx)
                        .id("track-\(plan.tracks[idx].id)")

                default:
                    if !plan.tracks.isEmpty {
                        TrackDetailView(store: store, index: 0)
                    }
                }
            }
            .frame(maxWidth: 960, alignment: .leading)
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .studioScrollEdgeEffect()
        .background(Color.studioBase)
    }

    // MARK: - Helpers

    private func resolvedSelection(for plan: MixPlanData) -> MixSelection {
        switch store.mixSelection {
        case .transition(let idx) where plan.transitions.indices.contains(idx):
            return .transition(index: idx)
        case .track(let idx) where plan.tracks.indices.contains(idx):
            return .track(index: idx)
        default:
            return plan.transitions.isEmpty ? .track(index: 0) : .transition(index: 0)
        }
    }

    private func moveTrack(from index: Int, delta: Int, in plan: MixPlanData, selection: MixSelection) {
        let target = index + delta
        guard plan.tracks.indices.contains(index), plan.tracks.indices.contains(target) else { return }
        var ids = plan.tracks.map(\.id)
        let moved = ids.remove(at: index)
        ids.insert(moved, at: target)
        Task {
            await store.reorderPlanTracks(ids)
            if case .track(let selIdx) = selection, selIdx == index {
                store.selectInMix(.track(index: target))
            }
        }
    }
}

private struct TrackReorderDropDelegate: DropDelegate {
    let targetId: String
    let plan: MixPlanData
    @Binding var draggedTrackId: String?
    @Binding var dropTargetTrackId: String?
    let onReorder: ([String], Int, Int) -> Void

    func dropEntered(info: DropInfo) {
        if draggedTrackId != targetId {
            dropTargetTrackId = targetId
        }
    }

    func dropExited(info: DropInfo) {
        if dropTargetTrackId == targetId {
            dropTargetTrackId = nil
        }
    }

    func dropUpdated(info: DropInfo) -> DropProposal? {
        DropProposal(operation: .move)
    }

    func performDrop(info: DropInfo) -> Bool {
        defer {
            draggedTrackId = nil
            dropTargetTrackId = nil
        }

        guard let sourceId = draggedTrackId,
              sourceId != targetId,
              let fromIndex = plan.tracks.firstIndex(where: { $0.id == sourceId }),
              let toIndex = plan.tracks.firstIndex(where: { $0.id == targetId }) else {
            return false
        }

        var ids = plan.tracks.map(\.id)
        let moved = ids.remove(at: fromIndex)
        ids.insert(moved, at: toIndex)
        onReorder(ids, fromIndex, toIndex)
        return true
    }
}

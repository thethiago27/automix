import AppKit
import AutoMixCore
import SwiftUI

/// Janela principal nativa do AutoMix Studio no macOS:
/// `NavigationSplitView` + toolbar unificada + avisos/toasts + dock de transporte DJ persistente.
public struct MainWindowView: View {
    @Bindable private var store: StudioStore
    @Environment(\.colorScheme) private var colorScheme

    @State private var showCreateMixSheet = false
    @State private var showBackendLogs = false
    @State private var keyMonitor: Any?

    public init(store: StudioStore) {
        self.store = store
    }

    private var primaryTabs: [StudioTab] {
        [.library, .mix, .export]
    }

    private var toolTabs: [StudioTab] {
        [.console, .camelot, .fxlab, .trainer, .yaml]
    }

    private var sidebarSelection: Binding<StudioTab?> {
        Binding(
            get: { store.tab },
            set: { next in
                if let next {
                    store.setTab(next)
                }
            }
        )
    }

    private var issueAlertCount: Int {
        guard let audit = store.audit else { return 0 }
        return audit.criticalCount + audit.warningCount
    }

    public var body: some View {
        NavigationSplitView {
            sidebarContent
                .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 260)
        } detail: {
            detailColumn
        }
        // HIG (Toolbars › Titles): título curto da área atual, nunca o nome do app.
        // O projeto ativo aparece no subtítulo e no menu de projeto, à esquerda da toolbar.
        .navigationTitle(store.tab.sidebarTitle)
        .navigationSubtitle(store.project?.name ?? "")
        .toolbar {
            toolbarItems
        }
        .sheet(isPresented: $showCreateMixSheet) {
            CreateMixSheetView(store: store)
        }
        .sheet(isPresented: $store.projectsOpen) {
            ProjectsSheetView(store: store)
        }
        .sheet(isPresented: $store.reviewOpen) {
            ReviewSheetView(store: store)
        }
        .onReceive(NotificationCenter.default.publisher(for: .studioOpenCreateMix)) { _ in
            showCreateMixSheet = true
        }
        .task {
            if !store.backendConnected && !store.isHydrating {
                await store.bootstrap()
            }
        }
        .onAppear {
            installTransportKeyMonitor()
        }
        .onDisappear {
            removeTransportKeyMonitor()
        }
    }

    // MARK: - Detalhe

    /// Coluna de conteúdo. O dock de transporte flutua em vidro sobre ela (camada funcional),
    /// deixando a sidebar flutuante ocupar a altura inteira da janela.
    private var detailColumn: some View {
        ZStack {
            Color.studioBase.ignoresSafeArea()

            VStack(spacing: 0) {
                if !store.missingFiles.isEmpty {
                    missingFilesBanner
                }
                if let err = store.errorMessage, store.backendConnected {
                    errorBanner(err)
                }

                detailRouter
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .studioScrollEdgeEffect()
            }

            if !store.toasts.isEmpty {
                toastOverlay
            }

            if !store.backendConnected && (store.isHydrating || store.backendManager.isStarting || store.backendManager.lastError != nil || store.errorMessage != nil) {
                backendStartupOverlay
            }
        }
        .studioBottomBar {
            TransportDockView(store: store)
                .padding(.horizontal, 10)
                .padding(.bottom, 10)
        }
    }

    // MARK: - Sidebar

    private var sidebarContent: some View {
        List(selection: sidebarSelection) {
            Section("Fluxo do Mix") {
                ForEach(primaryTabs) { tab in
                    sidebarRow(for: tab)
                        .tag(tab)
                }
            }

            Section("Ferramentas") {
                ForEach(toolTabs) { tab in
                    sidebarRow(for: tab)
                        .tag(tab)
                }
            }
        }
        .listStyle(.sidebar)
        .studioScrollEdgeEffect()
        .safeAreaInset(edge: .bottom) {
            sidebarFooter
        }
    }

    /// Linha nativa da sidebar: o sistema cuida do tamanho (Ajustes › Geral), da seleção e da
    /// cor dos ícones, que seguem a cor de destaque escolhida pela pessoa no macOS (HIG › Sidebars).
    private func sidebarRow(for tab: StudioTab) -> some View {
        Label {
            HStack(spacing: 6) {
                Text(tab.sidebarTitle)
                Spacer(minLength: 4)
                sidebarStatus(for: tab)
            }
        } icon: {
            Image(systemName: tab.sidebarIcon)
        }
        .badge(sidebarCount(for: tab))
    }

    /// Contagem neutra exibida como badge do sistema (0 oculta o badge).
    private func sidebarCount(for tab: StudioTab) -> Int {
        switch tab {
        case .library:
            return store.tracks.count
        case .mix:
            return store.plan?.transitions.count ?? 0
        case .trainer:
            return store.isTraining ? 0 : store.models.count
        default:
            return 0
        }
    }

    /// Indicadores de estado. Cor fixa só quando ela carrega significado (aviso, concluído).
    @ViewBuilder
    private func sidebarStatus(for tab: StudioTab) -> some View {
        switch tab {
        case .mix where store.plan != nil && issueAlertCount > 0:
            let critical = (store.audit?.criticalCount ?? 0) > 0
            HStack(spacing: 2) {
                Image(systemName: "exclamationmark.triangle.fill")
                Text("\(issueAlertCount)")
                    .monospacedDigit()
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(critical ? Color.studioBad : Color.studioWarn)
            .help(issueAlertCount == 1 ? "1 ponto de atenção no mix" : "\(issueAlertCount) pontos de atenção no mix")
            .accessibilityLabel(issueAlertCount == 1 ? "1 ponto de atenção" : "\(issueAlertCount) pontos de atenção")
        case .export where store.lastRender != nil:
            Image(systemName: "checkmark.circle.fill")
                .font(.caption)
                .foregroundStyle(Color.studioOK)
                .help("Mix já exportado")
        case .trainer where store.isTraining:
            ProgressView()
                .controlSize(.mini)
                .help("Treinando modelo…")
        default:
            EmptyView()
        }
    }

    private var sidebarFooter: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(store.backendConnected ? Color.studioOK : Color.studioWarn)
                .frame(width: 7, height: 7)
            Text(store.backendConnected ? "Motor conectado" : "Conectando…")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            if let health = store.health {
                let deviceName = health.device.uppercased()
                Text(deviceName)
                    .studioNumericFont(.caption2, weight: .semibold)
                    .foregroundStyle(deviceName == "MPS" ? AnyShapeStyle(Color.studioOK) : AnyShapeStyle(.secondary))
                    .help("Dispositivo de processamento: \(deviceName) · FFmpeg: \(health.hasFfmpeg ? "disponível" : "ausente")")
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    // MARK: - Detail Router

    @ViewBuilder
    private var detailRouter: some View {
        switch store.tab {
        case .library:
            LibraryView(store: store, onOpenCreateMix: {
                showCreateMixSheet = true
            })
        case .mix:
            MixView(store: store)
        case .export:
            ExportView(store: store)
        case .console:
            DjConsoleView(store: store, console: store.djConsole)
        case .camelot:
            CamelotWheelView(store: store)
        case .fxlab:
            FxLabView(store: store)
        case .trainer:
            TrainerView(store: store)
        case .yaml:
            YamlEditorView(store: store)
        }
    }

    // MARK: - Toolbar

    @ToolbarContentBuilder
    private var toolbarItems: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Menu {
                if let active = store.project {
                    Section("Projeto ativo") {
                        Text("\(active.name) (\(store.tracks.count) músicas)")
                    }
                }

                let recent = store.projects.filter { $0.id != store.project?.id && $0.exists }.prefix(6)
                if !recent.isEmpty {
                    Section("Projetos recentes") {
                        ForEach(Array(recent)) { proj in
                            Button {
                                Task { await store.openProject(proj.id) }
                            } label: {
                                Text("\(proj.name) · \(proj.trackCount) músicas")
                            }
                            .disabled(store.isBusy)
                        }
                    }
                }

                Divider()

                Button("Novo projeto…") {
                    store.projectsStartCreating = true
                    store.projectsOpen = true
                }
                .disabled(store.isBusy)

                Button("Abrir pasta como projeto…") {
                    Task { await store.pickAndOpenProjectFolder() }
                }
                .disabled(store.isBusy)

                Button("Gerenciar projetos…") {
                    store.projectsStartCreating = false
                    store.projectsOpen = true
                }
            } label: {
                Label(store.project?.name ?? "Projeto", systemImage: "folder")
                    .labelStyle(.titleAndIcon)
            } primaryAction: {
                store.projectsStartCreating = false
                store.projectsOpen = true
            }
            .help("Trocar ou gerenciar projetos")
        }

        // Centro: progresso da tarefa em andamento (o sistema desenha a cápsula de vidro).
        if let job = store.activeJob {
            ToolbarItem(placement: .status) {
                activeJobPill(job)
            }
        }

        // Trailing: ação secundária, espaço fixo e a única ação proeminente (HIG › Toolbars).
        // "mix.yaml" e o dispositivo de processamento saíram da toolbar: o primeiro está no
        // menu Arquivo (⌘O/⌘S) e em Ferramentas, o segundo no rodapé da sidebar.
        ToolbarItem(placement: .primaryAction) {
            Button {
                store.reviewOpen = true
            } label: {
                Label {
                    Text("Revisar com IA")
                } icon: {
                    Image(systemName: "checkmark.shield")
                        .overlay(alignment: .topTrailing) {
                            if store.pendingReview != nil {
                                Circle()
                                    .fill(Color.studioWarn)
                                    .frame(width: 6, height: 6)
                                    .offset(x: 3, y: -2)
                            }
                        }
                }
                .labelStyle(.titleAndIcon)
            }
            .disabled(store.plan == nil)
            .help(store.pendingReview != nil ? "Há uma revisão da IA aguardando sua decisão (⇧⌘R)" : "Revisar o mix atual com IA (⇧⌘R)")
        }

        if #available(macOS 26.0, *) {
            ToolbarSpacer(.fixed, placement: .primaryAction)
        }

        ToolbarItem(placement: .primaryAction) {
            Button {
                showCreateMixSheet = true
            } label: {
                Label("Criar Mix", systemImage: "sparkles")
                    .labelStyle(.titleAndIcon)
            }
            .studioProminentToolbarStyle()
            .tint(Color.studioAccent)
            .disabled(store.tracks.count < 2 || store.isBusy)
            .help(store.tracks.count < 2 ? "Adicione pelo menos 2 músicas para criar um mix" : "Gerar mix automático (⇧⌘N)")
        }
    }

    private func activeJobPill(_ job: JobStatus) -> some View {
        HStack(spacing: 8) {
            if job.status == .error {
                Image(systemName: "exclamationmark.circle.fill")
                    .foregroundStyle(Color.studioBad)
            } else if job.status == .done {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(Color.studioOK)
            } else if job.status == .cancelled {
                Image(systemName: "nosign")
                    .foregroundStyle(Color.studioMuted)
            } else {
                ProgressView()
                    .controlSize(.small)
            }

            Text(job.message.isEmpty ? "Processando…" : job.message)
                .font(.caption.weight(.medium))
                .foregroundStyle(Color.studioFG)
                .lineLimit(1)
                .frame(maxWidth: 190, alignment: .leading)

            Text("\(Int((job.progress * 100).rounded()))%")
                .studioNumericFont(.caption, weight: .semibold)
                .foregroundStyle(Color.studioAccent)

            if job.isActive {
                Button {
                    Task { await store.cancelActiveJob() }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)
                }
                .buttonStyle(.borderless)
                .disabled(job.cancelRequested == true)
                .help(job.cancelRequested == true ? "Cancelando…" : "Cancelar tarefa")
                .accessibilityLabel("Cancelar tarefa")
            }
        }
        .padding(.horizontal, 6)
        .help(job.logs.last ?? job.message)
    }

    // MARK: - Banners & Overlays

    private var missingFilesBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(Color.studioWarn)

            let names = store.missingFiles.prefix(3).map { URL(fileURLWithPath: $0).lastPathComponent }.joined(separator: ", ")
            let suffix = store.missingFiles.count > 3 ? "…" : ""
            Text(
                store.missingFiles.count == 1
                    ? "1 arquivo deste projeto não foi encontrado no disco: \(names)"
                    : "\(store.missingFiles.count) arquivos deste projeto não foram encontrados no disco: \(names)\(suffix)"
            )
            .font(.subheadline.weight(.medium))
            .foregroundStyle(Color.studioWarn)
            .lineLimit(1)

            Spacer()

            Button {
                Task { await store.dismissMissingFiles() }
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(Color.studioWarn)
            }
            .buttonStyle(.borderless)
            .help("Fechar aviso")
            .accessibilityLabel("Fechar aviso")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color.studioWarn.opacity(0.11))
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color.studioWarn.opacity(0.30)).frame(height: 1)
        }
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.octagon.fill")
                .foregroundStyle(Color.studioBad)
            Text(message)
                .font(.subheadline.weight(.medium))
                .foregroundStyle(Color.studioFG)
                .lineLimit(2)
            Spacer()
            Button {
                store.clearError()
            } label: {
                Image(systemName: "xmark")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(Color.studioMuted)
            }
            .buttonStyle(.borderless)
            .help("Fechar erro")
            .accessibilityLabel("Fechar erro")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color.studioBad.opacity(0.12))
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color.studioBad.opacity(0.35)).frame(height: 1)
        }
    }

    private var toastOverlay: some View {
        VStack(alignment: .trailing, spacing: 8) {
            ForEach(store.toasts) { toast in
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: toast.kind == .err ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
                        .font(.subheadline)
                        .foregroundStyle(toast.kind == .err ? Color.studioBad : Color.studioOK)
                        .padding(.top, 1)

                    Text(toast.message)
                        .font(.subheadline)
                        .foregroundStyle(Color.studioFG)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer(minLength: 4)

                    Button {
                        store.dismissToast(id: toast.id)
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(Color.studioMuted)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel("Dispensar notificação")
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .frame(width: 340, alignment: .leading)
                .studioGlass(cornerRadius: 14)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
        .allowsHitTesting(true)
    }

    private var backendStartupOverlay: some View {
        ZStack {
            Color.black.opacity(colorScheme == .dark ? 0.62 : 0.24)
                .ignoresSafeArea()

            VStack(spacing: 16) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(Color.studioRaised)
                        .frame(width: 56, height: 56)
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(Color.studioAccent.opacity(0.45), lineWidth: 1)
                        )
                    if store.backendManager.lastError != nil || (!store.isHydrating && !store.backendManager.isStarting && store.errorMessage != nil) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.title2)
                            .foregroundStyle(Color.studioWarn)
                    } else {
                        ProgressView()
                            .controlSize(.regular)
                    }
                }

                VStack(spacing: 6) {
                    Text(
                        store.backendManager.lastError != nil || store.errorMessage != nil
                            ? "Não foi possível conectar ao motor AutoMix"
                            : "Iniciando AutoMix Studio…"
                    )
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                    if let err = store.backendManager.lastError ?? store.errorMessage {
                        Text(err)
                            .font(.subheadline)
                            .foregroundStyle(Color.studioBad)
                            .multilineTextAlignment(.center)
                            .textSelection(.enabled)
                    } else {
                        Text("Preparando servidor Python local, análise musical e engine de áudio.")
                            .font(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                            .multilineTextAlignment(.center)
                    }
                }

                if !store.backendManager.logs.isEmpty {
                    DisclosureGroup("Logs do servidor (\(store.backendManager.logs.count))", isExpanded: $showBackendLogs) {
                        ScrollView {
                            Text(store.backendManager.logs.suffix(40).joined(separator: "\n"))
                                .studioNumericFont(.caption2)
                                .foregroundStyle(Color.studioWellMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        }
                        .studioScrollEdgeEffect()
                        .frame(height: 120)
                        .padding(8)
                        .studioWell()
                    }
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
                }

                if !store.isHydrating && !store.backendManager.isStarting {
                    Button {
                        Task { await store.bootstrap() }
                    } label: {
                        ProminentAccentLabel("Tentar Novamente", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .tint(Color.studioAccent)
                }
            }
            .padding(24)
            .frame(maxWidth: 460)
            .studioGlass(cornerRadius: 22)
        }
    }

    // MARK: - Atalhos de Transporte DJ (Espaço / C / L / [ / ])

    private func installTransportKeyMonitor() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { event in
            // Não intercepta quando um campo de texto (TextField / TextEditor) está em edição
            if NSApp.keyWindow?.firstResponder is NSTextView {
                return event
            }

            let mods = event.modifierFlags.intersection([.command, .control, .option, .shift])

            // Desfazer / Refazer do MixPlan apenas na aba Mix sem modais abertas (paridade com App.tsx)
            if event.type == .keyDown,
               store.tab == .mix,
               !store.reviewOpen,
               !store.projectsOpen,
               !showCreateMixSheet,
               store.diagnosticUrl == nil,
               !store.isBusy,
               event.charactersIgnoringModifiers?.lowercased() == "z" {
                if mods == [.command], store.plan?.canUndo == true {
                    Task { await store.undoPlan() }
                    return nil
                } else if mods == [.command, .shift], store.plan?.canRedo == true {
                    Task { await store.redoPlan() }
                    return nil
                }
            }

            if !event.modifierFlags.intersection([.command, .control, .option]).isEmpty {
                return event
            }
            guard store.audioEngine.meta != nil else { return event }

            if event.type == .keyDown {
                switch event.keyCode {
                case 49: // Space
                    if !event.isARepeat {
                        store.audioEngine.togglePlay()
                    }
                    return nil
                case 8: // C
                    if !event.isARepeat {
                        store.audioEngine.cuePress()
                    }
                    return nil
                case 37: // L
                    if !event.isARepeat {
                        if store.audioEngine.meta?.highlightStart != nil && store.audioEngine.meta?.highlightEnd != nil {
                            store.audioEngine.toggleHighlightLoop()
                        } else {
                            store.audioEngine.toggleLoop()
                        }
                    }
                    return nil
                case 33: // [
                    store.audioEngine.beatJump(-4)
                    return nil
                case 30: // ]
                    store.audioEngine.beatJump(4)
                    return nil
                default:
                    return event
                }
            } else if event.type == .keyUp, event.keyCode == 8 { // C release
                store.audioEngine.cueRelease()
                return nil
            }
            return event
        }
    }

    private func removeTransportKeyMonitor() {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
    }
}

private struct ProminentAccentLabel: View {
    let title: String
    let systemImage: String

    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlActiveState) private var controlActiveState

    init(_ title: String, systemImage: String) {
        self.title = title
        self.systemImage = systemImage
    }

    var body: some View {
        Label(title, systemImage: systemImage)
            .labelStyle(.titleAndIcon)
            .foregroundStyle(foregroundColor)
    }

    private var foregroundColor: Color {
        if isEnabled && controlActiveState != .inactive {
            return .studioAccentFG
        }
        return isEnabled ? .primary : .secondary
    }
}

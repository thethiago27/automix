import AppKit
import AutoMixCore
import SwiftUI

/// Janela principal nativa do AutoMix Studio no macOS:
/// `NavigationSplitView` + toolbar unificada + avisos/toasts + dock de transporte DJ persistente.
public struct MainWindowView: View {
    @Bindable private var store: StudioStore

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
        VStack(spacing: 0) {
            NavigationSplitView {
                sidebarContent
                    .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 260)
            } detail: {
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
                    }

                    if !store.toasts.isEmpty {
                        toastOverlay
                    }

                    if !store.backendConnected && (store.isHydrating || store.backendManager.isStarting || store.backendManager.lastError != nil || store.errorMessage != nil) {
                        backendStartupOverlay
                    }
                }
            }
            .navigationTitle(store.windowTitle)

            TransportDockView(store: store)
        }
        .background(Color.studioBase)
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
        .safeAreaInset(edge: .bottom) {
            sidebarFooter
        }
    }

    private func sidebarRow(for tab: StudioTab) -> some View {
        HStack(spacing: 8) {
            Image(systemName: tab.sidebarIcon)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(store.tab == tab ? Color.studioAccent : Color.studioMuted)
                .frame(width: 18)

            Text(tab.sidebarTitle)
                .font(.system(size: 13, weight: store.tab == tab ? .semibold : .regular))
                .foregroundStyle(Color.studioFG)

            Spacer(minLength: 4)

            sidebarBadge(for: tab)
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func sidebarBadge(for tab: StudioTab) -> some View {
        switch tab {
        case .library:
            if store.tracks.count > 0 {
                HStack(spacing: 4) {
                    if store.tracks.count >= 2 {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(Color.studioOK)
                    }
                    BadgePill("\(store.tracks.count)", color: store.tab == .library ? .studioAccent : .studioMuted)
                }
            }
        case .mix:
            if let plan = store.plan {
                HStack(spacing: 4) {
                    if issueAlertCount > 0 {
                        let critical = (store.audit?.criticalCount ?? 0) > 0
                        BadgePill(
                            "\(issueAlertCount)",
                            color: critical ? .studioBad : .studioWarn,
                            icon: "exclamationmark.triangle.fill"
                        )
                    }
                    BadgePill("\(plan.transitions.count)", color: store.tab == .mix ? .studioAccent : .studioMuted)
                }
            }
        case .export:
            if store.lastRender != nil {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioOK)
            }
        case .trainer:
            if store.isTraining {
                ProgressView()
                    .controlSize(.mini)
            } else if !store.models.isEmpty {
                BadgePill("\(store.models.count)", color: .studioFX)
            }
        default:
            EmptyView()
        }
    }

    private var sidebarFooter: some View {
        VStack(alignment: .leading, spacing: 6) {
            Divider().overlay(Color.studioLine)
            HStack(spacing: 6) {
                Circle()
                    .fill(store.backendConnected ? Color.studioOK : Color.studioWarn)
                    .frame(width: 7, height: 7)
                Text(store.backendConnected ? "Motor conectado" : "Conectando…")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                if let dev = store.health?.device {
                    Text(dev.uppercased())
                        .studioMono(size: 10, weight: .bold)
                        .foregroundStyle(dev.lowercased() == "mps" ? Color.studioOK : Color.studioSubtle)
                }
            }
            if let project = store.project {
                Text(project.name)
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioSubtle)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color.studioPanel.opacity(0.65))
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
                HStack(spacing: 6) {
                    Image(systemName: "folder.badge.gearshape")
                        .foregroundStyle(Color.studioAccent)
                    Text(store.project?.name ?? "Projeto")
                        .font(.system(size: 12.5, weight: .semibold))
                        .lineLimit(1)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(Color.studioMuted)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
            } primaryAction: {
                store.projectsStartCreating = false
                store.projectsOpen = true
            }
            .help("Trocar ou gerenciar projetos")
        }

        ToolbarItemGroup(placement: .primaryAction) {
            if let job = store.activeJob {
                activeJobPill(job)
            }

            Button {
                showCreateMixSheet = true
            } label: {
                Label("Criar Mix", systemImage: "sparkles")
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
            .disabled(store.tracks.count < 2 || store.isBusy)
            .help(store.tracks.count < 2 ? "Adicione pelo menos 2 músicas para criar um mix" : "Gerar mix automático (⇧⌘N)")

            Button {
                store.reviewOpen = true
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.shield")
                        .foregroundStyle(Color.studioFX)
                    Text("Revisar com IA")
                    if store.pendingReview != nil {
                        Circle()
                            .fill(Color.studioWarn)
                            .frame(width: 7, height: 7)
                    }
                }
            }
            .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
            .disabled(store.plan == nil)
            .help(store.pendingReview != nil ? "Há uma revisão da IA aguardando sua decisão" : "Revisar o mix atual com IA")

            Menu {
                Button("Abrir mix.yaml… (⌘O)") {
                    Task { await store.pickAndLoadPlan() }
                }
                Button("Salvar mix.yaml… (⌘S)") {
                    Task { await store.pickAndSavePlan() }
                }
                .disabled(store.plan == nil)
            } label: {
                Label("YAML", systemImage: "doc.text")
            }
            .help("Abrir ou salvar roteiro mix.yaml")

            if let health = store.health {
                let deviceName = health.device.uppercased()
                BadgePill(
                    deviceName,
                    color: deviceName == "MPS" ? .studioOK : .studioMuted,
                    icon: "cpu"
                )
                .help("Dispositivo de processamento: \(deviceName) · FFmpeg: \(health.hasFfmpeg ? "disponível" : "ausente")")
            }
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
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(Color.studioFG)
                .lineLimit(1)
                .frame(maxWidth: 190, alignment: .leading)

            Text("\(Int((job.progress * 100).rounded()))%")
                .studioMono(size: 11, weight: .semibold)
                .foregroundStyle(Color.studioAccent)

            if job.isActive {
                Button {
                    Task { await store.cancelActiveJob() }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioMuted)
                }
                .buttonStyle(.plain)
                .disabled(job.cancelRequested == true)
                .help(job.cancelRequested == true ? "Cancelando…" : "Cancelar tarefa")
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(
            Capsule()
                .fill(Color.studioRaised)
                .overlay(Capsule().strokeBorder(Color.studioLineStrong, lineWidth: 1))
        )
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
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(Color.studioWarn)
            .lineLimit(1)

            Spacer()

            Button {
                Task { await store.dismissMissingFiles() }
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(Color.studioWarn)
            }
            .buttonStyle(.plain)
            .help("Fechar aviso")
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
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Color.studioFG)
                .lineLimit(2)
            Spacer()
            Button {
                store.clearError()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(Color.studioMuted)
            }
            .buttonStyle(.plain)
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
                        .font(.system(size: 14))
                        .foregroundStyle(toast.kind == .err ? Color.studioBad : Color.studioOK)
                        .padding(.top, 1)

                    Text(toast.message)
                        .font(.system(size: 12.5))
                        .foregroundStyle(Color.studioFG)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer(minLength: 4)

                    Button {
                        store.dismissToast(id: toast.id)
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(Color.studioMuted)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .frame(width: 340, alignment: .leading)
                .studioCard(
                    cornerRadius: 10,
                    borderColor: toast.kind == .err ? Color.studioBad.opacity(0.45) : Color.studioLineStrong
                )
                .shadow(color: .black.opacity(0.55), radius: 14, x: 0, y: 6)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
        .allowsHitTesting(true)
    }

    private var backendStartupOverlay: some View {
        ZStack {
            Color.black.opacity(0.68).ignoresSafeArea()

            VStack(spacing: 16) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(Color.studioWell)
                        .frame(width: 56, height: 56)
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .strokeBorder(Color.studioAccent.opacity(0.45), lineWidth: 1)
                        )
                    if store.backendManager.lastError != nil || (!store.isHydrating && !store.backendManager.isStarting && store.errorMessage != nil) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.system(size: 24))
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
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(Color.studioFG)

                    if let err = store.backendManager.lastError ?? store.errorMessage {
                        Text(err)
                            .font(.system(size: 12))
                            .foregroundStyle(Color.studioBad)
                            .multilineTextAlignment(.center)
                            .textSelection(.enabled)
                    } else {
                        Text("Preparando servidor Python local, análise musical e engine de áudio.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Color.studioMuted)
                            .multilineTextAlignment(.center)
                    }
                }

                if !store.backendManager.logs.isEmpty {
                    DisclosureGroup("Logs do servidor (\(store.backendManager.logs.count))", isExpanded: $showBackendLogs) {
                        ScrollView {
                            Text(store.backendManager.logs.suffix(40).joined(separator: "\n"))
                                .studioMono(size: 10.5)
                                .foregroundStyle(Color.studioMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        }
                        .frame(height: 120)
                        .padding(8)
                        .studioWell()
                    }
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.studioMuted)
                }

                if !store.isHydrating && !store.backendManager.isStarting {
                    Button {
                        Task { await store.bootstrap() }
                    } label: {
                        Label("Tentar Novamente", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(StudioButtonStyle(variant: .primary, size: .md))
                }
            }
            .padding(24)
            .frame(maxWidth: 460)
            .studioPanel(cornerRadius: 16, borderColor: Color.studioLineStrong)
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

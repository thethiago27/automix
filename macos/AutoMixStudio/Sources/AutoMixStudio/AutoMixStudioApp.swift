import AppKit
import AutoMixCore
import SwiftUI

public extension Notification.Name {
    static let studioOpenCreateMix = Notification.Name("automix.openCreateMix")
    static let studioTransportTogglePlay = Notification.Name("automix.transport.togglePlay")
    static let studioTransportCueDown = Notification.Name("automix.transport.cueDown")
    static let studioTransportCueUp = Notification.Name("automix.transport.cueUp")
    static let studioTransportToggleLoop = Notification.Name("automix.transport.toggleLoop")
    static let studioTransportBeatJump = Notification.Name("automix.transport.beatJump")
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var store: StudioStore?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        store?.backendManager.terminate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct AutoMixStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var store = StudioStore()
    @AppStorage("automix.appearance") private var appearance: StudioAppearance = .system
    @AppStorage("automix.djDockCompact") private var djDockCompact = false

    var body: some Scene {
        WindowGroup(store.windowTitle) {
            MainWindowView(store: store)
                .frame(minWidth: 1120, minHeight: 720)
                .preferredColorScheme(appearance.colorScheme)
                .onAppear {
                    appDelegate.store = store
                    applyAppAppearance(appearance)
                }
                .onChange(of: appearance) { _, next in
                    applyAppAppearance(next)
                }
        }
        .defaultSize(width: 1460, height: 920)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Criar Novo Mix…") {
                    NotificationCenter.default.post(name: .studioOpenCreateMix, object: nil)
                }
                .keyboardShortcut("n", modifiers: [.command, .shift])

                Button("Novo Projeto…") {
                    store.projectsStartCreating = true
                    store.projectsOpen = true
                }
                .keyboardShortcut("p", modifiers: [.command, .shift])
                .disabled(store.isBusy)

                Button("Abrir Pasta como Projeto…") {
                    Task { await store.pickAndOpenProjectFolder() }
                }
                .disabled(store.isBusy)

                Button("Gerenciar Projetos…") {
                    store.projectsStartCreating = false
                    store.projectsOpen = true
                }
            }

            CommandGroup(after: .newItem) {
                Divider()

                Button("Importar Músicas…") {
                    Task { await store.pickAndImportAudioFiles() }
                }
                .keyboardShortcut("i", modifiers: [.command])

                Button("Importar Pasta de Músicas…") {
                    Task { await store.pickAndImportAudioFolder() }
                }
                .keyboardShortcut("i", modifiers: [.command, .shift])

                Divider()

                Button("Abrir mix.yaml…") {
                    Task { await store.pickAndLoadPlan() }
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button("Salvar mix.yaml…") {
                    Task { await store.pickAndSavePlan() }
                }
                .keyboardShortcut("s", modifiers: [.command])
                .disabled(store.plan == nil)

                Button("Exportar Mix…") {
                    store.setTab(.export)
                }
                .keyboardShortcut("e", modifiers: [.command])

                Button("Revisar Mix com IA…") {
                    store.reviewOpen = true
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .disabled(store.plan == nil)
            }

            SidebarCommands()

            CommandGroup(after: .sidebar) {
                Divider()

                Toggle("Console DJ Compacto", isOn: $djDockCompact)

                Picker("Aparência", selection: $appearance) {
                    ForEach(StudioAppearance.allCases) { mode in
                        Text(mode.displayName).tag(mode)
                    }
                }
            }

            CommandGroup(after: .undoRedo) {
                Divider()

                Button(store.plan?.undoLabel.map { "Desfazer no Mix (\($0))" } ?? "Desfazer no Mix") {
                    Task { await store.undoPlan() }
                }
                .keyboardShortcut("z", modifiers: [.command, .option])
                .disabled(!(store.plan?.canUndo ?? false) || store.isBusy)

                Button(store.plan?.redoLabel.map { "Refazer no Mix (\($0))" } ?? "Refazer no Mix") {
                    Task { await store.redoPlan() }
                }
                .keyboardShortcut("z", modifiers: [.command, .option, .shift])
                .disabled(!(store.plan?.canRedo ?? false) || store.isBusy)
            }

            CommandMenu("Navegação") {
                ForEach(Array(StudioTab.allCases.enumerated()), id: \.element.id) { index, tab in
                    Button(tab.sidebarTitle) {
                        store.setTab(tab)
                    }
                    .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")), modifiers: [.command])
                }
            }

            CommandMenu("Reprodução") {
                Button(store.audioEngine.playing ? "Pausar (Espaço)" : "Tocar (Espaço)") {
                    store.audioEngine.togglePlay()
                }
                .disabled(store.audioEngine.meta == nil)

                Button("Ir para CUE (Tecla C)") {
                    store.audioEngine.jumpToCue()
                }
                .disabled(store.audioEngine.meta == nil)

                Button("Alternar Loop (Tecla L)") {
                    if store.audioEngine.meta?.highlightStart != nil && store.audioEngine.meta?.highlightEnd != nil {
                        store.audioEngine.toggleHighlightLoop()
                    } else {
                        store.audioEngine.toggleLoop()
                    }
                }
                .disabled(store.audioEngine.meta == nil)
            }
        }

        Settings {
            SettingsView(store: store)
                .preferredColorScheme(appearance.colorScheme)
        }
    }

    private func applyAppAppearance(_ mode: StudioAppearance) {
        switch mode {
        case .system:
            NSApplication.shared.appearance = nil
        case .dark:
            NSApplication.shared.appearance = NSAppearance(named: .darkAqua)
        case .light:
            NSApplication.shared.appearance = NSAppearance(named: .aqua)
        }
    }
}

extension StudioTab {
    var sidebarTitle: String {
        switch self {
        case .library: return "Músicas"
        case .mix: return "Mix"
        case .export: return "Exportar"
        case .console: return "DJ Console"
        case .camelot: return "Camelot"
        case .fxlab: return "FX Lab"
        case .trainer: return "Treinador IA"
        case .yaml: return "YAML"
        }
    }

    var sidebarIcon: String {
        switch self {
        case .library: return "music.note.list"
        case .mix: return "slider.horizontal.3"
        case .export: return "square.and.arrow.up"
        case .console: return "opticaldisc"
        case .camelot: return "circle.hexagongrid"
        case .fxlab: return "wand.and.stars"
        case .trainer: return "brain.head.profile"
        case .yaml: return "curlybraces"
        }
    }
}

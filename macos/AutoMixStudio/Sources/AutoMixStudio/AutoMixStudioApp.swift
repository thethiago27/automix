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

    var body: some Scene {
        WindowGroup(store.windowTitle) {
            MainWindowView(store: store)
                .frame(minWidth: 1120, minHeight: 720)
                .preferredColorScheme(.dark)
                .onAppear {
                    appDelegate.store = store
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

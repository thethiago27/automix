import AppKit
import Foundation
import UniformTypeIdentifiers

@MainActor
public enum NativeDialogs {
    private static let audioExtensions = ["wav", "mp3", "flac", "m4a", "ogg", "aiff", "aif"]

    public static func pickAudioFiles() async -> [String] {
        let panel = NSOpenPanel()
        panel.title = "Escolher músicas"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = audioContentTypes()

        let response = await present(panel)
        guard response == .OK else { return [] }
        return panel.urls.map(\.path)
    }

    public static func pickAudioFolder() async -> [String] {
        let panel = NSOpenPanel()
        panel.title = "Escolher pasta de músicas"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true

        let response = await present(panel)
        guard response == .OK else { return [] }
        return panel.urls.map(\.path)
    }

    public static func pickProjectFolder() async -> String? {
        let panel = NSOpenPanel()
        panel.title = "Abrir pasta de projeto"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true

        let response = await present(panel)
        guard response == .OK else { return nil }
        return panel.url?.path
    }

    public static func pickMixPlan() async -> String? {
        let panel = NSOpenPanel()
        panel.title = "Abrir roteiro mix.yaml"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = yamlContentTypes()

        let response = await present(panel)
        guard response == .OK else { return nil }
        return panel.url?.path
    }

    public static func saveMixPlanDialog(defaultName: String = "mix.yaml") async -> String? {
        let panel = NSSavePanel()
        panel.title = "Salvar roteiro mix.yaml"
        panel.nameFieldStringValue = defaultName
        panel.canCreateDirectories = true
        panel.allowedContentTypes = yamlContentTypes()

        let response = await present(panel)
        guard response == .OK else { return nil }
        return panel.url?.path
    }

    public static func saveAudioDialog(
        defaultName: String = "automix_set.wav",
        allowedExtensions: [String] = ["wav", "flac", "mp3", "m4a", "ogg"]
    ) async -> String? {
        let panel = NSSavePanel()
        panel.title = "Exportar áudio"
        panel.nameFieldStringValue = defaultName
        panel.canCreateDirectories = true
        let types = allowedExtensions.compactMap { UTType(filenameExtension: $0) }
        if !types.isEmpty {
            panel.allowedContentTypes = types
        }

        let response = await present(panel)
        guard response == .OK else { return nil }
        return panel.url?.path
    }

    public static func pickModelFile() async -> String? {
        let panel = NSOpenPanel()
        panel.title = "Escolher modelo treinado (.pt)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let ptType = UTType(filenameExtension: "pt") {
            panel.allowedContentTypes = [ptType]
        }

        let response = await present(panel)
        guard response == .OK else { return nil }
        return panel.url?.path
    }

    @discardableResult
    public static func revealInFinder(_ path: String) -> Bool {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            return false
        }
        NSWorkspace.shared.activateFileViewerSelecting([url])
        return true
    }

    // MARK: - Helpers

    private static func present(_ panel: NSSavePanel) async -> NSApplication.ModalResponse {
        if let window = NSApp?.keyWindow ?? NSApp?.mainWindow {
            return await panel.beginSheetModal(for: window)
        }
        return panel.runModal()
    }

    private static func audioContentTypes() -> [UTType] {
        var types: [UTType] = [.audio]
        for ext in audioExtensions {
            if let t = UTType(filenameExtension: ext), !types.contains(t) {
                types.append(t)
            }
        }
        return types
    }

    private static func yamlContentTypes() -> [UTType] {
        var types: [UTType] = []
        if let yaml = UTType(filenameExtension: "yaml") { types.append(yaml) }
        if let yml = UTType(filenameExtension: "yml") { types.append(yml) }
        if types.isEmpty { types.append(.plainText) }
        return types
    }
}

import AppKit
import SwiftUI
import UniformTypeIdentifiers

public struct DiagnosticLightboxView: View {
    public let url: URL?
    public let onClose: () -> Void

    @State private var loadedImage: NSImage?
    @State private var imageData: Data?
    @State private var isLoading: Bool = false
    @State private var loadError: String?

    @State private var scale: CGFloat = 1.0
    @State private var lastScale: CGFloat = 1.0
    @State private var offset: CGSize = .zero
    @State private var lastOffset: CGSize = .zero

    public init(url: URL?, onClose: @escaping () -> Void) {
        self.url = url
        self.onClose = onClose
    }

    public var body: some View {
        VStack(spacing: 0) {
            headerBar

            Divider()

            ZStack(alignment: .bottom) {
                Color.studioBase.ignoresSafeArea()

                viewerCanvas
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()

                floatingGlassToolbar
                    .padding(.bottom, 16)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 880, idealWidth: 1080, minHeight: 620, idealHeight: 740)
        .background(Color.studioBase)
        .task(id: url) {
            await fetchImage()
        }
    }

    // MARK: - Cabeçalho

    private var headerBar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Relatório Visual do Mix")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
                Text("Espectrogramas e curvas de automação · duplo clique para dar zoom · arraste para mover")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            }

            Spacer()

            HStack(spacing: 8) {
                Button {
                    Task { await saveImage() }
                } label: {
                    Label("Salvar…", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.bordered)
                .disabled(loadedImage == nil)
                .help("Salvar relatório visual como PNG…")

                Button {
                    openExternally()
                } label: {
                    Label("Abrir", systemImage: "arrow.up.forward.app")
                }
                .buttonStyle(.bordered)
                .disabled(loadedImage == nil && !(url?.isFileURL ?? false))
                .help("Abrir relatório no Pré-Visualização")
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color.studioPanel)
    }

    // MARK: - Área da Imagem

    @ViewBuilder
    private var viewerCanvas: some View {
        if isLoading {
            ProgressView("Carregando relatório visual…")
                .controlSize(.regular)
        } else if let loadError {
            ContentUnavailableView {
                Label("Não foi possível abrir o relatório", systemImage: "photo.badge.exclamationmark")
            } description: {
                Text(loadError)
            } actions: {
                Button("Tentar novamente") {
                    Task { await fetchImage() }
                }
                .buttonStyle(.borderedProminent)
            }
        } else if let loadedImage {
            Image(nsImage: loadedImage)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .scaleEffect(scale)
                .offset(offset)
                .gesture(
                    MagnificationGesture()
                        .onChanged { value in
                            scale = clampScale(lastScale * value)
                        }
                        .onEnded { _ in
                            lastScale = scale
                            if scale <= 1.01 {
                                withAnimation(.easeOut(duration: 0.16)) {
                                    offset = .zero
                                    lastOffset = .zero
                                }
                            }
                        }
                )
                .simultaneousGesture(
                    DragGesture()
                        .onChanged { value in
                            guard scale > 1.01 else { return }
                            offset = CGSize(
                                width: lastOffset.width + value.translation.width,
                                height: lastOffset.height + value.translation.height
                            )
                        }
                        .onEnded { _ in
                            lastOffset = offset
                        }
                )
                .onTapGesture(count: 2) {
                    withAnimation(.easeOut(duration: 0.18)) {
                        if scale > 1.05 {
                            resetZoom()
                        } else {
                            scale = 2.0
                            lastScale = 2.0
                        }
                    }
                }
                .padding(20)
                .padding(.bottom, 52)
        } else {
            ContentUnavailableView(
                "Relatório visual indisponível",
                systemImage: "photo",
                description: Text("Nenhum gráfico de diagnóstico encontrado.")
            )
        }
    }

    // MARK: - Barra Flutuante Liquid Glass

    @ViewBuilder
    private var floatingGlassToolbar: some View {
        if #available(macOS 26.0, *) {
            GlassEffectContainer(spacing: 10) {
                toolbarPills
            }
        } else {
            toolbarPills
        }
    }

    private var toolbarPills: some View {
        HStack(spacing: 10) {
            HStack(spacing: 8) {
                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        scale = clampScale(scale - 0.5)
                        lastScale = scale
                        if scale <= 1.01 {
                            offset = .zero
                            lastOffset = .zero
                        }
                    }
                } label: {
                    Image(systemName: "minus.magnifyingglass")
                }
                .buttonStyle(.borderless)
                .disabled(loadedImage == nil || scale <= 0.5)
                .help("Diminuir zoom")

                Text("\(Int((scale * 100).rounded()))%")
                    .studioNumericFont(.caption, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(minWidth: 44)

                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        scale = clampScale(scale + 0.5)
                        lastScale = scale
                    }
                } label: {
                    Image(systemName: "plus.magnifyingglass")
                }
                .buttonStyle(.borderless)
                .disabled(loadedImage == nil || scale >= 5.0)
                .help("Aumentar zoom")

                Divider()
                    .frame(height: 14)

                Button("Ajustar") {
                    withAnimation(.easeOut(duration: 0.16)) {
                        resetZoom()
                    }
                }
                .buttonStyle(.borderless)
                .disabled(loadedImage == nil || (abs(scale - 1.0) < 0.01 && offset == .zero))
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .studioGlassCapsule(interactive: true)

            Button {
                onClose()
            } label: {
                Text("Fechar")
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .contentShape(Capsule())
            }
            .buttonStyle(.borderless)
            .keyboardShortcut(.cancelAction)
            .studioGlassCapsule(interactive: true)
        }
        .controlSize(.small)
    }

    // MARK: - Helpers & Ações

    private func clampScale(_ raw: CGFloat) -> CGFloat {
        min(5.0, max(0.5, raw))
    }

    private func resetZoom() {
        scale = 1.0
        lastScale = 1.0
        offset = .zero
        lastOffset = .zero
    }

    private func fetchImage() async {
        guard let url else {
            loadedImage = nil
            imageData = nil
            loadError = "URL do relatório inválida."
            return
        }
        isLoading = true
        loadError = nil
        defer { isLoading = false }
        do {
            let (data, response) = try await URLSession.shared.data(from: url)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                loadError = "Não foi possível carregar o relatório (HTTP \(http.statusCode))."
                return
            }
            guard let img = NSImage(data: data) else {
                loadError = "Arquivo de imagem inválido."
                return
            }
            imageData = data
            loadedImage = img
            resetZoom()
        } catch {
            loadError = "Falha ao carregar imagem: \(error.localizedDescription)"
        }
    }

    private func resolvedPNGData() -> Data? {
        if let imageData {
            return imageData
        }
        guard let loadedImage,
              let tiff = loadedImage.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff) else {
            return nil
        }
        return rep.representation(using: .png, properties: [:])
    }

    @MainActor
    private func saveImage() async {
        guard let data = resolvedPNGData() else { return }
        let panel = NSSavePanel()
        panel.title = "Salvar relatório visual"
        panel.nameFieldStringValue = "relatorio_mix.png"
        panel.canCreateDirectories = true
        panel.allowedContentTypes = [.png]

        let response: NSApplication.ModalResponse
        if let window = NSApp?.keyWindow ?? NSApp?.mainWindow {
            response = await panel.beginSheetModal(for: window)
        } else {
            response = panel.runModal()
        }
        guard response == .OK, let destination = panel.url else { return }
        try? data.write(to: destination, options: .atomic)
    }

    @MainActor
    private func openExternally() {
        if let url, url.isFileURL {
            NSWorkspace.shared.open(url)
            return
        }
        guard let data = resolvedPNGData() else { return }
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("automix_relatorio.png")
        do {
            try data.write(to: tempURL, options: .atomic)
            NSWorkspace.shared.open(tempURL)
        } catch {
            // Falha silenciosa ao gravar prévia temporária
        }
    }
}

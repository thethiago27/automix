import AppKit
import SwiftUI

public struct DiagnosticLightboxView: View {
    public let url: URL?
    public let onClose: () -> Void

    @State private var loadedImage: NSImage?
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

            Divider().background(Color.studioLine)

            ZStack {
                Color.studioWell.ignoresSafeArea()

                if isLoading {
                    VStack(spacing: 10) {
                        ProgressView()
                        Text("Carregando relatório visual…")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Color.studioMuted)
                    }
                } else if let loadError {
                    VStack(spacing: 12) {
                        Image(systemName: "photo.badge.exclamationmark")
                            .font(.system(size: 28))
                            .foregroundStyle(Color.studioWarn)
                        Text(loadError)
                            .font(.system(size: 13))
                            .foregroundStyle(Color.studioMuted)
                        Button("Tentar novamente") {
                            Task { await fetchImage() }
                        }
                        .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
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
                        .padding(16)
                } else {
                    Text("Relatório visual indisponível.")
                        .font(.system(size: 13))
                        .foregroundStyle(Color.studioSubtle)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipped()
        }
        .frame(minWidth: 880, idealWidth: 1080, minHeight: 620, idealHeight: 740)
        .background(Color.studioBase)
        .preferredColorScheme(.dark)
        .task(id: url) {
            await fetchImage()
        }
    }

    private var headerBar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Relatório Visual do Mix")
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(Color.studioFG)
                Text("Espectrogramas e curvas de automação · duplo clique para dar zoom · arraste para mover")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Color.studioSubtle)
            }

            Spacer()

            HStack(spacing: 6) {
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
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                .disabled(scale <= 0.5)

                Text("\(Int((scale * 100).rounded()))%")
                    .studioMono(size: 11.5, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
                    .frame(minWidth: 46)

                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        scale = clampScale(scale + 0.5)
                        lastScale = scale
                    }
                } label: {
                    Image(systemName: "plus.magnifyingglass")
                }
                .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                .disabled(scale >= 5.0)

                Button("Ajustar") {
                    withAnimation(.easeOut(duration: 0.16)) {
                        resetZoom()
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
            }

            Button("Fechar") {
                onClose()
            }
            .buttonStyle(StudioButtonStyle(variant: .primary, size: .sm))
            .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color.studioPanel)
    }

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
            loadedImage = img
            resetZoom()
        } catch {
            loadError = "Falha ao carregar imagem: \(error.localizedDescription)"
        }
    }
}

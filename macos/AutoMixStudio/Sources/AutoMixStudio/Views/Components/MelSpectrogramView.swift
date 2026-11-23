import CoreGraphics
import SwiftUI

/// Visualização de espectrograma Mel com paleta térmica de alto contraste,
/// janela de destaque opcional e linha de playhead nítida.
public struct MelSpectrogramView: View {
    private let matrix: [[Double]]
    private let highlightStartRatio: Double?
    private let highlightEndRatio: Double?
    private let playheadRatio: Double?
    private let height: CGFloat

    public init(
        matrix: [[Double]],
        highlightStartRatio: Double? = nil,
        highlightEndRatio: Double? = nil,
        playheadRatio: Double? = nil,
        height: CGFloat = 96
    ) {
        self.matrix = matrix
        self.highlightStartRatio = highlightStartRatio
        self.highlightEndRatio = highlightEndRatio
        self.playheadRatio = playheadRatio
        self.height = height
    }

    public var body: some View {
        ZStack {
            SpectrogramHeatmapLayer(matrix: matrix)
                .equatable()

            Canvas { context, size in
                let w = size.width
                let h = size.height
                guard w > 0, h > 0 else { return }

                if let hs = highlightStartRatio, let he = highlightEndRatio {
                    let x0 = CGFloat(max(0, min(1, min(hs, he)))) * w
                    let x1 = CGFloat(max(0, min(1, max(hs, he)))) * w
                    let bw = max(2, x1 - x0)
                    let highlightRect = CGRect(x: x0, y: 0, width: bw, height: h)
                    context.fill(Path(highlightRect), with: .color(Color.studioWellAccent.opacity(0.11)))
                    context.stroke(
                        Path(highlightRect.insetBy(dx: 0.75, dy: 0.75)),
                        with: .color(Color.studioWellAccent.opacity(0.90)),
                        lineWidth: 1.5
                    )
                }

                if let playheadRatio, playheadRatio >= 0, playheadRatio <= 1 {
                    let px = CGFloat(playheadRatio) * w
                    var line = Path()
                    line.move(to: CGPoint(x: px, y: 0))
                    line.addLine(to: CGPoint(x: px, y: h))
                    context.stroke(line, with: .color(Color.black.opacity(0.40)), lineWidth: 3.0)
                    context.stroke(line, with: .color(.studioWellFG), lineWidth: 1.5)
                }
            }
        }
        .frame(height: height)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.studioLine, lineWidth: 1)
        )
        .accessibilityLabel("Espectrograma Mel")
    }
}

private struct SpectrogramHeatmapLayer: View, Equatable {
    let matrix: [[Double]]

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.matrix == rhs.matrix
    }

    var body: some View {
        let cgImage = Self.buildSpectrogramImage(matrix: matrix)

        Canvas { context, size in
            let w = size.width
            let h = size.height
            guard w > 0, h > 0 else { return }

            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

            if let cgImage {
                let resolved = context.resolve(Image(decorative: cgImage, scale: 1.0))
                context.draw(resolved, in: CGRect(origin: .zero, size: size))
            }
        }
    }

    private static func buildSpectrogramImage(matrix: [[Double]]) -> CGImage? {
        let nMels = matrix.count
        guard nMels > 0, let nCols = matrix.first?.count, nCols > 0 else { return nil }

        var rgba = [UInt8](repeating: 255, count: nMels * nCols * 4)

        for m in 0..<nMels {
            let row = matrix[m]
            // Frequências graves embaixo (m = 0 -> linha inferior do bitmap)
            let imgRow = nMels - 1 - m
            let rowOffset = imgRow * nCols * 4
            let limit = min(nCols, row.count)

            for c in 0..<limit {
                let v = max(0.0, min(1.0, row[c]))
                let (r, g, b) = thermalRGB(v)
                let idx = rowOffset + c * 4
                rgba[idx] = r
                rgba[idx + 1] = g
                rgba[idx + 2] = b
                rgba[idx + 3] = 255
            }
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }

        return CGImage(
            width: nCols,
            height: nMels,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: nCols * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    private static func thermalRGB(_ v: Double) -> (UInt8, UInt8, UInt8) {
        if v < 0.22 {
            let t = v / 0.22
            return (
                UInt8(min(255, max(0, (10.0 + t * 36.0).rounded()))),
                UInt8(min(255, max(0, (12.0 + t * 12.0).rounded()))),
                UInt8(min(255, max(0, (17.0 + t * 70.0).rounded())))
            )
        }
        if v < 0.55 {
            let t = (v - 0.22) / 0.33
            return (
                UInt8(min(255, max(0, (46.0 + t * 135.0).rounded()))),
                UInt8(min(255, max(0, (24.0 + t * 30.0).rounded()))),
                UInt8(min(255, max(0, (87.0 + t * 50.0).rounded())))
            )
        }
        if v < 0.82 {
            let t = (v - 0.55) / 0.27
            return (
                UInt8(min(255, max(0, (181.0 + t * 70.0).rounded()))),
                UInt8(min(255, max(0, (54.0 + t * 90.0).rounded()))),
                UInt8(min(255, max(0, (137.0 - t * 65.0).rounded())))
            )
        }
        let t = (v - 0.82) / 0.18
        return (
            UInt8(min(255, max(0, (251.0 + t * 4.0).rounded()))),
            UInt8(min(255, max(0, (144.0 + t * 105.0).rounded()))),
            UInt8(min(255, max(0, (72.0 + t * 145.0).rounded())))
        )
    }
}

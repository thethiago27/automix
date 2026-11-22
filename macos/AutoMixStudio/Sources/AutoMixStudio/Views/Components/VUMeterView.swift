import SwiftUI

/// Medidor VU estéreo L/R segmentado com cores verde / âmbar / coral e pico (peak hold).
public struct VUMeterView: View {
    private let left: Float
    private let right: Float
    private let orientation: Axis

    @State private var peakLeft: Float = 0
    @State private var peakRight: Float = 0

    private let segmentCount = 12

    public init(left: Float, right: Float, orientation: Axis = .vertical) {
        self.left = left
        self.right = right
        self.orientation = orientation
    }

    public var body: some View {
        Canvas { context, size in
            let lVal = max(0, min(1, left))
            let rVal = max(0, min(1, right))
            let pL = max(lVal, peakLeft)
            let pR = max(rVal, peakRight)

            let gap: CGFloat = 2
            let channelGap: CGFloat = 3

            if orientation == .horizontal {
                let segW = max(1, (size.width - gap * CGFloat(segmentCount - 1)) / CGFloat(segmentCount))
                let rowH = max(2, (size.height - channelGap) / 2)
                let channels: [(val: Float, peak: Float, y: CGFloat)] = [
                    (lVal, pL, 0),
                    (rVal, pR, rowH + channelGap),
                ]

                for ch in channels {
                    let peakIdx = min(segmentCount - 1, Int(floor(ch.peak * Float(segmentCount))))
                    for i in 0..<segmentCount {
                        let threshold = (Float(i) + 0.5) / Float(segmentCount)
                        let lit = ch.val >= threshold || (ch.peak > 0.05 && i == peakIdx)
                        let rect = CGRect(
                            x: CGFloat(i) * (segW + gap),
                            y: ch.y,
                            width: segW,
                            height: rowH
                        )
                        context.fill(
                            Path(roundedRect: rect, cornerRadius: 1.2),
                            with: .color(segmentColor(index: i, lit: lit))
                        )
                    }
                }
            } else {
                let segH = max(1, (size.height - gap * CGFloat(segmentCount - 1)) / CGFloat(segmentCount))
                let colW = max(2, (size.width - channelGap) / 2)
                let channels: [(val: Float, peak: Float, x: CGFloat)] = [
                    (lVal, pL, 0),
                    (rVal, pR, colW + channelGap),
                ]

                for ch in channels {
                    let peakIdx = min(segmentCount - 1, Int(floor(ch.peak * Float(segmentCount))))
                    for i in 0..<segmentCount {
                        let threshold = (Float(i) + 0.5) / Float(segmentCount)
                        let lit = ch.val >= threshold || (ch.peak > 0.05 && i == peakIdx)
                        let y = size.height - CGFloat(i + 1) * segH - CGFloat(i) * gap
                        let rect = CGRect(
                            x: ch.x,
                            y: y,
                            width: colW,
                            height: segH
                        )
                        context.fill(
                            Path(roundedRect: rect, cornerRadius: 1.2),
                            with: .color(segmentColor(index: i, lit: lit))
                        )
                    }
                }
            }
        }
        .onChange(of: left) { _, next in
            if next >= peakLeft {
                peakLeft = next
            } else {
                peakLeft = max(next, peakLeft * 0.92)
            }
        }
        .onChange(of: right) { _, next in
            if next >= peakRight {
                peakRight = next
            } else {
                peakRight = max(next, peakRight * 0.92)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Medidor VU estéreo")
        .accessibilityValue("Esquerda \(Int(left * 100))%, Direita \(Int(right * 100))%")
    }

    private func segmentColor(index: Int, lit: Bool) -> Color {
        guard lit else { return Color.white.opacity(0.07) }
        let frac = Double(index + 1) / Double(segmentCount)
        if frac > 0.84 { return .studioBad }
        if frac > 0.65 { return .studioWarn }
        return .studioOK
    }
}

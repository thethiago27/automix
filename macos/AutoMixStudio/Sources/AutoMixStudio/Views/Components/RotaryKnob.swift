import AppKit
import SwiftUI

/// Knob rotativo tátil estilo console DJ:
/// - Arraste vertical para ajustar o valor (segure Shift para ajuste fino)
/// - Duplo clique para voltar a `defaultValue`
/// - Anel bipolar/unipolar com marcação de centro quando aplicável
public struct RotaryKnob: View {
    @Binding private var value: Double
    private let range: ClosedRange<Double>
    private let defaultValue: Double
    private let label: String
    private let accent: Color
    private let size: CGFloat
    private let valueFormatter: ((Double) -> String)?
    private let onEditingChanged: ((Bool) -> Void)?

    @State private var dragStartValue: Double?
    @State private var isHovering = false

    public init(
        value: Binding<Double>,
        range: ClosedRange<Double> = -1...1,
        defaultValue: Double = 0,
        label: String,
        accent: Color = .studioAccent,
        size: CGFloat = 42,
        valueFormatter: ((Double) -> String)? = nil,
        onEditingChanged: ((Bool) -> Void)? = nil
    ) {
        self._value = value
        self.range = range
        self.defaultValue = defaultValue
        self.label = label
        self.accent = accent
        self.size = size
        self.valueFormatter = valueFormatter
        self.onEditingChanged = onEditingChanged
    }

    private var span: Double {
        max(1e-6, range.upperBound - range.lowerBound)
    }

    private var clampedValue: Double {
        min(range.upperBound, max(range.lowerBound, value))
    }

    private var isBipolar: Bool {
        defaultValue > range.lowerBound + span * 0.05 && defaultValue < range.upperBound - span * 0.05
    }

    private var normalizedValue: Double {
        (clampedValue - range.lowerBound) / span
    }

    private var normalizedDefault: Double {
        min(1, max(0, (defaultValue - range.lowerBound) / span))
    }

    private var angleDegrees: Double {
        -135.0 + normalizedValue * 270.0
    }

    private var detentDegrees: Double {
        -135.0 + normalizedDefault * 270.0
    }

    private var isNeutral: Bool {
        abs(clampedValue - defaultValue) < span * 0.015
    }

    private var activeColor: Color {
        if isBipolar && clampedValue < defaultValue - span * 0.01 && accent == .studioCue {
            return .studioAccent
        }
        return accent
    }

    private var formattedReadout: String {
        if let valueFormatter {
            return valueFormatter(clampedValue)
        }
        if isBipolar {
            let pct = Int((clampedValue * 100).rounded())
            return pct > 0 ? "+\(pct)%" : "\(pct)%"
        }
        return "\(Int((normalizedValue * 100).rounded()))%"
    }

    public var body: some View {
        VStack(spacing: 3) {
            ZStack {
                Canvas { context, canvasSize in
                    let w = canvasSize.width
                    let h = canvasSize.height
                    let center = CGPoint(x: w / 2, y: h / 2)
                    let radius = min(w, h) * 0.41

                    let startRad = Angle.degrees(-135 - 90)
                    let endRad = Angle.degrees(135 - 90)

                    // Trilha de fundo do anel
                    var track = Path()
                    track.addArc(center: center, radius: radius, startAngle: startRad, endAngle: endRad, clockwise: false)
                    context.stroke(
                        track,
                        with: .color(Color.white.opacity(0.12)),
                        style: StrokeStyle(lineWidth: 2.8, lineCap: .round)
                    )

                    // Marcação de detent central
                    if isBipolar {
                        let notchAngle = Angle.degrees(detentDegrees - 90)
                        let p0 = CGPoint(
                            x: center.x + cos(notchAngle.radians) * (radius - 2.5),
                            y: center.y + sin(notchAngle.radians) * (radius - 2.5)
                        )
                        let p1 = CGPoint(
                            x: center.x + cos(notchAngle.radians) * (radius + 3.0),
                            y: center.y + sin(notchAngle.radians) * (radius + 3.0)
                        )
                        var notch = Path()
                        notch.move(to: p0)
                        notch.addLine(to: p1)
                        context.stroke(
                            notch,
                            with: .color(Color.white.opacity(0.42)),
                            style: StrokeStyle(lineWidth: 1.4, lineCap: .round)
                        )
                    }

                    // Arco LED ativo
                    let originDeg = isBipolar ? detentDegrees : -135.0
                    let loDeg = min(originDeg, angleDegrees)
                    let hiDeg = max(originDeg, angleDegrees)
                    if hiDeg - loDeg >= 1.0 {
                        var activeArc = Path()
                        activeArc.addArc(
                            center: center,
                            radius: radius,
                            startAngle: .degrees(loDeg - 90),
                            endAngle: .degrees(hiDeg - 90),
                            clockwise: false
                        )
                        context.stroke(
                            activeArc,
                            with: .color(activeColor),
                            style: StrokeStyle(lineWidth: 3.1, lineCap: .round)
                        )
                    }

                    // Anel anodizado externo do cap
                    let capRadius = radius * 0.72
                    let capRect = CGRect(
                        x: center.x - capRadius,
                        y: center.y - capRadius,
                        width: capRadius * 2,
                        height: capRadius * 2
                    )
                    context.fill(Path(ellipseIn: capRect), with: .color(Color(hex: "#090C12")))
                    context.stroke(Path(ellipseIn: capRect), with: .color(Color.white.opacity(0.14)), lineWidth: 1)

                    // Corpo metálico interno
                    let innerRadius = capRadius * 0.85
                    let innerRect = CGRect(
                        x: center.x - innerRadius,
                        y: center.y - innerRadius,
                        width: innerRadius * 2,
                        height: innerRadius * 2
                    )
                    context.fill(
                        Path(ellipseIn: innerRect),
                        with: .radialGradient(
                            Gradient(colors: [Color(hex: "#313C52"), Color(hex: "#1A2130"), Color(hex: "#101520")]),
                            center: CGPoint(x: center.x - innerRadius * 0.3, y: center.y - innerRadius * 0.35),
                            startRadius: 1,
                            endRadius: innerRadius * 1.4
                        )
                    )

                    // Ponteiro indicador rotativo
                    let pointerAngle = Angle.degrees(angleDegrees - 90)
                    let pStart = CGPoint(
                        x: center.x + cos(pointerAngle.radians) * (innerRadius * 0.32),
                        y: center.y + sin(pointerAngle.radians) * (innerRadius * 0.32)
                    )
                    let pEnd = CGPoint(
                        x: center.x + cos(pointerAngle.radians) * (innerRadius * 0.90),
                        y: center.y + sin(pointerAngle.radians) * (innerRadius * 0.90)
                    )
                    var pointer = Path()
                    pointer.move(to: pStart)
                    pointer.addLine(to: pEnd)
                    context.stroke(
                        pointer,
                        with: .color(isNeutral ? Color(hex: "#CBD5E1") : activeColor),
                        style: StrokeStyle(lineWidth: 2.1, lineCap: .round)
                    )
                }
                .frame(width: size, height: size)
                .contentShape(Circle())
                .gesture(
                    DragGesture(minimumDistance: 2)
                        .onChanged { gesture in
                            if dragStartValue == nil {
                                dragStartValue = clampedValue
                                onEditingChanged?(true)
                            }
                            let startVal = dragStartValue ?? clampedValue
                            let fine = NSEvent.modifierFlags.contains(.shift)
                            let sensitivity: Double = fine ? 280.0 : 120.0
                            let delta = Double(-gesture.translation.height) / sensitivity * span
                            var next = min(range.upperBound, max(range.lowerBound, startVal + delta))
                            if isBipolar && abs(next - defaultValue) < span * 0.018 {
                                next = defaultValue
                            }
                            value = next
                        }
                        .onEnded { _ in
                            dragStartValue = nil
                            onEditingChanged?(false)
                        }
                )
                .simultaneousGesture(
                    TapGesture(count: 2)
                        .onEnded {
                            onEditingChanged?(true)
                            value = defaultValue
                            onEditingChanged?(false)
                        }
                )
                .onHover { hovering in
                    isHovering = hovering
                }
            }
            .overlay(alignment: .top) {
                if dragStartValue != nil {
                    Text(formattedReadout)
                        .studioMono(size: 9.5, weight: .semibold)
                        .foregroundStyle(Color.studioFG)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            Capsule()
                                .fill(Color.studioWell.opacity(0.96))
                                .overlay(Capsule().strokeBorder(activeColor.opacity(0.55), lineWidth: 1))
                        )
                        .fixedSize()
                        .offset(y: -22)
                        .allowsHitTesting(false)
                }
            }

            if !label.isEmpty {
                Text(label)
                    .studioMono(size: 9, weight: .semibold)
                    .foregroundStyle(isHovering || dragStartValue != nil ? Color.studioFG : Color.studioMuted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
            }
        }
        .help("\(label): \(formattedReadout) (arraste na vertical · duplo clique zera)")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(formattedReadout)
        .accessibilityAdjustableAction { direction in
            let step = span * 0.05
            switch direction {
            case .increment:
                value = min(range.upperBound, value + step)
            case .decrement:
                value = max(range.lowerBound, value - step)
            @unknown default:
                break
            }
        }
    }
}

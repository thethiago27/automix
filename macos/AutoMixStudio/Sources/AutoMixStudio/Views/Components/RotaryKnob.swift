import AppKit
import SwiftUI

/// Knob rotativo vetorial de precisão estilo console Pro-App (Logic Pro):
/// - Arraste vertical para ajustar o valor (segure Shift para ajuste fino)
/// - Duplo clique para voltar a `defaultValue`
/// - Anel bipolar/unipolar com marcação de detent central e anel de hover
public struct RotaryKnob: View {
    @Binding private var value: Double
    private let range: ClosedRange<Double>
    private let defaultValue: Double
    private let label: String
    private let accent: Color
    private let size: CGFloat
    private let valueFormatter: ((Double) -> String)?
    private let onEditingChanged: ((Bool) -> Void)?

    @Environment(\.colorScheme) private var colorScheme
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
        let isActive = isHovering || dragStartValue != nil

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
                        with: .color(.studioLineStrong),
                        style: StrokeStyle(lineWidth: 2.6, lineCap: .round)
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
                            with: .color(Color.studioMuted.opacity(0.7)),
                            style: StrokeStyle(lineWidth: 1.4, lineCap: .round)
                        )
                    }

                    // Arco indicador ativo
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
                            style: StrokeStyle(lineWidth: 2.9, lineCap: .round)
                        )
                    }

                    // Corpo vetorial plano do cap (sem gradientes nem sombras)
                    let capRadius = radius * 0.72
                    let capRect = CGRect(
                        x: center.x - capRadius,
                        y: center.y - capRadius,
                        width: capRadius * 2,
                        height: capRadius * 2
                    )
                    context.fill(Path(ellipseIn: capRect), with: .color(.studioRaised))
                    context.stroke(
                        Path(ellipseIn: capRect),
                        with: .color(isActive ? activeColor.opacity(0.65) : .studioLineStrong),
                        lineWidth: isActive ? 1.25 : 1.0
                    )

                    // Anel interno sutil + anel de hover discreto
                    let innerRadius = capRadius * 0.82
                    let innerRect = CGRect(
                        x: center.x - innerRadius,
                        y: center.y - innerRadius,
                        width: innerRadius * 2,
                        height: innerRadius * 2
                    )
                    context.fill(Path(ellipseIn: innerRect), with: .color(.studioPanel))
                    context.stroke(
                        Path(ellipseIn: innerRect),
                        with: .color(.studioLine),
                        lineWidth: 0.75
                    )

                    if isActive {
                        let hoverRadius = capRadius + 2.0
                        let hoverRect = CGRect(
                            x: center.x - hoverRadius,
                            y: center.y - hoverRadius,
                            width: hoverRadius * 2,
                            height: hoverRadius * 2
                        )
                        context.stroke(
                            Path(ellipseIn: hoverRect),
                            with: .color(activeColor.opacity(colorScheme == .dark ? 0.35 : 0.28)),
                            lineWidth: 1.0
                        )
                    }

                    // Ponteiro indicador rotativo
                    let pointerAngle = Angle.degrees(angleDegrees - 90)
                    let pStart = CGPoint(
                        x: center.x + cos(pointerAngle.radians) * (innerRadius * 0.28),
                        y: center.y + sin(pointerAngle.radians) * (innerRadius * 0.28)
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
                        with: .color(isNeutral ? Color.studioFG.opacity(0.85) : activeColor),
                        style: StrokeStyle(lineWidth: 2.0, lineCap: .round)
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
                        .studioNumericFont(.caption2, weight: .semibold)
                        .foregroundStyle(Color.studioFG)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            Capsule()
                                .fill(Color.studioPanel)
                                .overlay(Capsule().strokeBorder(activeColor.opacity(0.6), lineWidth: 1))
                        )
                        .fixedSize()
                        .offset(y: -22)
                        .allowsHitTesting(false)
                }
            }

            if !label.isEmpty {
                Text(label)
                    .font(.caption2.weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(isActive ? Color.studioFG : Color.studioMuted)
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

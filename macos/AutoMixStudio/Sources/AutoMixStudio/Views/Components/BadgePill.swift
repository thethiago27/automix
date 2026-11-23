import AutoMixCore
import SwiftUI

/// Pílula compacta de status / categoria com ícone opcional.
public struct BadgePill: View {
    private let text: String
    private let color: Color
    private let icon: String?

    @Environment(\.colorScheme) private var colorScheme

    public init(_ text: String, color: Color = .studioAccent, icon: String? = nil) {
        self.text = text
        self.color = color
        self.icon = icon
    }

    public var body: some View {
        let fillAlpha = colorScheme == .dark ? 0.15 : 0.11
        let strokeAlpha = colorScheme == .dark ? 0.36 : 0.30

        HStack(spacing: 4) {
            if let icon {
                Image(systemName: icon)
                    .font(.caption2.weight(.semibold))
                    .imageScale(.small)
            }
            Text(text)
                .font(.caption2.weight(.semibold))
                .monospacedDigit()
                .lineLimit(1)
        }
        .foregroundStyle(color)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(
            Capsule()
                .fill(color.opacity(fillAlpha))
        )
        .overlay(
            Capsule()
                .strokeBorder(color.opacity(strokeAlpha), lineWidth: 1)
        )
        .fixedSize()
    }
}

/// Pílula harmônica colorida pela Roda de Camelot (ex.: `8A`, `11B`).
public struct CamelotBadgeView: View {
    public let musicalKey: String
    public var subtitle: String?
    public var compact: Bool = false

    public init(musicalKey: String, subtitle: String? = nil, compact: Bool = false) {
        self.musicalKey = musicalKey
        self.subtitle = subtitle
        self.compact = compact
    }

    public var body: some View {
        let style = MusicMetadata.camelotStyle(musicalKey)
        let radius: CGFloat = compact ? 5 : 6

        Text(musicalKey)
            .studioNumericFont(compact ? .caption2 : .caption, weight: .semibold)
            .foregroundStyle(style.foregroundColor)
            .padding(.horizontal, compact ? 6 : 7)
            .padding(.vertical, compact ? 2 : 3)
            .background(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .fill(style.fillColor)
            )
            .overlay(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(style.borderColor, lineWidth: 1)
            )
            .fixedSize()
            .help(subtitle ?? "\(musicalKey) · \(MusicMetadata.camelotKeysMap[musicalKey.uppercased()] ?? "")")
    }
}

/// Medidor de energia de 5 barras para uma faixa (`0...1`).
public struct EnergyMeterView: View {
    public let energy: Double

    public init(energy: Double) {
        self.energy = energy
    }

    public var body: some View {
        let clamped = max(0, min(1, energy))
        let lit = max(1, Int((clamped * 5).rounded()))

        HStack(alignment: .bottom, spacing: 2) {
            ForEach(1...5, id: \.self) { level in
                let isActive = level <= lit
                let barColor: Color = !isActive
                    ? Color.studioLineStrong
                    : level <= 2
                        ? Color.studioAccent.opacity(0.92)
                        : level <= 4
                            ? Color.studioWarn.opacity(0.95)
                            : Color.studioDeckB

                RoundedRectangle(cornerRadius: 1, style: .continuous)
                    .fill(barColor)
                    .frame(width: 3, height: CGFloat(5 + level * 2))
            }
        }
        .frame(height: 15, alignment: .bottom)
        .help("Energia \(Int((clamped * 100).rounded()))%")
        .accessibilityLabel("Energia \(Int((clamped * 100).rounded())) por cento")
    }
}

/// Indicador animado de áudio tocando (3 barras verticais).
public struct PlayingBarsView: View {
    public var color: Color = .studioAccent

    public init(color: Color = .studioAccent) {
        self.color = color
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 0.08)) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            HStack(alignment: .bottom, spacing: 2) {
                bar(heightRatio: 0.35 + 0.65 * abs(sin(t * 7.2)))
                bar(heightRatio: 0.35 + 0.65 * abs(sin(t * 9.1 + 1.1)))
                bar(heightRatio: 0.35 + 0.65 * abs(sin(t * 6.4 + 2.3)))
            }
            .frame(width: 12, height: 12, alignment: .bottom)
        }
    }

    private func bar(heightRatio: Double) -> some View {
        Capsule()
            .fill(color)
            .frame(width: 2.5, height: max(3, 12 * heightRatio))
    }
}

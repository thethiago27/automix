import AutoMixCore
import SwiftUI

// MARK: - Paleta Oficial do AutoMix Studio (Pro DJ Console)

public extension Color {
    /// Fundo recuado para cavidades de waveform, LCD e VU meters (`#06080D`).
    static let studioWell = Color(hex: "#06080D")
    /// Fundo base da janela (`#0A0D14`).
    static let studioBase = Color(hex: "#0A0D14")
    /// Superfície principal de painéis (`#101520`).
    static let studioPanel = Color(hex: "#101520")
    /// Superfície elevada para cards e controles (`#171D2B`).
    static let studioRaised = Color(hex: "#171D2B")
    /// Superfície em destaque / hover (`#20283A`).
    static let studioHover = Color(hex: "#20283A")
    /// Borda sutil padrão (`white 8%`).
    static let studioLine = Color.white.opacity(0.08)
    /// Borda reforçada para foco e elementos ativos (`white 16%`).
    static let studioLineStrong = Color.white.opacity(0.16)

    /// Texto principal (`#F0F4FA`).
    static let studioFG = Color(hex: "#F0F4FA")
    /// Texto secundário (`#9AA5BB`).
    static let studioMuted = Color(hex: "#9AA5BB")
    /// Texto terciário / rótulos técnicos (`#6F7B93`).
    static let studioSubtle = Color(hex: "#6F7B93")

    /// Ciano funcional: Deck A / foco / ação principal (`#22D3EE`).
    static let studioAccent = Color(hex: "#22D3EE")
    /// Texto escuro sobre fundo accent (`#031E25`).
    static let studioAccentFG = Color(hex: "#031E25")
    /// Fundo suave accent (`#22D3EE` a 13%).
    static let studioAccentSoft = Color(hex: "#22D3EE").opacity(0.13)

    /// Coral: Deck B / cue-out (`#FB7185`).
    static let studioDeckB = Color(hex: "#FB7185")
    /// Âmbar: CUE / drop (`#F59E0B`).
    static let studioCue = Color(hex: "#F59E0B")
    /// Violeta: FX / IA / DDSP (`#A78BFA`).
    static let studioFX = Color(hex: "#A78BFA")

    /// Esmeralda: Play / OK / nominal VU (`#34D399`).
    static let studioOK = Color(hex: "#34D399")
    /// Amarelo alerta (`#FBBF24`).
    static let studioWarn = Color(hex: "#FBBF24")
    /// Erro crítico (`#FB7185`).
    static let studioBad = Color(hex: "#FB7185")

    /// Inicializa uma `Color` a partir de string hexadecimal (`#RGB`, `#RRGGBB`, `#RRGGBBAA`).
    init(hex: String) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&int)

        let r, g, b, a: UInt64
        switch cleaned.count {
        case 3:
            (r, g, b, a) = (
                ((int >> 8) & 0xF) * 17,
                ((int >> 4) & 0xF) * 17,
                (int & 0xF) * 17,
                255
            )
        case 6:
            (r, g, b, a) = (
                (int >> 16) & 0xFF,
                (int >> 8) & 0xFF,
                int & 0xFF,
                255
            )
        case 8:
            (r, g, b, a) = (
                (int >> 24) & 0xFF,
                (int >> 16) & 0xFF,
                (int >> 8) & 0xFF,
                int & 0xFF
            )
        default:
            (r, g, b, a) = (34, 211, 238, 255)
        }

        self.init(
            .sRGB,
            red: Double(r) / 255.0,
            green: Double(g) / 255.0,
            blue: Double(b) / 255.0,
            opacity: Double(a) / 255.0
        )
    }
}

// MARK: - Helpers de Cores de Domínio

public extension AudioAccent {
    var swiftUIColor: Color {
        switch self {
        case .cyan: return .studioAccent
        case .coral: return .studioDeckB
        case .violet: return .studioFX
        case .mint: return .studioOK
        case .amber: return .studioCue
        }
    }
}

public extension CamelotColor {
    var borderColor: Color { Color(hex: hex).opacity(0.38) }
    var fillColor: Color { Color(hex: hex).opacity(0.16) }
    var foregroundColor: Color { Color(hex: text) }
}

public extension IssueSeverity {
    var studioColor: Color {
        switch self {
        case .critical: return .studioBad
        case .warning: return .studioWarn
        case .info: return .studioMuted
        }
    }
}

// MARK: - Modificadores de Superfície & Tipografia

private struct StudioPanelModifier: ViewModifier {
    var cornerRadius: CGFloat
    var borderColor: Color

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(hex: "#121825"), Color(hex: "#0F141E")],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
            .shadow(color: .black.opacity(0.45), radius: 14, x: 0, y: 6)
    }
}

private struct StudioCardModifier: ViewModifier {
    var cornerRadius: CGFloat
    var borderColor: Color

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(hex: "#192030"), Color(hex: "#151B28")],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
    }
}

private struct StudioWellModifier: ViewModifier {
    var cornerRadius: CGFloat
    var borderColor: Color

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color.studioWell)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
    }
}

private struct StudioLCDModifier: ViewModifier {
    var cornerRadius: CGFloat

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(hex: "#070A10"), Color(hex: "#05070C")],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.08), lineWidth: 1)
            )
    }
}

public extension View {
    func studioPanel(cornerRadius: CGFloat = 12, borderColor: Color = .studioLine) -> some View {
        modifier(StudioPanelModifier(cornerRadius: cornerRadius, borderColor: borderColor))
    }

    func studioCard(cornerRadius: CGFloat = 10, borderColor: Color = .studioLine) -> some View {
        modifier(StudioCardModifier(cornerRadius: cornerRadius, borderColor: borderColor))
    }

    func studioWell(cornerRadius: CGFloat = 8, borderColor: Color = Color.white.opacity(0.07)) -> some View {
        modifier(StudioWellModifier(cornerRadius: cornerRadius, borderColor: borderColor))
    }

    func studioLCD(cornerRadius: CGFloat = 8) -> some View {
        modifier(StudioLCDModifier(cornerRadius: cornerRadius))
    }

    func studioMono(size: CGFloat = 12, weight: Font.Weight = .regular) -> some View {
        self
            .font(.system(size: size, weight: weight, design: .monospaced))
            .monospacedDigit()
    }

    func studioFieldChrome(cornerRadius: CGFloat = 8) -> some View {
        self
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color.studioWell)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )
    }
}

// MARK: - Estilos de Botão do Studio

public struct StudioButtonStyle: ButtonStyle {
    public enum Variant {
        case primary
        case secondary
        case ghost
        case danger
    }

    public enum Size {
        case sm
        case md
        case lg
    }

    public let variant: Variant
    public let size: Size
    @Environment(\.isEnabled) private var isEnabled

    public init(variant: Variant = .secondary, size: Size = .md) {
        self.variant = variant
        self.size = size
    }

    public func makeBody(configuration: Configuration) -> some View {
        let hPad: CGFloat = size == .sm ? 10 : (size == .lg ? 16 : 12)
        let vPad: CGFloat = size == .sm ? 5 : (size == .lg ? 9 : 6)
        let fontSize: CGFloat = size == .sm ? 12 : (size == .lg ? 14 : 13)
        let radius: CGFloat = size == .sm ? 6 : 8

        configuration.label
            .font(.system(size: fontSize, weight: variant == .primary ? .semibold : .medium))
            .padding(.horizontal, hPad)
            .padding(.vertical, vPad)
            .foregroundStyle(foregroundColor(pressed: configuration.isPressed))
            .background(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .fill(backgroundColor(pressed: configuration.isPressed))
            )
            .overlay(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
            .opacity(isEnabled ? 1.0 : 0.42)
            .scaleEffect(configuration.isPressed && isEnabled ? 0.985 : 1.0)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }

    private func foregroundColor(pressed: Bool) -> Color {
        switch variant {
        case .primary:
            return .studioAccentFG
        case .secondary:
            return .studioFG
        case .ghost:
            return pressed ? .studioFG : .studioMuted
        case .danger:
            return .studioBad
        }
    }

    private func backgroundColor(pressed: Bool) -> Color {
        switch variant {
        case .primary:
            return pressed ? Color(hex: "#5EE3F5") : .studioAccent
        case .secondary:
            return pressed ? .studioHover : .studioRaised
        case .ghost:
            return pressed ? Color.studioRaised.opacity(0.8) : .clear
        case .danger:
            return pressed ? Color.studioBad.opacity(0.22) : Color.studioBad.opacity(0.10)
        }
    }

    private var borderColor: Color {
        switch variant {
        case .primary:
            return Color.white.opacity(0.28)
        case .secondary:
            return .studioLine
        case .ghost:
            return .clear
        case .danger:
            return Color.studioBad.opacity(0.32)
        }
    }
}

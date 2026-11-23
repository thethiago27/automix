import AppKit
import AutoMixCore
import SwiftUI

// MARK: - Aparência do Studio

/// Preferência de aparência do AutoMix Studio (Segue o sistema, Escuro ou Claro).
public enum StudioAppearance: String, CaseIterable, Identifiable, Sendable {
    case system
    case dark
    case light

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .system: return "Sistema"
        case .dark: return "Escuro"
        case .light: return "Claro"
        }
    }

    public var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .dark: return .dark
        case .light: return .light
        }
    }
}

// MARK: - Helpers Dinâmicos de Cor (AppKit / WCAG)

private extension NSColor {
    static func studioDynamic(dark: NSColor, light: NSColor) -> NSColor {
        NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
        }
    }

    convenience init(srgbHex hex: String, alpha: CGFloat = 1.0) {
        let (r, g, b, a) = Color.parseHexRGBA(hex)
        self.init(srgbRed: r, green: g, blue: b, alpha: alpha * a)
    }

    /// Escurece a cor em espaço RGB linear para atingir uma luminância relativa máxima no Modo Claro,
    /// preservando o matiz original com contraste WCAG-AA sobre superfícies claras.
    func darkenedForLightMode(targetLuminance: CGFloat = 0.13) -> NSColor {
        guard let rgb = usingColorSpace(.sRGB) else { return self }
        let r = rgb.redComponent
        let g = rgb.greenComponent
        let b = rgb.blueComponent
        let a = rgb.alphaComponent

        func toLinear(_ c: CGFloat) -> CGFloat {
            c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
        }

        func toSRGB(_ c: CGFloat) -> CGFloat {
            let clamped = max(0, min(1, c))
            return clamped <= 0.0031308 ? (12.92 * clamped) : (1.055 * pow(clamped, 1.0 / 2.4) - 0.055)
        }

        let rl = toLinear(r)
        let gl = toLinear(g)
        let bl = toLinear(b)
        let luminance = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl

        guard luminance > targetLuminance, luminance > 1e-6 else { return self }
        let scale = targetLuminance / luminance
        return NSColor(
            srgbRed: toSRGB(rl * scale),
            green: toSRGB(gl * scale),
            blue: toSRGB(bl * scale),
            alpha: a
        )
    }
}

// MARK: - Paleta Oficial Adaptativa do AutoMix Studio

public extension Color {
    // MARK: Superfícies & Hierarquia

    /// Fundo base da janela com tintagem nativa do desktop (macOS Tahoe).
    static let studioBase = Color(nsColor: .windowBackgroundColor)

    /// Superfície principal elevada de painéis (`#15181F` escuro / `#FFFFFF` claro).
    static let studioPanel = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#15181F"),
            light: NSColor(srgbHex: "#FFFFFF")
        )
    )

    /// Superfície secundária elevada para cards e controles (`#1E222C` escuro / `#F1F3F6` claro).
    static let studioRaised = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#1E222C"),
            light: NSColor(srgbHex: "#F1F3F6")
        )
    )

    /// Tintagem adaptativa de hover (`white 10%` escuro / `black 6%` claro).
    static let studioHover = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbRed: 1, green: 1, blue: 1, alpha: 0.10),
            light: NSColor(srgbRed: 0, green: 0, blue: 0, alpha: 0.06)
        )
    )

    /// Cavidade recuada de precisão para waveforms, LCDs, VU meters e espectrogramas.
    /// Permanece escura nos dois modos (`#0B0E14` / `#141821`) para máximo contraste instrumental.
    static let studioWell = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#0B0E14"),
            light: NSColor(srgbHex: "#141821")
        )
    )

    /// Fundo semântico nativo para editores de texto e YAML.
    static let studioEditorBackground = Color(nsColor: .textBackgroundColor)

    /// Borda divisória sutil padrão do sistema.
    static let studioLine = Color(nsColor: .separatorColor)

    /// Borda reforçada adaptativa para foco e divisões explícitas (`18%`).
    static let studioLineStrong = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbRed: 1, green: 1, blue: 1, alpha: 0.18),
            light: NSColor(srgbRed: 0, green: 0, blue: 0, alpha: 0.18)
        )
    )

    // MARK: Tipografia Semântica

    /// Texto principal adaptativo.
    static let studioFG = Color.primary
    /// Texto secundário adaptativo.
    static let studioMuted = Color.secondary
    /// Texto terciário / rótulos técnicos adaptativos.
    static let studioSubtle = Color(nsColor: .tertiaryLabelColor)

    // MARK: Cores Semânticas de Domínio (WCAG-AA em Claro e Escuro)

    /// Ciano / Azul funcional: Deck A / foco / ação principal (`#22D3EE` / `#0284C7`).
    static let studioAccent = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#22D3EE"),
            light: NSColor(srgbHex: "#0284C7")
        )
    )

    /// Texto contrastado sobre fundo `studioAccent` (`#031E25` / `#FFFFFF`).
    static let studioAccentFG = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#031E25"),
            light: NSColor(srgbHex: "#FFFFFF")
        )
    )

    /// Fundo suave accent (`0.14` escuro / `0.12` claro).
    static let studioAccentSoft = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#22D3EE", alpha: 0.14),
            light: NSColor(srgbHex: "#0284C7", alpha: 0.12)
        )
    )

    /// Coral / Carmesim: Deck B / cue-out (`#FB7185` / `#E11D48`).
    static let studioDeckB = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#FB7185"),
            light: NSColor(srgbHex: "#E11D48")
        )
    )

    /// Âmbar: CUE / drop (`#F59E0B` / `#D97706`).
    static let studioCue = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#F59E0B"),
            light: NSColor(srgbHex: "#D97706")
        )
    )

    /// Violeta: FX / IA / DDSP (`#A78BFA` / `#7C3AED`).
    static let studioFX = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#A78BFA"),
            light: NSColor(srgbHex: "#7C3AED")
        )
    )

    /// Esmeralda: Play / OK / nominal (`#34D399` / `#059669`).
    static let studioOK = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#34D399"),
            light: NSColor(srgbHex: "#059669")
        )
    )

    /// Amarelo / Âmbar de alerta (`#FBBF24` / `#B45309`).
    static let studioWarn = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#FBBF24"),
            light: NSColor(srgbHex: "#B45309")
        )
    )

    /// Erro crítico (`#FB7185` / `#DC2626`).
    static let studioBad = Color(
        nsColor: .studioDynamic(
            dark: NSColor(srgbHex: "#FB7185"),
            light: NSColor(srgbHex: "#DC2626")
        )
    )

    // MARK: Tokens Internos de Instrumentos (`studioWell` / `studioLCD`)
    // Usados exclusivamente dentro das cavidades escuras de áudio (waveforms, VU, espectrograma).

    static let studioWellFG = Color(hex: "#F0F4FA")
    static let studioWellMuted = Color(hex: "#9AA5BB")
    static let studioWellLine = Color.white.opacity(0.12)
    static let studioWellTrack = Color(hex: "#232A3A")
    static let studioWellAccent = Color(hex: "#22D3EE")
    static let studioWellAccentFG = Color(hex: "#031E25")
    static let studioWellDeckB = Color(hex: "#FB7185")
    static let studioWellDeckBFG = Color(hex: "#1F050B")
    static let studioWellFX = Color(hex: "#A78BFA")
    static let studioWellOK = Color(hex: "#34D399")
    static let studioWellWarn = Color(hex: "#FBBF24")
    static let studioWellWarnFG = Color(hex: "#090C14")
    static let studioWellBad = Color(hex: "#FB7185")

    // MARK: Conversão Hexadecimal & Adaptação Dinâmica

    /// Inicializa uma `Color` a partir de string hexadecimal (`#RGB`, `#RRGGBB`, `#RRGGBBAA`).
    init(hex: String) {
        let (r, g, b, a) = Self.parseHexRGBA(hex)
        self.init(.sRGB, red: Double(r), green: Double(g), blue: Double(b), opacity: Double(a))
    }

    /// Retorna uma cor dinâmica baseada em um hex vivo (escuro) e versão escurecida WCAG-AA no claro.
    static func studioAdaptiveHex(_ hex: String) -> Color {
        let darkColor = NSColor(srgbHex: hex)
        let lightColor = darkColor.darkenedForLightMode(targetLuminance: 0.14)
        return Color(nsColor: .studioDynamic(dark: darkColor, light: lightColor))
    }

    /// Cria uma cor dinâmica explícita a partir de pares hexadecimais para modos Escuro e Claro.
    static func studioDynamic(
        darkHex: String,
        darkAlpha: CGFloat = 1.0,
        lightHex: String,
        lightAlpha: CGFloat = 1.0
    ) -> Color {
        Color(
            nsColor: .studioDynamic(
                dark: NSColor(srgbHex: darkHex, alpha: darkAlpha),
                light: NSColor(srgbHex: lightHex, alpha: lightAlpha)
            )
        )
    }

    fileprivate static func parseHexRGBA(_ hex: String) -> (CGFloat, CGFloat, CGFloat, CGFloat) {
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

        return (
            CGFloat(r) / 255.0,
            CGFloat(g) / 255.0,
            CGFloat(b) / 255.0,
            CGFloat(a) / 255.0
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
    var borderColor: Color {
        let base = NSColor(srgbHex: hex)
        let dark = base.withAlphaComponent(0.38)
        let light = base.darkenedForLightMode(targetLuminance: 0.22).withAlphaComponent(0.42)
        return Color(nsColor: .studioDynamic(dark: dark, light: light))
    }

    var fillColor: Color {
        let base = NSColor(srgbHex: hex)
        let dark = base.withAlphaComponent(0.16)
        let light = base.darkenedForLightMode(targetLuminance: 0.26).withAlphaComponent(0.13)
        return Color(nsColor: .studioDynamic(dark: dark, light: light))
    }

    var foregroundColor: Color {
        let dark = NSColor(srgbHex: text)
        let light = NSColor(srgbHex: hex).darkenedForLightMode(targetLuminance: 0.13)
        return Color(nsColor: .studioDynamic(dark: dark, light: light))
    }
}

public extension MusicMetadata.SectionMeta {
    var swiftUIColor: Color { Color.studioAdaptiveHex(color) }
    var wellColor: Color { Color(hex: color) }
}

public extension MusicMetadata.TransitionStyleMeta {
    var swiftUIColor: Color { Color.studioAdaptiveHex(color) }
}

public extension MusicMetadata.EffectMeta {
    var swiftUIColor: Color { Color.studioAdaptiveHex(color) }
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
//
// Camada de conteúdo (Liquid Glass / HIG "Materials"): painéis, cards, wells e LCDs
// usam preenchimento sólido + filete 1pt. Sem gradientes, brilhos ou sombras: a hierarquia
// vem da camada funcional (toolbar, sidebar e dock em vidro) flutuando sobre o conteúdo.

private struct StudioPanelModifier: ViewModifier {
    var cornerRadius: CGFloat
    var borderColor: Color

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color.studioPanel)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
    }
}

private struct StudioCardModifier: ViewModifier {
    var cornerRadius: CGFloat
    var borderColor: Color

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(Color.studioRaised)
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
                    .fill(Color.studioWell)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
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

    func studioWell(cornerRadius: CGFloat = 8, borderColor: Color = .studioLine) -> some View {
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

    /// Tipografia semântica monoespaçada com dígitos tabulares (Dynamic Type nativo).
    func studioNumericFont(_ style: Font = .callout, weight: Font.Weight = .regular) -> some View {
        self
            .font(style.monospaced().weight(weight))
            .monospacedDigit()
    }
}

// MARK: - Liquid Glass (camada funcional)
//
// HIG "Materials": o vidro é reservado à camada funcional que flutua sobre o conteúdo
// (dock de transporte, toasts, aviso de inicialização). Nunca aplicar em painéis, cards,
// wells, LCDs ou tabelas, e nunca empilhar vidro sobre vidro.
// macOS 26+: vidro do sistema. macOS 14–15: material regular equivalente.

public extension View {
    /// Superfície de vidro regular para um elemento flutuante da camada funcional.
    @ViewBuilder
    func studioGlass(cornerRadius: CGFloat) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        if #available(macOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.regularMaterial, in: shape)
                .overlay(shape.strokeBorder(Color.studioLineStrong, lineWidth: 1))
        }
    }

    /// Superfície de vidro em cápsula (opcionalmente interativa) para controles flutuantes.
    @ViewBuilder
    func studioGlassCapsule(interactive: Bool = false) -> some View {
        if #available(macOS 26.0, *) {
            glassEffect(interactive ? .regular.interactive() : .regular, in: .capsule)
        } else {
            background(.regularMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(Color.studioLineStrong, lineWidth: 1))
        }
    }

    /// Estilo de botão de vidro nativo no macOS 26+, com fallback `.bordered` no macOS 14–15.
    @ViewBuilder
    func studioGlassButtonStyle() -> some View {
        if #available(macOS 26.0, *) {
            buttonStyle(.glass)
        } else {
            buttonStyle(.bordered)
        }
    }

    /// Efeito suave de borda de rolagem sob barras Liquid Glass no macOS 26+.
    @ViewBuilder
    func studioScrollEdgeEffect() -> some View {
        if #available(macOS 26.0, *) {
            scrollEdgeEffectStyle(.soft, for: .all)
        } else {
            self
        }
    }

    /// Vidro para uma barra flutuante encostada na borda da janela (ex.: dock de transporte).
    /// No macOS 26+ os cantos são concêntricos com os da janela (HIG › Toolbars/Layout),
    /// com raio mínimo `minimumRadius` quando não há forma de contêiner.
    @ViewBuilder
    func studioFloatingBarGlass(minimumRadius: CGFloat) -> some View {
        if #available(macOS 26.0, *) {
            glassEffect(
                .regular,
                in: ConcentricRectangle(corners: .concentric(minimum: .fixed(minimumRadius)), isUniform: true)
            )
        } else {
            studioGlass(cornerRadius: minimumRadius)
        }
    }

    /// Estilo da única ação proeminente da toolbar (HIG: uma por vista, no lado trailing).
    @ViewBuilder
    func studioProminentToolbarStyle() -> some View {
        if #available(macOS 26.0, *) {
            buttonStyle(.glassProminent)
        } else {
            buttonStyle(.borderedProminent)
        }
    }

    /// Barra inferior que flutua sobre o conteúdo rolável. No macOS 26+ é registrada como
    /// barra (`safeAreaBar`), então o conteúdo rola por baixo com o efeito de borda do sistema.
    @ViewBuilder
    func studioBottomBar<Bar: View>(@ViewBuilder _ bar: () -> Bar) -> some View {
        if #available(macOS 26.0, *) {
            safeAreaBar(edge: .bottom, spacing: 0) { bar() }
        } else {
            safeAreaInset(edge: .bottom, spacing: 0) { bar() }
        }
    }
}

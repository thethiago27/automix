import AutoMixCore
import SwiftUI

/// Tracker não-observável para estado interno de spin durante `backspin` e `brake`
/// sem disparar mutação de `@State` durante a passagem de desenho do `Canvas`.
private final class JogSpinTracker {
    var spinAngle: Double = 0
    var lastTimestamp: TimeInterval?
    var lastTrick: DeckTrick?
}

/// Tracker não-observável de ângulo/posição para gestos contínuos de scratch no prato.
private final class JogDragTracker {
    var isActive = false
    var lastAngle: Double = 0
    var lastX: CGFloat = 0

    func begin(at point: CGPoint, center: CGPoint) {
        isActive = true
        lastAngle = atan2(point.y - center.y, point.x - center.x)
        lastX = point.x
    }

    func reset() {
        isActive = false
        lastAngle = 0
        lastX = 0
    }
}

/// Jog Wheel CDJ-3000 de alta taxa de quadros (60 fps via `TimelineView`):
/// - Aro externo usinado com sulcos de vinil rotativos sincronizados a 33⅓ RPM.
/// - Anel de fase de compasso (4 tempos), indicador de ponto CUE e anel perimetral
///   reativo ao medidor VU e aos efeitos `backspin` / `vinyl brake`.
/// - Visor LCD central (`studioWell`) com BPM efetivo, tempo decorrido/restante, pitch % e status.
/// - `DragGesture` interativo para scratch/nudge circular (ou horizontal próximo ao eixo).
public struct DjJogWheelView: View {
    private let deckId: DeckId
    private let trackLoaded: Bool
    private let playing: Bool
    private let currentTime: Double
    private let duration: Double
    private let bpm: Double
    private let pitchPct: Double
    private let musicalKey: String
    private let cuePoint: Double
    private let beats: [Double]
    private let loop: DeckLoopState?
    private let trickActive: DeckTrick?
    private let vuLevel: Float
    private let wellAccent: Color
    private let size: CGFloat
    private let livePositionProvider: () -> Double
    private let onSeek: (Double) -> Void

    @State private var spinTracker = JogSpinTracker()
    @State private var dragTracker = JogDragTracker()
    @State private var isScratching = false
    @State private var isHovering = false

    public init(
        deck: DeckState,
        vuLevel: Float = 0,
        accent: Color? = nil,
        size: CGFloat = 152,
        livePositionProvider: @escaping () -> Double,
        onSeek: @escaping (Double) -> Void
    ) {
        self.deckId = deck.id
        self.trackLoaded = deck.trackId != nil
        self.playing = deck.playing
        self.currentTime = deck.currentTime
        self.duration = deck.duration
        self.bpm = deck.bpm
        self.pitchPct = deck.pitchPct
        self.musicalKey = deck.musicalKey
        self.cuePoint = deck.cuePoint
        self.beats = deck.beats
        self.loop = deck.loop
        self.trickActive = deck.trickActive
        self.vuLevel = vuLevel
        self.wellAccent = accent.map(Self.resolveWellAccent) ?? (deck.id == .A ? .studioWellAccent : .studioWellDeckB)
        self.size = size
        self.livePositionProvider = livePositionProvider
        self.onSeek = onSeek
    }

    public init(
        deckId: DeckId = .A,
        trackLoaded: Bool,
        playing: Bool,
        currentTime: Double,
        duration: Double,
        bpm: Double,
        pitchPct: Double = 0,
        musicalKey: String = "",
        cuePoint: Double = 0,
        beats: [Double] = [],
        loop: DeckLoopState? = nil,
        trickActive: DeckTrick? = nil,
        vuLevel: Float = 0,
        accent: Color = .studioAccent,
        size: CGFloat = 152,
        livePositionProvider: (() -> Double)? = nil,
        onSeek: @escaping (Double) -> Void
    ) {
        self.deckId = deckId
        self.trackLoaded = trackLoaded
        self.playing = playing
        self.currentTime = currentTime
        self.duration = duration
        self.bpm = bpm
        self.pitchPct = pitchPct
        self.musicalKey = musicalKey
        self.cuePoint = cuePoint
        self.beats = beats
        self.loop = loop
        self.trickActive = trickActive
        self.vuLevel = vuLevel
        self.wellAccent = Self.resolveWellAccent(accent)
        self.size = size
        self.livePositionProvider = livePositionProvider ?? { currentTime }
        self.onSeek = onSeek
    }

    private static func resolveWellAccent(_ color: Color) -> Color {
        if color == .studioAccent { return .studioWellAccent }
        if color == .studioDeckB { return .studioWellDeckB }
        if color == .studioFX { return .studioWellFX }
        if color == .studioOK { return .studioWellOK }
        if color == .studioWarn || color == .studioCue { return .studioWellWarn }
        if color == .studioBad { return .studioWellBad }
        return color
    }

    private var shouldAnimate: Bool {
        playing || trickActive != nil || isScratching
    }

    private var effectiveBpm: Double {
        max(0, bpm * (1.0 + pitchPct / 100.0))
    }

    public var body: some View {
        let wheelCenter = CGPoint(x: size / 2, y: size / 2)

        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !shouldAnimate)) { timeline in
            Canvas { context, canvasSize in
                drawPlatter(
                    context: &context,
                    canvasSize: canvasSize,
                    now: timeline.date.timeIntervalSinceReferenceDate
                )
            }
            .frame(width: size, height: size)
        }
        .contentShape(Circle())
        .onHover { hovering in
            isHovering = hovering
        }
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { gesture in
                    guard trackLoaded, duration > 0 else { return }
                    if !dragTracker.isActive {
                        isScratching = true
                        dragTracker.begin(at: gesture.location, center: wheelCenter)
                        return
                    }

                    let dx = gesture.location.x - wheelCenter.x
                    let dy = gesture.location.y - wheelCenter.y
                    let dist = hypot(dx, dy)
                    let deltaSec: Double

                    if dist > 10 {
                        let angle = atan2(dy, dx)
                        var dAngle = angle - dragTracker.lastAngle
                        if dAngle > .pi { dAngle -= .pi * 2 }
                        if dAngle < -.pi { dAngle += .pi * 2 }
                        dragTracker.lastAngle = angle
                        deltaSec = (dAngle / (.pi * 2)) * 2.4
                    } else {
                        deltaSec = Double(gesture.location.x - dragTracker.lastX) * 0.04
                    }

                    dragTracker.lastX = gesture.location.x
                    let base = livePositionProvider()
                    let clamped = max(0, min(duration, base + deltaSec))
                    onSeek(clamped)
                }
                .onEnded { _ in
                    isScratching = false
                    dragTracker.reset()
                }
        )
        .help(
            trackLoaded
                ? "Jog Wheel Deck \(deckId.rawValue) · Arraste em círculo para scratch ou nudge"
                : "Carregue uma faixa no Deck \(deckId.rawValue) para usar o Jog Wheel"
        )
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Jog Wheel Deck \(deckId.rawValue)")
        .accessibilityValue(trackLoaded ? String(format: "%.1f BPM", effectiveBpm) : "Vazio")
    }

    // MARK: - Desenho 60 FPS do Prato CDJ-3000

    private func drawPlatter(context: inout GraphicsContext, canvasSize: CGSize, now: TimeInterval) {
        let w = canvasSize.width
        let h = canvasSize.height
        let cx = w / 2.0
        let cy = h / 2.0
        let center = CGPoint(x: cx, y: cy)
        let outerR = min(cx, cy) - 2.0
        guard outerR > 16 else { return }

        let livePos = trackLoaded ? max(0, livePositionProvider()) : 0
        let angle = resolveSpinAngle(livePos: livePos, now: now)
        let scale = max(0.65, size / 152.0)

        // 1. Recesso externo usinado + filete de contorno adaptativo
        let outerRect = CGRect(x: cx - outerR, y: cy - outerR, width: outerR * 2, height: outerR * 2)
        context.fill(Path(ellipseIn: outerRect), with: .color(.studioWell))
        context.stroke(Path(ellipseIn: outerRect), with: .color(.studioLineStrong), lineWidth: 1.0)

        // Aro interno e marcação serrilhada estilo CDJ
        let rimR = outerR - 5.0 * scale
        let rimRect = CGRect(x: cx - rimR, y: cy - rimR, width: rimR * 2, height: rimR * 2)
        context.stroke(Path(ellipseIn: rimRect), with: .color(.studioWellLine), lineWidth: 1.0)

        let notches = 48
        for i in 0..<notches {
            let a = (Double(i) / Double(notches)) * .pi * 2.0 + angle * 0.35
            let p0 = CGPoint(x: cx + cos(a) * (outerR - 1.2), y: cy + sin(a) * (outerR - 1.2))
            let p1 = CGPoint(x: cx + cos(a) * (rimR + 0.5), y: cy + sin(a) * (rimR + 0.5))
            var tick = Path()
            tick.move(to: p0)
            tick.addLine(to: p1)
            context.stroke(
                tick,
                with: .color(i % 4 == 0 ? Color.studioWellFG.opacity(0.32) : Color.studioWellLine.opacity(0.85)),
                lineWidth: (i % 4 == 0 ? 1.25 : 0.9) * scale
            )
        }

        // 2. Superfície plana usinada do prato vinil + sulcos concêntricos
        let platterR = rimR - 1.0
        let platterRect = CGRect(x: cx - platterR, y: cy - platterR, width: platterR * 2, height: platterR * 2)
        context.fill(Path(ellipseIn: platterRect), with: .color(Color.studioWellTrack.opacity(0.45)))
        context.stroke(Path(ellipseIn: platterRect), with: .color(.studioWellLine), lineWidth: 1.0)

        for frac in [0.89, 0.81, 0.73, 0.65] {
            let r = platterR * frac
            let grooveRect = CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)
            context.stroke(Path(ellipseIn: grooveRect), with: .color(Color.studioWellLine.opacity(0.65)), lineWidth: 0.75)
        }

        let hubR = platterR * 0.46
        for i in 0..<6 {
            let spokeA = angle + Double(i) * (.pi / 3.0)
            var spoke = Path()
            spoke.move(to: CGPoint(x: cx + cos(spokeA) * (hubR + 6), y: cy + sin(spokeA) * (hubR + 6)))
            spoke.addLine(to: CGPoint(x: cx + cos(spokeA) * (platterR - 6), y: cy + sin(spokeA) * (platterR - 6)))
            context.stroke(spoke, with: .color(Color.studioWellLine.opacity(0.55)), lineWidth: 1.0)
        }

        // 3. Anel de fase de batida (4 tempos no compasso)
        let phaseRingR = platterR - 7.5 * scale
        if trackLoaded, effectiveBpm > 0 {
            let (beatIdx, beatFrac) = beatPhaseInfo(at: livePos)
            let barStep = ((beatIdx % 4) + 4) % 4
            let kickPulse = playing ? max(0, 1.0 - beatFrac * 4.5) : 0
            let segSpan = (.pi * 2.0) / 4.0
            let gapRad = 0.14

            for q in 0..<4 {
                let startA = -Double.pi / 2.0 + Double(q) * segSpan + gapRad * 0.5
                let endA = startA + segSpan - gapRad
                var seg = Path()
                seg.addArc(center: center, radius: phaseRingR, startAngle: .radians(startA), endAngle: .radians(endA), clockwise: false)

                let isCurrent = q == barStep
                let segColor: Color
                if !isCurrent {
                    segColor = .studioWellLine
                } else if q == 0 {
                    segColor = Color.studioWellWarn.opacity(0.75 + 0.25 * kickPulse)
                } else {
                    segColor = wellAccent.opacity(0.72 + 0.28 * kickPulse)
                }
                context.stroke(
                    seg,
                    with: .color(segColor),
                    style: StrokeStyle(lineWidth: isCurrent ? 2.4 * scale : 1.5 * scale, lineCap: .round)
                )
            }
        }

        // 4. Anel perimetral de estado (VU reativo, loop ou trick — sem halo difuso)
        let ledR = platterR - 3.0 * scale
        let ledRect = CGRect(x: cx - ledR, y: cy - ledR, width: ledR * 2, height: ledR * 2)
        let ledColor: Color
        let ledWidth: CGFloat

        if !trackLoaded {
            ledColor = .studioWellTrack
            ledWidth = 1.6 * scale
        } else if let trick = trickActive {
            let pulse = 0.5 + 0.5 * sin(now * 20.0)
            let trickColor: Color = trick == .backspin ? .studioWellWarn : .studioWellDeckB
            ledColor = trickColor.opacity(0.60 + 0.40 * pulse)
            ledWidth = (2.4 + 1.1 * pulse) * scale
        } else if isScratching {
            ledColor = wellAccent
            ledWidth = 3.0 * scale
        } else if let loop {
            ledColor = loop.isSlipRoll ? .studioWellWarn : .studioWellAccent
            ledWidth = 2.6 * scale
        } else if playing {
            let vu = Double(max(0, min(1, vuLevel)))
            ledColor = wellAccent.opacity(0.62 + 0.38 * vu)
            ledWidth = (2.0 + vu * 1.8) * scale
        } else if isHovering {
            ledColor = Color.studioWellWarn.opacity(0.85)
            ledWidth = 2.1 * scale
        } else {
            ledColor = Color.studioWellWarn.opacity(0.58)
            ledWidth = 1.9 * scale
        }
        context.stroke(Path(ellipseIn: ledRect), with: .color(ledColor), lineWidth: ledWidth)

        // 5. Arco de progresso na faixa + marcador CUE + agulha giratória
        if trackLoaded, duration > 0 {
            let progress = max(0, min(1, livePos / duration))
            let progR = hubR + 4.0 * scale
            let progTrackRect = CGRect(x: cx - progR, y: cy - progR, width: progR * 2, height: progR * 2)
            context.stroke(Path(ellipseIn: progTrackRect), with: .color(Color.studioWellLine.opacity(0.5)), lineWidth: 1.4 * scale)

            if progress > 0.001 {
                var progArc = Path()
                progArc.addArc(
                    center: center,
                    radius: progR,
                    startAngle: .radians(-.pi / 2),
                    endAngle: .radians(-.pi / 2 + progress * .pi * 2),
                    clockwise: false
                )
                context.stroke(
                    progArc,
                    with: .color(wellAccent.opacity(0.88)),
                    style: StrokeStyle(lineWidth: 2.2 * scale, lineCap: .round)
                )
            }

            // Marcador do ponto CUE no anel de progresso
            let cuePct = max(0, min(1, cuePoint / duration))
            let cueAngle = -.pi / 2 + cuePct * .pi * 2
            let cueInner = CGPoint(x: cx + cos(cueAngle) * (progR - 3.5 * scale), y: cy + sin(cueAngle) * (progR - 3.5 * scale))
            let cueOuter = CGPoint(x: cx + cos(cueAngle) * (progR + 3.5 * scale), y: cy + sin(cueAngle) * (progR + 3.5 * scale))
            var cueTick = Path()
            cueTick.move(to: cueInner)
            cueTick.addLine(to: cueOuter)
            context.stroke(cueTick, with: .color(.studioWellWarn), style: StrokeStyle(lineWidth: 2.0 * scale, lineCap: .round))

            // Agulha giratória de vinil
            let nx0 = cx + cos(angle) * (hubR + 2.5 * scale)
            let ny0 = cy + sin(angle) * (hubR + 2.5 * scale)
            let nx1 = cx + cos(angle) * (ledR - 2.4 * scale)
            let ny1 = cy + sin(angle) * (ledR - 2.4 * scale)
            var needle = Path()
            needle.move(to: CGPoint(x: nx0, y: ny0))
            needle.addLine(to: CGPoint(x: nx1, y: ny1))
            context.stroke(
                needle,
                with: .color(playing ? Color.studioWellFG : Color.studioWellFG.opacity(0.72)),
                style: StrokeStyle(lineWidth: 2.2 * scale, lineCap: .round)
            )

            let tipR = 2.1 * scale
            let tipRect = CGRect(x: nx1 - tipR, y: ny1 - tipR, width: tipR * 2, height: tipR * 2)
            let tipColor: Color = trickActive != nil ? .studioWellWarn : (playing ? wellAccent : .studioWellWarn)
            context.fill(Path(ellipseIn: tipRect), with: .color(tipColor))
        }

        // 6. Visor LCD central do CDJ (sólido studioWell + filete 1pt)
        let hubRect = CGRect(x: cx - hubR, y: cy - hubR, width: hubR * 2, height: hubR * 2)
        context.fill(Path(ellipseIn: hubRect), with: .color(.studioWell))
        context.stroke(Path(ellipseIn: hubRect), with: .color(.studioWellLine), lineWidth: 1.0)

        if !trackLoaded {
            let emptyLabel = Text("DECK \(deckId.rawValue)")
                .font(.system(size: 10 * scale, weight: .bold, design: .monospaced))
                .foregroundStyle(Color.studioWellMuted)
            context.draw(context.resolve(emptyLabel), at: CGPoint(x: cx, y: cy - 4 * scale), anchor: .center)

            let subLabel = Text("VAZIO")
                .font(.system(size: 7.5 * scale, weight: .medium, design: .monospaced))
                .foregroundStyle(Color.studioWellMuted.opacity(0.75))
            context.draw(context.resolve(subLabel), at: CGPoint(x: cx, y: cy + 8 * scale), anchor: .center)
            return
        }

        // Topo do LCD: Trick / Loop / Key
        let topBadge: String
        let topBadgeColor: Color
        if let trick = trickActive {
            topBadge = trick == .backspin ? "BACKSPIN" : "BRAKE"
            topBadgeColor = .studioWellWarn
        } else if let loop {
            topBadge = "\(loop.isSlipRoll ? "ROLL" : "LOOP") \(formatBeatFraction(loop.beats))b"
            topBadgeColor = loop.isSlipRoll ? .studioWellWarn : .studioWellAccent
        } else {
            topBadge = musicalKey.isEmpty ? "DECK \(deckId.rawValue)" : musicalKey
            topBadgeColor = wellAccent
        }

        let badgeText = Text(topBadge)
            .font(.system(size: 7.5 * scale, weight: .bold, design: .monospaced))
            .foregroundStyle(topBadgeColor)
        context.draw(context.resolve(badgeText), at: CGPoint(x: cx, y: cy - hubR * 0.48), anchor: .center)

        // BPM efetivo central
        let bpmStr = effectiveBpm > 0 ? String(format: "%.1f", effectiveBpm) : "---.-"
        let bpmText = Text(bpmStr)
            .font(.system(size: 13.5 * scale, weight: .bold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(Color.studioWellFG)
        context.draw(context.resolve(bpmText), at: CGPoint(x: cx, y: cy - 2 * scale), anchor: .center)

        // Tempo decorrido/restante + Pitch %
        let remaining = max(0, duration - livePos)
        let timeStr = "\(MusicMetadata.formatTime(livePos)) / -\(MusicMetadata.formatTime(remaining))"
        let timeText = Text(timeStr)
            .font(.system(size: 6.5 * scale, weight: .medium, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(Color.studioWellMuted)
        context.draw(context.resolve(timeText), at: CGPoint(x: cx, y: cy + hubR * 0.30), anchor: .center)

        let pitchStr = String(format: "%@%.1f%%", pitchPct >= 0 ? "+" : "", pitchPct)
        let pitchColor = abs(pitchPct) > 0.05 ? wellAccent : Color.studioWellMuted
        let pitchText = Text(pitchStr)
            .font(.system(size: 7.0 * scale, weight: .semibold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(pitchColor)
        context.draw(context.resolve(pitchText), at: CGPoint(x: cx, y: cy + hubR * 0.58), anchor: .center)
    }

    private func resolveSpinAngle(livePos: Double, now: TimeInterval) -> Double {
        let dt: Double
        if let prev = spinTracker.lastTimestamp {
            dt = max(0, min(0.1, now - prev))
        } else {
            dt = 0
        }
        spinTracker.lastTimestamp = now

        if let trick = trickActive {
            spinTracker.lastTrick = trick
            switch trick {
            case .backspin:
                spinTracker.spinAngle -= dt * 26.0
            case .brake:
                spinTracker.spinAngle += dt * 1.9
            }
            return spinTracker.spinAngle - .pi / 2.0
        }

        spinTracker.lastTrick = nil
        let target = (livePos / 1.8) * .pi * 2.0
        spinTracker.spinAngle = target
        return target - .pi / 2.0
    }

    private func beatPhaseInfo(at sec: Double) -> (index: Int, frac: Double) {
        if beats.count >= 2 {
            // Busca binária do último beat <= sec
            var lo = 0
            var hi = beats.count - 1
            if sec <= beats[0] {
                return (0, 0)
            }
            if sec >= beats[hi] {
                let lastStep = max(0.2, beats[hi] - beats[hi - 1])
                let extra = (sec - beats[hi]) / lastStep
                let idx = hi + Int(floor(extra))
                return (idx, extra - floor(extra))
            }
            while lo + 1 < hi {
                let mid = (lo + hi) / 2
                if beats[mid] <= sec {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            let span = max(0.1, beats[hi] - beats[lo])
            let frac = max(0, min(1, (sec - beats[lo]) / span))
            return (lo, frac)
        }
        let beatDur = 60.0 / max(40.0, effectiveBpm)
        let exact = max(0, sec / beatDur)
        let idx = Int(floor(exact))
        return (idx, exact - Double(idx))
    }

    private func formatBeatFraction(_ beats: Double) -> String {
        if abs(beats - 0.125) < 0.005 { return "1/8" }
        if abs(beats - 0.25) < 0.005 { return "1/4" }
        if abs(beats - 0.5) < 0.005 { return "1/2" }
        if abs(beats - 0.75) < 0.005 { return "3/4" }
        if abs(beats.rounded() - beats) < 0.01 { return "\(Int(beats.rounded()))" }
        return String(format: "%.1f", beats)
    }
}

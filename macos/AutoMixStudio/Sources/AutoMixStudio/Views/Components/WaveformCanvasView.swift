import AutoMixCore
import SwiftUI

/// Canvas interativo de waveform RGB de 3 bandas (Rekordbox-grade) com seções, grade de batidas,
/// marcadores de Cue In / Cue Out / Drop, regiões de loop/transição/destaque e scrub por clique/arraste.
public struct WaveformCanvasView: View {
    private let waveform: RgbWaveform?
    private let duration: Double
    private let currentTime: Double
    private let beats: [Double]
    private let downbeats: [Double]
    private let sections: [SectionInfo]
    private let dropBeat: Int?
    private let extraDropBeats: [Int]
    private let cueInSec: Double?
    private let cueOutSec: Double?
    private let highlightRange: ClosedRange<Double>?
    private let transitionSpans: [(Double, Double)]
    private let loopRanges: [(Double, Double)]
    private let fxRanges: [(Double, Double, String)]
    private let cutRanges: [(Double, Double)]
    private let height: CGFloat
    private let onSeek: ((Double) -> Void)?

    @State private var hoverRatio: CGFloat?

    public init(
        waveform: RgbWaveform?,
        duration: Double,
        currentTime: Double,
        beats: [Double] = [],
        downbeats: [Double] = [],
        sections: [SectionInfo] = [],
        dropBeat: Int? = nil,
        extraDropBeats: [Int] = [],
        cueInSec: Double? = nil,
        cueOutSec: Double? = nil,
        highlightRange: ClosedRange<Double>? = nil,
        transitionSpans: [(Double, Double)] = [],
        loopRanges: [(Double, Double)] = [],
        fxRanges: [(Double, Double, String)] = [],
        cutRanges: [(Double, Double)] = [],
        height: CGFloat = 76,
        onSeek: ((Double) -> Void)? = nil
    ) {
        self.waveform = waveform
        self.duration = duration
        self.currentTime = currentTime
        self.beats = beats
        self.downbeats = downbeats
        self.sections = sections
        self.dropBeat = dropBeat
        self.extraDropBeats = extraDropBeats
        self.cueInSec = cueInSec
        self.cueOutSec = cueOutSec
        self.highlightRange = highlightRange
        self.transitionSpans = transitionSpans
        self.loopRanges = loopRanges
        self.fxRanges = fxRanges
        self.cutRanges = cutRanges
        self.height = height
        self.onSeek = onSeek
    }

    private var safeDuration: Double {
        max(0.1, duration)
    }

    private func beatToSec(_ beat: Double) -> Double {
        guard !beats.isEmpty else {
            let maxBeat = Double(max(sections.map(\.endBeat).max() ?? 0, dropBeat ?? 0))
            if maxBeat > 0 && duration > 0 {
                return (beat / maxBeat) * duration
            }
            return beat * 0.5
        }
        let clamped = max(0, min(Double(beats.count - 1), beat))
        let lo = Int(floor(clamped))
        let hi = min(beats.count - 1, lo + 1)
        let frac = clamped - Double(lo)
        return beats[lo] * (1.0 - frac) + beats[hi] * frac
    }

    private var resolvedDownbeatsSec: [Double] {
        guard !downbeats.isEmpty else { return [] }
        if !beats.isEmpty, downbeats.contains(where: { $0 > safeDuration + 0.1 }) {
            return downbeats.map { beatToSec($0) }
        }
        return downbeats
    }

    public var body: some View {
        GeometryReader { geo in
            let width = max(1, geo.size.width)

            ZStack(alignment: .topLeading) {
                Canvas { context, size in
                    let w = size.width
                    let h = size.height
                    guard w > 0, h > 0 else { return }

                    let showSections = !sections.isEmpty && h >= 54
                    let topRibbonH: CGFloat = showSections ? 18 : 0
                    let waveTop: CGFloat = showSections ? topRibbonH + 3 : 2
                    let waveBottomMargin: CGFloat = showSections && !resolvedDownbeatsSec.isEmpty ? 12 : 2
                    let waveH = max(16, h - waveTop - waveBottomMargin)
                    let midY = waveTop + waveH / 2.0

                    func secToX(_ sec: Double) -> CGFloat {
                        CGFloat(max(0, min(1, sec / safeDuration))) * w
                    }

                    // Fundo recuado de instrumento
                    context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

                    // 1. Seções estruturais (Ribbon superior + coluna translúcida)
                    if showSections {
                        for section in sections {
                            let x0 = secToX(beatToSec(Double(section.startBeat)))
                            let x1 = secToX(beatToSec(Double(section.endBeat)))
                            let segW = max(1, x1 - x0)
                            let meta = MusicMetadata.sectionMeta[section.label] ?? MusicMetadata.sectionMeta[.verse]!
                            let sectionColor = meta.wellColor

                            context.fill(
                                Path(CGRect(x: x0, y: waveTop, width: segW, height: waveH)),
                                with: .color(sectionColor.opacity(0.11))
                            )
                            context.fill(
                                Path(CGRect(x: x0 + 0.5, y: 2, width: max(1, segW - 1), height: topRibbonH - 4)),
                                with: .color(sectionColor.opacity(0.18))
                            )
                            context.fill(
                                Path(CGRect(x: x0 + 0.5, y: 2, width: max(1, segW - 1), height: 2)),
                                with: .color(sectionColor)
                            )

                            if segW > 38 {
                                let labelText = Text(meta.label)
                                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(sectionColor)
                                context.draw(
                                    context.resolve(labelText),
                                    at: CGPoint(x: x0 + 5, y: 11),
                                    anchor: .leading
                                )
                            }
                        }
                    }

                    // 2. Zonas atenuadas fora de Cue In / Cue Out
                    if let cueInSec, let cueOutSec, duration > 0 {
                        let xIn = secToX(cueInSec)
                        let xOut = secToX(cueOutSec)
                        if xIn > 0 {
                            context.fill(
                                Path(CGRect(x: 0, y: waveTop, width: xIn, height: waveH)),
                                with: .color(Color.black.opacity(0.48))
                            )
                        }
                        if xOut < w {
                            context.fill(
                                Path(CGRect(x: xOut, y: waveTop, width: w - xOut, height: waveH)),
                                with: .color(Color.black.opacity(0.48))
                            )
                        }
                    }

                    // 3. Grade de batidas e downbeats
                    if duration > 0 {
                        for beatSec in beats {
                            let x = secToX(beatSec)
                            var line = Path()
                            line.move(to: CGPoint(x: x, y: waveTop))
                            line.addLine(to: CGPoint(x: x, y: waveTop + waveH))
                            context.stroke(line, with: .color(Color.white.opacity(0.04)), lineWidth: 0.75)
                        }

                        for (idx, downSec) in resolvedDownbeatsSec.enumerated() {
                            let x = secToX(downSec)
                            var line = Path()
                            line.move(to: CGPoint(x: x, y: waveTop))
                            line.addLine(to: CGPoint(x: x, y: waveTop + waveH))
                            context.stroke(line, with: .color(Color.white.opacity(0.14)), lineWidth: 1)

                            if showSections && idx % 8 == 0 {
                                let barText = Text("C\(idx + 1)")
                                    .font(.system(size: 8, weight: .medium, design: .monospaced))
                                    .foregroundStyle(Color.studioWellMuted)
                                context.draw(
                                    context.resolve(barText),
                                    at: CGPoint(x: x + 2, y: h - 6),
                                    anchor: .leading
                                )
                            }
                        }
                    }

                    // 4. Spans de transição
                    for (start, end) in transitionSpans where duration > 0 {
                        let x0 = secToX(start)
                        let x1 = secToX(end)
                        let spanW = max(2, x1 - x0)
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop, width: spanW, height: waveH)),
                            with: .color(Color.studioWellFX.opacity(0.16))
                        )
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop, width: spanW, height: 1.5)),
                            with: .color(Color.studioWellFX.opacity(0.7))
                        )
                    }

                    // 5. Faixa destacada (transição / janela FX)
                    if let highlightRange, duration > 0 {
                        let x0 = secToX(highlightRange.lowerBound)
                        let x1 = secToX(highlightRange.upperBound)
                        let spanW = max(3, x1 - x0)
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop, width: spanW, height: waveH)),
                            with: .color(Color.studioWellFX.opacity(0.20))
                        )
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop, width: spanW, height: 2)),
                            with: .color(Color.studioWellFX.opacity(0.88))
                        )
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop + waveH - 2, width: spanW, height: 2)),
                            with: .color(Color.studioWellFX.opacity(0.88))
                        )
                    }

                    // 6. Regiões de Loop, Cortes Internos e Efeitos Solo
                    for (start, end) in cutRanges where duration > 0 {
                        let x0 = secToX(start)
                        let x1 = secToX(end)
                        let spanW = max(3, x1 - x0)
                        let cutRect = CGRect(x: x0, y: waveTop, width: spanW, height: waveH)
                        context.fill(Path(cutRect), with: .color(Color.black.opacity(0.44)))
                        context.stroke(
                            Path(cutRect.insetBy(dx: 0.5, dy: 0.5)),
                            with: .color(Color.studioWellDeckB.opacity(0.72)),
                            style: StrokeStyle(lineWidth: 1, dash: [3, 3])
                        )
                        if spanW > 38 && h >= 52 {
                            let cutLabel = Text("CORTE")
                                .font(.system(size: 8, weight: .bold, design: .monospaced))
                                .foregroundStyle(Color.studioWellDeckB)
                            context.draw(
                                context.resolve(cutLabel),
                                at: CGPoint(x: cutRect.midX, y: waveTop + 9),
                                anchor: .center
                            )
                        }
                    }

                    for (start, end) in loopRanges where duration > 0 {
                        let x0 = secToX(start)
                        let x1 = secToX(end)
                        let spanW = max(3, x1 - x0)
                        let loopRect = CGRect(x: x0, y: waveTop, width: spanW, height: waveH)
                        context.fill(Path(loopRect), with: .color(Color.studioWellAccent.opacity(0.18)))
                        context.stroke(Path(loopRect.insetBy(dx: 0.5, dy: 0.5)), with: .color(.studioWellAccent), lineWidth: 1.5)
                    }

                    for (start, end, label) in fxRanges where duration > 0 {
                        let x0 = secToX(start)
                        let x1 = secToX(end)
                        let spanW = max(3, x1 - x0)
                        let fxRect = CGRect(x: x0, y: waveTop, width: spanW, height: waveH)
                        context.fill(Path(fxRect), with: .color(Color.studioWellFX.opacity(0.18)))
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop, width: spanW, height: 2)),
                            with: .color(Color.studioWellFX.opacity(0.9))
                        )
                        context.fill(
                            Path(CGRect(x: x0, y: waveTop + waveH - 2, width: spanW, height: 2)),
                            with: .color(Color.studioWellFX.opacity(0.9))
                        )
                        if spanW > 34 && h >= 52 && !label.isEmpty {
                            let fxText = Text(label.uppercased())
                                .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(Color.studioWellFX)
                            context.draw(
                                context.resolve(fxText),
                                at: CGPoint(x: x0 + 4, y: waveTop + waveH - 8),
                                anchor: .leading
                            )
                        }
                    }

                    // 7. Linha central
                    var centerLine = Path()
                    centerLine.move(to: CGPoint(x: 0, y: midY))
                    centerLine.addLine(to: CGPoint(x: w, y: midY))
                    context.stroke(centerLine, with: .color(.studioWellLine), lineWidth: 1)

                    // 8. Forma de onda RGB de 3 bandas (Low = coral/laranja, Mid = ciano/esmeralda, High = branco-gelo)
                    let playX = duration > 0 ? secToX(currentTime) : 0
                    if let waveform, !waveform.amp.isEmpty {
                        let bins = waveform.amp.count
                        let stepX = w / CGFloat(bins)
                        let barW = max(1.1, stepX * 0.78)
                        let maxHalf = waveH * 0.44

                        for i in 0..<bins {
                            let a = max(0, min(1, waveform.amp[i]))
                            let l = i < waveform.low.count ? max(0, waveform.low[i]) : a * 0.4
                            let m = i < waveform.mid.count ? max(0, waveform.mid[i]) : a * 0.4
                            let hi = i < waveform.high.count ? max(0, waveform.high[i]) : a * 0.2
                            let x = CGFloat(i) * stepX
                            let barH = max(1.2, CGFloat(a) * maxHalf)

                            let sum = l + m + hi + 1e-4
                            let wl = l / sum
                            let wm = m / sum
                            let wh = hi / sum

                            let r = min(1.0, (wl * 255.0 + wm * 34.0 + wh * 210.0) / 255.0)
                            let g = min(1.0, (wl * 110.0 + wm * 225.0 + wh * 225.0) / 255.0)
                            let b = min(1.0, (wl * 95.0 + wm * 238.0 + wh * 255.0) / 255.0)

                            let passed = duration > 0 && currentTime > 0 && x <= playX
                            let alpha = passed ? (0.62 + 0.38 * a) : (0.44 + 0.44 * a)

                            let barRect = CGRect(x: x, y: midY - barH, width: barW, height: barH * 2)
                            context.fill(
                                Path(barRect),
                                with: .color(Color(.sRGB, red: r, green: g, blue: b, opacity: alpha))
                            )

                            if hi > 0.35 {
                                let innerH = barH * CGFloat(min(0.55, hi * 0.6))
                                let coreRect = CGRect(x: x, y: midY - innerH, width: barW, height: innerH * 2)
                                context.fill(
                                    Path(coreRect),
                                    with: .color(Color(.sRGB, red: 0.94, green: 0.98, blue: 1.0, opacity: 0.22 + 0.35 * hi))
                                )
                            }
                        }
                    } else if duration > 0 {
                        // Sem waveform pré-calculado: barra de progresso limpa na base
                        context.fill(
                            Path(CGRect(x: 0, y: h - 3, width: w, height: 3)),
                            with: .color(.studioWellLine)
                        )
                        context.fill(
                            Path(CGRect(x: 0, y: h - 3, width: playX, height: 3)),
                            with: .color(.studioWellAccent)
                        )
                    }

                    // 9. Marcadores de Drop (principal + drops secundários)
                    var allDrops: [Int] = []
                    if let dropBeat { allDrops.append(dropBeat) }
                    for db in extraDropBeats where !allDrops.contains(db) {
                        allDrops.append(db)
                    }
                    for db in allDrops where duration > 0 {
                        let dx = secToX(beatToSec(Double(db)))
                        var dropLine = Path()
                        dropLine.move(to: CGPoint(x: dx, y: waveTop))
                        dropLine.addLine(to: CGPoint(x: dx, y: waveTop + waveH))
                        context.stroke(
                            dropLine,
                            with: .color(.studioWellWarn),
                            style: StrokeStyle(lineWidth: 1.5, dash: [4, 3])
                        )

                        if h >= 52 {
                            let badgeRect = CGRect(
                                x: min(w - 36, max(2, dx - 17)),
                                y: waveTop + waveH - 15,
                                width: 34,
                                height: 13
                            )
                            context.fill(Path(roundedRect: badgeRect, cornerRadius: 3), with: .color(.studioWellWarn))
                            let dropLabel = Text("DROP")
                                .font(.system(size: 8, weight: .bold, design: .monospaced))
                                .foregroundStyle(Color.studioWellWarnFG)
                            context.draw(
                                context.resolve(dropLabel),
                                at: CGPoint(x: badgeRect.midX, y: badgeRect.midY),
                                anchor: .center
                            )
                        }
                    }

                    // 10. Marcadores Cue In / Cue Out
                    if let cueInSec, duration > 0 {
                        let xIn = secToX(cueInSec)
                        var line = Path()
                        line.move(to: CGPoint(x: xIn, y: waveTop))
                        line.addLine(to: CGPoint(x: xIn, y: waveTop + waveH))
                        context.stroke(line, with: .color(.studioWellAccent), lineWidth: 2)

                        if h >= 52 {
                            let tagRect = CGRect(x: min(w - 50, max(2, xIn)), y: waveTop + 2, width: 48, height: 14)
                            context.fill(Path(roundedRect: tagRect, cornerRadius: 3), with: .color(.studioWellAccent))
                            let txt = Text("ENTRADA")
                                .font(.system(size: 8, weight: .bold))
                                .foregroundStyle(Color.studioWellAccentFG)
                            context.draw(context.resolve(txt), at: CGPoint(x: tagRect.midX, y: tagRect.midY), anchor: .center)
                        }
                    }

                    if let cueOutSec, duration > 0 {
                        let xOut = secToX(cueOutSec)
                        var line = Path()
                        line.move(to: CGPoint(x: xOut, y: waveTop))
                        line.addLine(to: CGPoint(x: xOut, y: waveTop + waveH))
                        context.stroke(line, with: .color(.studioWellDeckB), lineWidth: 2)

                        if h >= 52 {
                            let tagRect = CGRect(x: min(w - 40, max(2, xOut - 38)), y: waveTop + 2, width: 38, height: 14)
                            context.fill(Path(roundedRect: tagRect, cornerRadius: 3), with: .color(.studioWellDeckB))
                            let txt = Text("SAÍDA")
                                .font(.system(size: 8, weight: .bold))
                                .foregroundStyle(Color.studioWellDeckBFG)
                            context.draw(context.resolve(txt), at: CGPoint(x: tagRect.midX, y: tagRect.midY), anchor: .center)
                        }
                    }

                    // 11. Linha de hover
                    if let hoverRatio, duration > 0 {
                        let hx = hoverRatio * w
                        var hoverLine = Path()
                        hoverLine.move(to: CGPoint(x: hx, y: waveTop))
                        hoverLine.addLine(to: CGPoint(x: hx, y: waveTop + waveH))
                        context.stroke(hoverLine, with: .color(Color.studioWellFG.opacity(0.38)), lineWidth: 1)
                    }

                    // 12. Playhead ativo com contraste nítido (sem brilho difuso)
                    if duration > 0, currentTime >= 0, currentTime <= duration {
                        let px = secToX(currentTime)
                        var playLine = Path()
                        playLine.move(to: CGPoint(x: px, y: max(0, waveTop - 2)))
                        playLine.addLine(to: CGPoint(x: px, y: min(h, waveTop + waveH + 2)))
                        context.stroke(playLine, with: .color(Color.black.opacity(0.35)), lineWidth: 3.5)
                        context.stroke(playLine, with: .color(.studioWellFG), lineWidth: 1.75)

                        var cap = Path()
                        cap.move(to: CGPoint(x: px - 4.5, y: max(0, waveTop - 2)))
                        cap.addLine(to: CGPoint(x: px + 4.5, y: max(0, waveTop - 2)))
                        cap.addLine(to: CGPoint(x: px, y: max(4, waveTop + 4)))
                        cap.closeSubpath()
                        context.fill(cap, with: .color(.studioWellFG))
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.studioLine, lineWidth: 1)
                )

                if let hoverRatio, duration > 0, onSeek != nil {
                    let sec = Double(hoverRatio) * duration
                    Text(MusicMetadata.formatTimePrecise(sec))
                        .studioNumericFont(.caption2, weight: .semibold)
                        .foregroundStyle(Color.studioFG)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(Color.studioPanel.opacity(0.95))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(Color.studioLineStrong, lineWidth: 1)
                                )
                        )
                        .padding(5)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let loc):
                    hoverRatio = max(0, min(1, loc.x / width))
                case .ended:
                    hoverRatio = nil
                }
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        guard let onSeek, duration > 0 else { return }
                        let ratio = max(0, min(1, Double(gesture.location.x / width)))
                        hoverRatio = CGFloat(ratio)
                        onSeek(ratio * duration)
                    }
            )
        }
        .frame(height: height)
        .accessibilityLabel("Forma de onda")
    }
}

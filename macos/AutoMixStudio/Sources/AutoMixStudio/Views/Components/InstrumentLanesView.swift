import AutoMixCore
import SwiftUI

/// Trilhas de presença por instrumento (Voz, Bateria, Baixo, Outros), intensidade do ritmo e trechos
/// de tom, na mesma escala de tempo e largura da forma de onda logo acima (clique para ouvir dali).
///
/// Os dados vêm do Apple MusicUnderstanding (macOS 27); quem chama só mostra a view quando a análise
/// os traz. Cores neutras de propósito: cada trilha já tem nome, e o ciano fica para ação/seleção.
public struct InstrumentLanesView: View {
    private let lanes: InstrumentLanes
    private let paceIntensity: [Double]
    private let bpm: Double
    private let keySegments: [KeySegmentInfo]
    private let beats: [Double]
    private let duration: Double
    private let currentTime: Double
    private let onSeek: ((Double) -> Void)?

    private static let rowHeight: CGFloat = 18
    private static let rowGap: CGFloat = 3

    private struct Row {
        let label: String
        let values: [Double]
    }

    /// `paceIntensity` já normalizado em 0...1 (`TrackWaveformData.paceIntensity`).
    public init(
        lanes: InstrumentLanes,
        paceIntensity: [Double] = [],
        bpm: Double,
        keySegments: [KeySegmentInfo] = [],
        beats: [Double],
        duration: Double,
        currentTime: Double = 0,
        onSeek: ((Double) -> Void)? = nil
    ) {
        self.lanes = lanes
        self.paceIntensity = paceIntensity
        self.bpm = bpm
        self.keySegments = keySegments
        self.beats = beats
        self.duration = duration
        self.currentTime = currentTime
        self.onSeek = onSeek
    }

    private var rows: [Row] {
        var out: [Row] = [
            Row(label: "Voz", values: lanes.vocal),
            Row(label: "Bateria", values: lanes.drum),
            Row(label: "Baixo", values: lanes.bass),
            Row(label: "Outros", values: lanes.other),
        ].filter { !$0.values.isEmpty }
        if !paceIntensity.isEmpty {
            out.append(Row(label: "Ritmo", values: paceIntensity))
        }
        return out
    }

    private var totalHeight: CGFloat {
        let n = CGFloat(rows.count + (keySegments.isEmpty ? 0 : 1))
        return n * Self.rowHeight + max(0, n - 1) * Self.rowGap + 8
    }

    private var safeDuration: Double { max(0.1, duration) }

    private func beatStartSec(_ beat: Int) -> Double {
        guard !beats.isEmpty else { return Double(beat) * 60.0 / max(1, bpm) }
        if beat < beats.count { return beats[max(0, beat)] }
        let period = beats.count >= 2 ? beats[beats.count - 1] - beats[beats.count - 2] : 60.0 / max(1, bpm)
        return beats[beats.count - 1] + Double(beat - beats.count + 1) * period
    }

    /// Nome da trilha num fundo do tamanho do texto, semitransparente, para não esconder o início dos dados.
    private func drawLabel(_ text: String, in context: inout GraphicsContext, rowRect: CGRect) {
        let resolved = context.resolve(
            Text(text).font(.caption2.weight(.semibold)).foregroundColor(.studioWellMuted)
        )
        let size = resolved.measure(in: CGSize(width: 120, height: Self.rowHeight))
        let bg = CGRect(x: 2, y: rowRect.minY + 1, width: size.width + 8, height: rowRect.height - 2)
        context.fill(Path(roundedRect: bg, cornerRadius: 3), with: .color(Color.studioWell.opacity(0.6)))
        context.draw(resolved, at: CGPoint(x: 6, y: rowRect.midY), anchor: .leading)
    }

    public var body: some View {
        let rows = self.rows
        GeometryReader { geo in
            let width = max(1, geo.size.width)
            Canvas { context, size in
                let w = size.width
                guard w > 0 else { return }

                func secToX(_ sec: Double) -> CGFloat {
                    CGFloat(max(0, min(1, sec / safeDuration))) * w
                }

                context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

                var top: CGFloat = 4
                for row in rows {
                    let rowRect = CGRect(x: 0, y: top, width: w, height: Self.rowHeight)
                    context.fill(Path(rowRect), with: .color(Color.studioWellTrack.opacity(0.55)))

                    // Área em degraus: cada batida ocupa [t_i, t_{i+1}) com altura = presença
                    var area = Path()
                    let bottom = rowRect.maxY
                    area.move(to: CGPoint(x: secToX(beatStartSec(0)), y: bottom))
                    for (i, raw) in row.values.enumerated() {
                        let v = raw.isFinite ? max(0, min(1, raw)) : 0
                        let y = bottom - CGFloat(v) * (Self.rowHeight - 2)
                        area.addLine(to: CGPoint(x: secToX(beatStartSec(i)), y: y))
                        area.addLine(to: CGPoint(x: secToX(beatStartSec(i + 1)), y: y))
                    }
                    area.addLine(to: CGPoint(x: secToX(beatStartSec(row.values.count)), y: bottom))
                    area.closeSubpath()
                    context.fill(area, with: .color(Color.studioWellFG.opacity(row.label == "Ritmo" ? 0.30 : 0.42)))

                    drawLabel(row.label, in: &context, rowRect: rowRect)
                    top += Self.rowHeight + Self.rowGap
                }

                // Trechos de tom: blocos com o Camelot e linhas nas mudanças, atravessando as trilhas
                if !keySegments.isEmpty {
                    let keyRect = CGRect(x: 0, y: top, width: w, height: Self.rowHeight)
                    context.fill(Path(keyRect), with: .color(Color.studioWellTrack.opacity(0.55)))
                    for (idx, seg) in keySegments.enumerated() {
                        let x0 = secToX(beatStartSec(seg.startBeat))
                        let x1 = secToX(beatStartSec(seg.endBeat))
                        let block = CGRect(x: x0, y: top + 1, width: max(1, x1 - x0), height: Self.rowHeight - 2)
                        context.fill(
                            Path(roundedRect: block, cornerRadius: 3),
                            with: .color(Color.studioWellFG.opacity(idx.isMultiple(of: 2) ? 0.10 : 0.18))
                        )
                        if block.width >= 26 {
                            let txt = Text(seg.key)
                                .font(.caption2.weight(.semibold).monospacedDigit())
                                .foregroundColor(.studioWellFG)
                            context.draw(txt, at: CGPoint(x: block.midX, y: block.midY), anchor: .center)
                        }
                        if idx > 0 {
                            var line = Path()
                            line.move(to: CGPoint(x: x0, y: 2))
                            line.addLine(to: CGPoint(x: x0, y: keyRect.maxY))
                            context.stroke(
                                line,
                                with: .color(Color.studioWellFG.opacity(0.45)),
                                style: StrokeStyle(lineWidth: 1, dash: [3, 3])
                            )
                        }
                    }
                    drawLabel("Tom", in: &context, rowRect: keyRect)
                }

                if duration > 0, currentTime > 0, currentTime <= duration {
                    var play = Path()
                    let px = secToX(currentTime)
                    play.move(to: CGPoint(x: px, y: 0))
                    play.addLine(to: CGPoint(x: px, y: size.height))
                    context.stroke(play, with: .color(.studioWellFG), lineWidth: 1.5)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(Color.studioLine, lineWidth: 1)
            )
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        guard let onSeek, duration > 0 else { return }
                        onSeek(max(0, min(1, Double(gesture.location.x / width))) * duration)
                    }
            )
        }
        .frame(height: totalHeight)
        .help(
            "Quanto cada instrumento aparece ao longo da música (Apple MusicUnderstanding). "
                + "Ritmo: intensidade rítmica, que não depende do volume. Tom: trechos em que a música muda de tonalidade."
        )
        .accessibilityElement()
        .accessibilityLabel("Instrumentos, ritmo e tom")
    }
}

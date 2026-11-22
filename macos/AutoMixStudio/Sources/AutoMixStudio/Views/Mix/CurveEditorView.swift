import AutoMixCore
import SwiftUI

public struct CurveEditorView: View {
    public let store: StudioStore
    public let transition: PlanTransition
    public let index: Int
    public let playheadU: Double?

    @State private var draft: AutomationCurves
    @State private var activeKey: CurveKey = .eqALow
    @State private var visibleKeys: Set<CurveKey> = Set(CurveDefinition.all.filter(\.defaultOn).map(\.key))
    @State private var isDirty = false
    @State private var isSaving = false
    @State private var lastDragIndex: Int?
    @State private var lastDragValue: Double?

    public init(
        store: StudioStore,
        transition: PlanTransition,
        index: Int,
        playheadU: Double? = nil
    ) {
        self.store = store
        self.transition = transition
        self.index = index
        self.playheadU = playheadU
        self._draft = State(initialValue: Self.normalizedCurves(transition.curves))
    }

    private enum CurveKey: String, CaseIterable, Identifiable {
        case gainA = "gain_a"
        case gainB = "gain_b"
        case eqALow = "eq_a_low"
        case eqBLow = "eq_b_low"
        case eqAMid = "eq_a_mid"
        case eqBMid = "eq_b_mid"
        case eqAHigh = "eq_a_high"
        case eqBHigh = "eq_b_high"
        case filterAKnob = "filter_a_knob"
        case filterBKnob = "filter_b_knob"
        case fxAWet = "fx_a_wet"
        case fxBWet = "fx_b_wet"

        var id: String { rawValue }
    }

    private struct CurveDefinition: Identifiable {
        let key: CurveKey
        let label: String
        let hint: String
        let colorHex: String
        let dashed: Bool
        let bipolar: Bool
        let defaultOn: Bool

        var id: String { key.rawValue }
        var color: Color { Color(hex: colorHex) }

        static let all: [CurveDefinition] = [
            CurveDefinition(key: .gainA, label: "Volume A", hint: "Fader da música que sai", colorHex: "#22D3EE", dashed: false, bipolar: false, defaultOn: true),
            CurveDefinition(key: .gainB, label: "Volume B", hint: "Fader da música que entra", colorHex: "#FB7185", dashed: false, bipolar: false, defaultOn: true),
            CurveDefinition(key: .eqALow, label: "Graves A", hint: "EQ de graves da música que sai", colorHex: "#34D399", dashed: true, bipolar: false, defaultOn: true),
            CurveDefinition(key: .eqBLow, label: "Graves B", hint: "EQ de graves da música que entra", colorHex: "#A78BFA", dashed: true, bipolar: false, defaultOn: true),
            CurveDefinition(key: .eqAMid, label: "Médios A", hint: "EQ de médios da música que sai", colorHex: "#7DD3FC", dashed: false, bipolar: false, defaultOn: false),
            CurveDefinition(key: .eqBMid, label: "Médios B", hint: "EQ de médios da música que entra", colorHex: "#FDA4AF", dashed: false, bipolar: false, defaultOn: false),
            CurveDefinition(key: .eqAHigh, label: "Agudos A", hint: "EQ de agudos da música que sai", colorHex: "#BAE6FD", dashed: false, bipolar: false, defaultOn: false),
            CurveDefinition(key: .eqBHigh, label: "Agudos B", hint: "EQ de agudos da música que entra", colorHex: "#FED7AA", dashed: false, bipolar: false, defaultOn: false),
            CurveDefinition(key: .filterAKnob, label: "Filtro A", hint: "Filtro da música que sai (abaixo de 0 = passa-baixa)", colorHex: "#FBBF24", dashed: false, bipolar: true, defaultOn: true),
            CurveDefinition(key: .filterBKnob, label: "Filtro B", hint: "Filtro da música que entra (abaixo de 0 = passa-baixa)", colorHex: "#F97316", dashed: false, bipolar: true, defaultOn: true),
            CurveDefinition(key: .fxAWet, label: "FX A Wet", hint: "Quantidade de efeito na música que sai", colorHex: "#C084FC", dashed: true, bipolar: false, defaultOn: false),
            CurveDefinition(key: .fxBWet, label: "FX B Wet", hint: "Quantidade de efeito na música que entra", colorHex: "#F472B6", dashed: true, bipolar: false, defaultOn: false),
        ]
    }

    private static let yMin: Double = -1.0
    private static let yMax: Double = 1.25
    private static let plotPadding = EdgeInsets(top: 14, leading: 38, bottom: 24, trailing: 12)

    private var activeDefinition: CurveDefinition {
        CurveDefinition.all.first { $0.key == activeKey } ?? CurveDefinition.all[0]
    }

    private var syncToken: String {
        "\(transition.fromId)-\(transition.toId)-\(transition.beats)-\(transition.curves.hashValue)"
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("A = música que sai · B = música que entra. Selecione uma curva e esculpa no gráfico.")
                        .font(.system(size: 12))
                        .foregroundStyle(Color.studioSubtle)
                    if isDirty {
                        Text("Alterações não aplicadas nas curvas")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(Color.studioWarn)
                    }
                }

                Spacer()

                HStack(spacing: 6) {
                    Text("Modelo:")
                        .font(.system(size: 11))
                        .foregroundStyle(Color.studioSubtle)

                    Button("Equal Power") {
                        Task { await applyTemplate(.equal_power) }
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                    .disabled(isSaving || store.isBusy)

                    Button("Bass Swap") {
                        Task { await applyTemplate(.bass_swap) }
                    }
                    .buttonStyle(StudioButtonStyle(variant: .secondary, size: .sm))
                    .disabled(isSaving || store.isBusy)
                }
            }

            // Seletor de curva ativa e visibilidade
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 116), spacing: 6)], alignment: .leading, spacing: 6) {
                ForEach(CurveDefinition.all) { def in
                    let isEditing = activeKey == def.key
                    let isShown = visibleKeys.contains(def.key) || isEditing

                    HStack(spacing: 0) {
                        Button {
                            activeKey = def.key
                            visibleKeys.insert(def.key)
                        } label: {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(def.color)
                                    .frame(width: 7, height: 7)
                                Text(def.label)
                                    .font(.system(size: 11.5, weight: isEditing ? .semibold : .medium))
                                    .foregroundStyle(isEditing ? Color.studioFG : (isShown ? Color.studioMuted : Color.studioSubtle))
                                    .lineLimit(1)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help(def.hint)

                        if !isEditing {
                            Divider()
                                .frame(height: 16)
                                .background(Color.studioLine)

                            Button {
                                if visibleKeys.contains(def.key) {
                                    visibleKeys.remove(def.key)
                                } else {
                                    visibleKeys.insert(def.key)
                                }
                            } label: {
                                Image(systemName: isShown ? "eye.fill" : "eye.slash")
                                    .font(.system(size: 10))
                                    .foregroundStyle(isShown ? def.color : Color.studioSubtle)
                                    .frame(width: 24, height: 24)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(isShown ? "Ocultar \(def.label)" : "Mostrar \(def.label)")
                        }
                    }
                    .background(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(isEditing ? Color.studioHover : Color.studioWell.opacity(0.85))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .strokeBorder(isEditing ? def.color.opacity(0.65) : Color.studioLine, lineWidth: 1)
                    )
                    .opacity(isShown ? 1.0 : 0.55)
                }
            }

            // Canvas interativo multi-curvas
            GeometryReader { geo in
                Canvas { context, size in
                    drawCurves(in: &context, size: size)
                }
                .background(Color.studioWell)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(Color.studioLine, lineWidth: 1)
                )
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { gesture in
                            paint(at: gesture.location, in: geo.size)
                        }
                        .onEnded { _ in
                            lastDragIndex = nil
                            lastDragValue = nil
                        }
                )
            }
            .frame(height: 240)

            HStack {
                Text("Editando: \(activeDefinition.label) (\(activeDefinition.bipolar ? "-1.0 a +1.0" : "0.0 a 1.2")) · eixo horizontal em batidas")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.studioSubtle)

                Spacer()

                if isDirty {
                    Button("Descartar") {
                        draft = Self.normalizedCurves(transition.curves)
                        isDirty = false
                    }
                    .buttonStyle(StudioButtonStyle(variant: .ghost, size: .sm))
                    .disabled(isSaving)
                }

                Button {
                    Task { await commitCurves() }
                } label: {
                    HStack(spacing: 6) {
                        if isSaving {
                            ProgressView()
                                .controlSize(.small)
                        }
                        Text(isSaving ? "Aplicando…" : "Aplicar Curvas")
                    }
                }
                .buttonStyle(StudioButtonStyle(variant: isDirty ? .primary : .secondary, size: .sm))
                .disabled(isSaving || store.isBusy)
            }
        }
        .onChange(of: syncToken) { _, _ in
            draft = Self.normalizedCurves(transition.curves)
            isDirty = false
            lastDragIndex = nil
            lastDragValue = nil
        }
    }

    // MARK: - Desenho no Canvas

    private func drawCurves(in context: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        let plotW = max(1, w - Self.plotPadding.leading - Self.plotPadding.trailing)
        let plotH = max(1, h - Self.plotPadding.top - Self.plotPadding.bottom)

        func uToX(_ u: Double) -> CGFloat {
            Self.plotPadding.leading + CGFloat(max(0, min(1, u))) * plotW
        }

        func valToY(_ v: Double) -> CGFloat {
            let norm = (Self.yMax - v) / (Self.yMax - Self.yMin)
            return Self.plotPadding.top + CGFloat(norm) * plotH
        }

        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.studioWell))

        // Linhas horizontais de referência
        for tv in [1.0, 0.5, 0.0, -0.5, -1.0] {
            let y = valToY(tv)
            var grid = Path()
            grid.move(to: CGPoint(x: Self.plotPadding.leading, y: y))
            grid.addLine(to: CGPoint(x: Self.plotPadding.leading + plotW, y: y))
            context.stroke(
                grid,
                with: .color(Color.white.opacity(tv == 0.0 ? 0.16 : 0.05)),
                lineWidth: 1
            )

            let label = Text(String(format: "%.1f", tv))
                .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                .foregroundStyle(Color.studioSubtle)
            context.draw(
                context.resolve(label),
                at: CGPoint(x: Self.plotPadding.leading - 6, y: y),
                anchor: .trailing
            )
        }

        // Grade de batidas e compassos
        let nBeats = max(1, transition.beats)
        let step = nBeats <= 12 ? 1 : (nBeats <= 24 ? 2 : 4)
        for b in stride(from: 0, through: nBeats, by: step) {
            let x = uToX(Double(b) / Double(nBeats))
            let isBar = b % 4 == 0
            var beatLine = Path()
            beatLine.move(to: CGPoint(x: x, y: Self.plotPadding.top))
            beatLine.addLine(to: CGPoint(x: x, y: Self.plotPadding.top + plotH))
            context.stroke(
                beatLine,
                with: .color(Color.white.opacity(isBar ? 0.11 : 0.04)),
                lineWidth: 1
            )
            if isBar {
                let beatLabel = Text("\(b)")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(Color.studioSubtle)
                context.draw(
                    context.resolve(beatLabel),
                    at: CGPoint(x: x, y: h - 10),
                    anchor: .center
                )
            }
        }

        let uArr = draft.u
        guard uArr.count >= 2 else { return }

        // Curvas inativas primeiro, curva ativa por cima
        let orderedDefs = CurveDefinition.all.filter { $0.key != activeKey } + [activeDefinition]
        for def in orderedDefs {
            let isEditing = def.key == activeKey
            guard visibleKeys.contains(def.key) || isEditing else { continue }
            let values = curveArray(for: def.key, in: draft)
            guard values.count == uArr.count else { continue }

            var path = Path()
            for i in 0..<uArr.count {
                let pt = CGPoint(x: uToX(uArr[i]), y: valToY(values[i]))
                if i == 0 {
                    path.move(to: pt)
                } else {
                    path.addLine(to: pt)
                }
            }

            let strokeStyle = StrokeStyle(
                lineWidth: isEditing ? 2.6 : 1.5,
                lineCap: .round,
                lineJoin: .round,
                dash: def.dashed ? [6, 4] : []
            )
            context.stroke(
                path,
                with: .color(def.color.opacity(isEditing ? 1.0 : 0.62)),
                style: strokeStyle
            )

            if isEditing {
                for i in stride(from: 0, to: uArr.count, by: 2) {
                    let pt = CGPoint(x: uToX(uArr[i]), y: valToY(values[i]))
                    let dotRect = CGRect(x: pt.x - 3.2, y: pt.y - 3.2, width: 6.4, height: 6.4)
                    context.fill(Path(ellipseIn: dotRect), with: .color(.studioBase))
                    context.stroke(Path(ellipseIn: dotRect), with: .color(def.color), lineWidth: 1.6)
                }
            }
        }

        // Playhead durante audição da transição
        if let playheadU, playheadU >= 0, playheadU <= 1 {
            let px = uToX(playheadU)
            var line = Path()
            line.move(to: CGPoint(x: px, y: Self.plotPadding.top))
            line.addLine(to: CGPoint(x: px, y: Self.plotPadding.top + plotH))
            context.stroke(line, with: .color(.white), lineWidth: 1.5)
        }
    }

    // MARK: - Escultura por Drag

    private func paint(at location: CGPoint, in size: CGSize) {
        let plotW = max(1, size.width - Self.plotPadding.leading - Self.plotPadding.trailing)
        let plotH = max(1, size.height - Self.plotPadding.top - Self.plotPadding.bottom)
        let uNorm = max(0.0, min(1.0, Double((location.x - Self.plotPadding.leading) / plotW)))
        let yNorm = max(0.0, min(1.0, Double((location.y - Self.plotPadding.top) / plotH)))

        let rawVal = Self.yMax - yNorm * (Self.yMax - Self.yMin)
        let minClamp = activeDefinition.bipolar ? -1.0 : 0.0
        let maxClamp = activeDefinition.bipolar ? 1.0 : 1.2
        let clamped = max(minClamp, min(maxClamp, rawVal))
        let val = (clamped * 1000.0).rounded() / 1000.0

        var nextDraft = Self.normalizedCurves(draft)
        let n = nextDraft.u.count
        let idx = max(0, min(n - 1, Int((uNorm * Double(n - 1)).rounded())))
        var values = curveArray(for: activeKey, in: nextDraft)

        if let prevIdx = lastDragIndex, let prevVal = lastDragValue, prevIdx != idx {
            let lo = min(prevIdx, idx)
            let hi = max(prevIdx, idx)
            for k in lo...hi {
                let t = Double(k - prevIdx) / Double(idx - prevIdx)
                let interp = prevVal + (val - prevVal) * t
                values[k] = (interp * 1000.0).rounded() / 1000.0
            }
        } else {
            values[idx] = val
        }

        setCurveArray(values, for: activeKey, in: &nextDraft)
        draft = nextDraft
        isDirty = true
        lastDragIndex = idx
        lastDragValue = val
    }

    // MARK: - Persistência e Helpers

    private func commitCurves() async {
        isSaving = true
        defer { isSaving = false }
        await store.updateTransition(index, patch: UpdateTransitionPatch(curves: draft))
        isDirty = false
    }

    private func applyTemplate(_ template: TransitionTemplate) async {
        isSaving = true
        defer { isSaving = false }
        await store.updateTransition(index, patch: UpdateTransitionPatch(template: template))
        isDirty = false
    }

    private static func normalizedCurves(_ raw: AutomationCurves) -> AutomationCurves {
        var c = raw
        let targetCount = max(2, c.u.count > 1 ? c.u.count : 33)
        if c.u.count != targetCount {
            c.u = (0..<targetCount).map { Double($0) / Double(targetCount - 1) }
        }
        func pad(_ arr: [Double], fill: Double) -> [Double] {
            if arr.count == targetCount { return arr }
            if arr.isEmpty { return Array(repeating: fill, count: targetCount) }
            var res = Array(arr.prefix(targetCount))
            while res.count < targetCount { res.append(res.last ?? fill) }
            return res
        }
        c.gainA = pad(c.gainA, fill: 1.0)
        c.gainB = pad(c.gainB, fill: 0.0)
        c.eqALow = pad(c.eqALow, fill: 1.0)
        c.eqAMid = pad(c.eqAMid, fill: 1.0)
        c.eqAHigh = pad(c.eqAHigh, fill: 1.0)
        c.eqBLow = pad(c.eqBLow, fill: 1.0)
        c.eqBMid = pad(c.eqBMid, fill: 1.0)
        c.eqBHigh = pad(c.eqBHigh, fill: 1.0)
        c.filterAKnob = pad(c.filterAKnob, fill: 0.0)
        c.filterBKnob = pad(c.filterBKnob, fill: 0.0)
        c.fxAWet = pad(c.fxAWet, fill: 0.0)
        c.fxBWet = pad(c.fxBWet, fill: 0.0)
        return c
    }

    private func curveArray(for key: CurveKey, in curves: AutomationCurves) -> [Double] {
        switch key {
        case .gainA: return curves.gainA
        case .gainB: return curves.gainB
        case .eqALow: return curves.eqALow
        case .eqBLow: return curves.eqBLow
        case .eqAMid: return curves.eqAMid
        case .eqBMid: return curves.eqBMid
        case .eqAHigh: return curves.eqAHigh
        case .eqBHigh: return curves.eqBHigh
        case .filterAKnob: return curves.filterAKnob
        case .filterBKnob: return curves.filterBKnob
        case .fxAWet: return curves.fxAWet
        case .fxBWet: return curves.fxBWet
        }
    }

    private func setCurveArray(_ values: [Double], for key: CurveKey, in curves: inout AutomationCurves) {
        switch key {
        case .gainA: curves.gainA = values
        case .gainB: curves.gainB = values
        case .eqALow: curves.eqALow = values
        case .eqBLow: curves.eqBLow = values
        case .eqAMid: curves.eqAMid = values
        case .eqBMid: curves.eqBMid = values
        case .eqAHigh: curves.eqAHigh = values
        case .eqBHigh: curves.eqBHigh = values
        case .filterAKnob: curves.filterAKnob = values
        case .filterBKnob: curves.filterBKnob = values
        case .fxAWet: curves.fxAWet = values
        case .fxBWet: curves.fxBWet = values
        }
    }
}

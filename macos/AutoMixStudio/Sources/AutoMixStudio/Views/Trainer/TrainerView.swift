import AutoMixCore
import Charts
import SwiftUI

/// Gerenciador de modelo de política de transição (`TransitionPolicyNet`):
/// configuração de treino, seleção de subconjunto de faixas, gráfico Swift Charts ao vivo,
/// relatório de validação com IC Clopper-Pearson 95%, matriz de confusão, placar às cegas e modelos salvos.
public struct TrainerView: View {
    public let store: StudioStore

    @State private var outputName: String = "automix_policy.pt"
    @State private var epochs: Double = 24
    @State private var nPairs: Double = 192
    @State private var batchSize: Int = 32
    @State private var lr: Double = 0.002
    @State private var device: String = "auto"
    @State private var useReviewed: Bool = true
    @State private var includeForced: Bool = false
    @State private var showAdvanced: Bool = false
    @State private var showTrackSubset: Bool = false
    @State private var useCustomSubset: Bool = false
    @State private var selectedTrackIds: Set<String> = []

    public init(store: StudioStore) {
        self.store = store
    }

    private var deviceDefault: String {
        store.health?.device ?? "cpu"
    }

    private var trainProgress: Double {
        store.activeJob?.progress ?? 0
    }

    private var trainMessage: String {
        store.activeJob?.message ?? ""
    }

    private var effectiveTrackIdsForTrain: [String]? {
        guard useCustomSubset else { return nil }
        return store.tracks.map(\.trackId).filter { selectedTrackIds.contains($0) }
    }

    private var selectedTrackCount: Int {
        useCustomSubset ? selectedTrackIds.count : store.tracks.count
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                summaryHeader

                HStack(alignment: .top, spacing: 20) {
                    configPanel
                        .frame(width: 370)

                    VStack(spacing: 18) {
                        evolutionChartPanel

                        if let report = store.lastTrain, !store.isTraining {
                            lastTrainReportPanel(report)
                        }

                        listeningScoreboardPanel
                        modelsManagerPanel
                    }
                    .frame(maxWidth: .infinity)
                }
            }
            .padding(24)
            .frame(maxWidth: 1180)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .studioScrollEdgeEffect()
        .background(Color.studioBase)
        .onAppear {
            syncSelectedTracks()
        }
        .onChange(of: store.tracks.map(\.trackId)) { _, _ in
            syncSelectedTracks()
        }
    }

    // MARK: - Cabeçalho Compacto

    private var summaryHeader: some View {
        Text("Opcional. O AutoMix já funciona sem treino. Treinar ensina o modelo a escolher transições a partir das suas músicas, e o modelo treinado pode ser usado ao criar o mix.")
            .font(.subheadline)
            .foregroundStyle(Color.studioMuted)
            .frame(maxWidth: 760, alignment: .leading)
    }

    // MARK: - Painel Esquerdo: Configuração de Treino

    private var configPanel: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Configuração do treino")
                .font(.headline)
                .foregroundStyle(Color.studioFG)

            VStack(alignment: .leading, spacing: 6) {
                fieldLabel("Rodadas de treino", value: "\(Int(epochs.rounded()))")
                Slider(value: $epochs, in: 6...80, step: 2)
            }

            VStack(alignment: .leading, spacing: 6) {
                fieldLabel("Exemplos de transição", value: "\(Int(nPairs.rounded()))")
                Slider(value: $nPairs, in: 64...512, step: 32)
                Text("Mais exemplos e rodadas = melhor resultado, treino mais demorado.")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
            }

            trainingDataSummaryBox

            Divider()

            // Seleção opcional de músicas
            DisclosureGroup(isExpanded: $showTrackSubset) {
                VStack(alignment: .leading, spacing: 10) {
                    Toggle("Usar subconjunto específico de músicas", isOn: $useCustomSubset)
                        .toggleStyle(.switch)
                        .font(.subheadline)

                    if useCustomSubset {
                        HStack(spacing: 8) {
                            Button("Todas") {
                                selectedTrackIds = Set(store.tracks.map(\.trackId))
                            }
                            .buttonStyle(.borderless)
                            .controlSize(.small)

                            Button("Nenhuma") {
                                selectedTrackIds = []
                            }
                            .buttonStyle(.borderless)
                            .controlSize(.small)

                            Spacer()

                            Text("\(selectedTrackIds.count)/\(store.tracks.count)")
                                .studioNumericFont(.caption)
                                .foregroundStyle(Color.studioMuted)
                        }

                        ScrollView {
                            VStack(alignment: .leading, spacing: 4) {
                                ForEach(store.tracks) { track in
                                    let checked = selectedTrackIds.contains(track.trackId)
                                    Button {
                                        if checked {
                                            selectedTrackIds.remove(track.trackId)
                                        } else {
                                            selectedTrackIds.insert(track.trackId)
                                        }
                                    } label: {
                                        HStack(spacing: 8) {
                                            Image(systemName: checked ? "checkmark.square.fill" : "square")
                                                .foregroundStyle(checked ? Color.studioAccent : Color.studioSubtle)
                                            Text(track.name)
                                                .font(.callout)
                                                .foregroundStyle(Color.studioFG)
                                                .lineLimit(1)
                                            Spacer()
                                            Text(track.key)
                                                .studioNumericFont(.caption2)
                                                .foregroundStyle(Color.studioMuted)
                                        }
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .padding(.vertical, 2)
                                }
                            }
                        }
                        .frame(maxHeight: 140)
                    }
                }
                .padding(.top, 8)
            } label: {
                HStack {
                    Text("Músicas do treino")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(Color.studioFG)
                    Spacer()
                    Text(useCustomSubset ? "\(selectedTrackIds.count) selecionadas" : "Todas (\(store.tracks.count))")
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }
            }

            Divider()

            DisclosureGroup(isExpanded: $showAdvanced) {
                VStack(alignment: .leading, spacing: 14) {
                    Toggle(isOn: $useReviewed) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Aprender com as revisões da IA")
                                .font(.subheadline)
                                .foregroundStyle(Color.studioFG)
                            Text("As transições aprovadas nas revisões contam mais que os exemplos sorteados.")
                                .font(.caption)
                                .foregroundStyle(Color.studioSubtle)
                        }
                    }
                    .toggleStyle(.switch)

                    Toggle(isOn: $includeForced) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Incluir trocas que só seguiram a conferência")
                                .font(.subheadline)
                                .foregroundStyle(Color.studioFG)
                            Text("Quando a conferência aponta um problema, a IA segue uma regra pronta. Essas trocas repetem a regra, por isso ficam de fora por padrão.")
                                .font(.caption)
                                .foregroundStyle(Color.studioSubtle)
                        }
                    }
                    .toggleStyle(.switch)
                    .disabled(!useReviewed)

                    VStack(alignment: .leading, spacing: 5) {
                        fieldLabel("Nome do arquivo", value: nil)
                        TextField("automix_policy.pt", text: $outputName)
                            .textFieldStyle(.roundedBorder)
                            .studioNumericFont(.callout)
                    }

                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Tamanho do lote")
                                .font(.subheadline)
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Picker("Lote", selection: $batchSize) {
                                Text("16").tag(16)
                                Text("32").tag(32)
                                Text("64").tag(64)
                            }
                            .labelsHidden()
                            .frame(width: 110)
                        }

                        HStack {
                            Text("Taxa de aprendizado")
                                .font(.subheadline)
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Picker("Taxa", selection: $lr) {
                                Text("1e-3").tag(0.001)
                                Text("2e-3").tag(0.002)
                                Text("5e-3").tag(0.005)
                            }
                            .labelsHidden()
                            .frame(width: 110)
                        }

                        HStack {
                            Text("Processador")
                                .font(.subheadline)
                                .foregroundStyle(Color.studioMuted)
                            Spacer()
                            Picker("Processador", selection: $device) {
                                Text("Auto (\(deviceDefault.uppercased()))").tag("auto")
                                Text("GPU Apple (MPS)").tag("mps")
                                Text("CPU").tag("cpu")
                            }
                            .labelsHidden()
                            .frame(width: 150)
                        }
                    }
                }
                .padding(.top, 10)
            } label: {
                Text("Avançado")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioFG)
            }

            Divider()

            // Botão iniciar treino + barra de progresso
            VStack(spacing: 8) {
                Button {
                    Task { await startTraining() }
                } label: {
                    HStack(spacing: 6) {
                        if store.isTraining {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "play.fill")
                        }
                        Text(
                            store.isTraining
                                ? "Treinando… \(Int((trainProgress * 100).rounded()))%"
                                : "Treinar Modelo"
                        )
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(store.isTraining || selectedTrackCount == 0 || outputName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                if store.isTraining {
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView(value: trainProgress)
                        HStack {
                            Text(trainMessage)
                                .font(.caption)
                                .foregroundStyle(Color.studioMuted)
                                .lineLimit(2)
                            Spacer()
                            Button("Cancelar") {
                                Task { await store.cancelActiveJob() }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .tint(Color.studioBad)
                        }
                    }
                } else if store.tracks.isEmpty {
                    Text("Adicione músicas primeiro.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                        .frame(maxWidth: .infinity, alignment: .center)
                } else if useCustomSubset && selectedTrackIds.isEmpty {
                    Text("Selecione pelo menos 1 música para treinar.")
                        .font(.caption)
                        .foregroundStyle(Color.studioWarn)
                        .frame(maxWidth: .infinity, alignment: .center)
                } else {
                    Text("\(selectedTrackCount) \(selectedTrackCount == 1 ? "música selecionada" : "músicas selecionadas")")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                        .frame(maxWidth: .infinity, alignment: .center)
                }
            }
        }
        .padding(20)
        .studioPanel()
    }

    private var trainingDataSummaryBox: some View {
        let td = store.trainingData
        let reviewed = td.reviewedTransitions
        let forced = td.flagForced ?? 0
        let free = td.freeChanges ?? 0
        let unknown = td.unknownOrigin ?? 0

        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Revisões da IA")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioFG)
                Spacer()
                if reviewed > 0 {
                    BadgePill("\(reviewed) aprovadas", color: .studioFX)
                }
            }

            if reviewed == 0 {
                Text("Quando a IA revisa um mix, as transições aprovadas viram exemplos para o modelo. Nenhuma ainda.")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
            } else if useReviewed {
                Text(
                    "\(plural(reviewed, "transição aprovada guardada", "transições aprovadas guardadas"))"
                    + (td.styleChanged > 0 ? ", \(td.styleChanged) com o estilo trocado pela IA." : ".")
                    + (forced > 0
                        ? (includeForced
                            ? " As \(forced) trocas que só seguiram uma regra da conferência entram também."
                            : " \(plural(forced, "troca que só seguiu", "trocas que só seguiram")) uma regra da conferência \(forced == 1 ? "fica" : "ficam") de fora (veja Avançado).")
                        : "")
                )
                .font(.caption)
                .foregroundStyle(Color.studioMuted)

                TrainerTagFlowLayout(spacing: 6) {
                    BadgePill("\(reviewed) revisadas", color: .studioFX)
                    BadgePill("\(td.styleChanged) estilo trocado", color: .studioAccent)
                    BadgePill("\(free) livres", color: .studioOK)
                    BadgePill("\(forced) por regra", color: includeForced ? .studioWarn : .studioSubtle)
                    if unknown > 0 {
                        BadgePill("\(unknown) origem anterior", color: .studioSubtle)
                    }
                }
                .padding(.top, 2)
            } else {
                Text("\(plural(reviewed, "transição guardada", "transições guardadas")), fora deste treino (veja Avançado).")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)

                TrainerTagFlowLayout(spacing: 6) {
                    BadgePill("\(reviewed) revisadas", color: .studioSubtle)
                    BadgePill("\(td.styleChanged) estilo trocado", color: .studioSubtle)
                    BadgePill("\(free) livres", color: .studioSubtle)
                    BadgePill("\(forced) por regra", color: .studioSubtle)
                    BadgePill("\(unknown) sem origem", color: .studioSubtle)
                }
                .padding(.top, 2)
            }
        }
        .padding(12)
        .studioCard(cornerRadius: 10)
    }

    // MARK: - Gráfico de Evolução (Swift Charts)

    private var evolutionChartPanel: some View {
        let history = store.trainHistory
        let bestEpoch = !store.isTraining ? store.lastTrain?.bestEpoch : nil
        let selectedIdx: Int = {
            if let bestEpoch, bestEpoch >= 1, bestEpoch <= history.count {
                return bestEpoch - 1
            }
            return history.count - 1
        }()
        let latest = (selectedIdx >= 0 && selectedIdx < history.count) ? history[selectedIdx] : nil

        return VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .center, spacing: 12) {
                Text("Evolução do treino")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                Spacer()

                HStack(spacing: 14) {
                    HStack(spacing: 5) {
                        RoundedRectangle(cornerRadius: 1).fill(Color.studioFX).frame(width: 12, height: 2.5)
                        Text("Erro (menor é melhor)")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                        if let latest {
                            Text(String(format: "%.3f", latest.loss))
                                .studioNumericFont(.caption, weight: .semibold)
                                .foregroundStyle(Color.studioFG)
                        }
                    }

                    HStack(spacing: 5) {
                        RoundedRectangle(cornerRadius: 1).fill(Color.studioOK).frame(width: 12, height: 2.5)
                        Text("Acerto de estilo")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)
                        if let latest {
                            Text(String(format: "%.0f%%", latest.accuracy))
                                .studioNumericFont(.caption, weight: .semibold)
                                .foregroundStyle(Color.studioFG)
                        }
                    }
                }
            }

            if history.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "brain.head.profile")
                        .font(.title2)
                        .foregroundStyle(Color.studioSubtle)
                    Text("O gráfico aparece aqui durante o treino.")
                        .font(.subheadline)
                        .foregroundStyle(Color.studioMuted)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 200)
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
                        .foregroundStyle(Color.studioLine)
                )
            } else {
                trainingChart(history: history, bestEpoch: bestEpoch)
                    .frame(height: 205)
            }
        }
        .padding(20)
        .studioPanel()
    }

    private func trainingChart(history: [TrainEpochPoint], bestEpoch: Int?) -> some View {
        let maxLoss = max(0.5, history.map(\.loss).max() ?? 0.5)
        let minLoss = min(maxLoss * 0.6, history.map(\.loss).min() ?? 0.0)
        let lossSpan = max(0.05, maxLoss - minLoss)
        let maxEpoch = max(2, history.map(\.epoch).max() ?? history.count)

        return Chart {
            ForEach(history) { pt in
                let normLoss = ((pt.loss - minLoss) / lossSpan) * 100.0
                LineMark(
                    x: .value("Época", pt.epoch),
                    y: .value("Valor", normLoss),
                    series: .value("Série", "Erro")
                )
                .foregroundStyle(Color.studioFX)
                .lineStyle(StrokeStyle(lineWidth: 2.2))

                LineMark(
                    x: .value("Época", pt.epoch),
                    y: .value("Valor", pt.accuracy),
                    series: .value("Série", "Acerto")
                )
                .foregroundStyle(Color.studioOK)
                .lineStyle(StrokeStyle(lineWidth: 2.2))
            }

            if let bestEpoch, bestEpoch >= 1, bestEpoch <= history.count {
                RuleMark(x: .value("Melhor rodada", bestEpoch))
                    .foregroundStyle(Color.studioCue)
                    .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                    .annotation(position: .top, alignment: .center) {
                        Text("Melhor #\(bestEpoch)")
                            .studioNumericFont(.caption2, weight: .bold)
                            .foregroundStyle(Color.studioCue)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(Color.studioRaised)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(Color.studioLine, lineWidth: 1)
                            )
                    }
            }
        }
        .chartXScale(domain: 1...maxEpoch)
        .chartYScale(domain: 0...100)
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6))
                    .foregroundStyle(Color.studioLine)
                AxisValueLabel()
                    .font(.caption2.monospaced())
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: [0, 25, 50, 75, 100]) { value in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6))
                    .foregroundStyle(Color.studioLine)
                AxisValueLabel {
                    if let pct = value.as(Double.self) {
                        let lossVal = minLoss + (pct / 100.0) * lossSpan
                        Text(String(format: "%.2f", lossVal))
                            .studioNumericFont(.caption2)
                            .foregroundStyle(Color.studioFX)
                    }
                }
            }
            AxisMarks(position: .trailing, values: [0, 25, 50, 75, 100]) { value in
                AxisValueLabel {
                    if let pct = value.as(Double.self) {
                        Text("\(Int(pct.rounded()))%")
                            .studioNumericFont(.caption2)
                            .foregroundStyle(Color.studioOK)
                    }
                }
            }
        }
    }

    // MARK: - Relatório Completo do Último Treino

    private func lastTrainReportPanel(_ report: TrainReportData) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Último treino")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)
                Spacer()
                if let bestEpoch = report.bestEpoch {
                    BadgePill("Melhor época: \(bestEpoch)", color: .studioCue, icon: "star.fill")
                }
                if let sel = report.epochSelection {
                    BadgePill(epochSelectionTitle(sel), color: .studioFX)
                }
                if let scheme = report.reviewedValScheme {
                    BadgePill(schemeTitle(scheme, folds: report.reviewedValFolds), color: .studioAccent)
                }
            }

            if let netAgree = report.reviewedValNetAgreement, let ruleAgree = report.reviewedValRuleAgreement {
                Text("Em \(plural(report.reviewedValExamples, "transição revisada", "transições revisadas")) de \(plural(report.reviewedValPairs, "par de músicas", "pares de músicas")), cada par testado sem ter entrado no treino, quantas vezes cada um escolheu o mesmo estilo que a IA:")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)

                HStack(spacing: 12) {
                    agreementCard(
                        title: "Modelo treinado",
                        agreement: netAgree,
                        ci: report.reviewedValNetCi,
                        valueColor: .studioFG
                    )
                    agreementCard(
                        title: "Regra fixa (sem modelo)",
                        agreement: ruleAgree,
                        ci: report.reviewedValRuleCi,
                        valueColor: .studioMuted
                    )
                }

                // Contagens da matriz de confusão pareada
                if report.reviewedValBoth != nil || report.reviewedValNetOnly != nil || report.reviewedValRuleOnly != nil || report.reviewedValNeither != nil {
                    HStack(spacing: 8) {
                        confusionPill("Ambos acertaram", count: report.reviewedValBoth ?? 0, color: .studioOK)
                        confusionPill("Só o modelo", count: report.reviewedValNetOnly ?? 0, color: .studioAccent)
                        confusionPill("Só a regra", count: report.reviewedValRuleOnly ?? 0, color: .studioWarn)
                        confusionPill("Nenhum", count: report.reviewedValNeither ?? 0, color: .studioSubtle)
                    }
                }

                Text("Com poucas revisões a margem é larga, a IA segue as regras do próprio sistema e o ponto de parada foi escolhido nesses mesmos grupos (o que deixa essa taxa um pouco otimista). Para decidir se usa o modelo, compare às cegas na tela de cada transição.")
                    .font(.caption)
                    .foregroundStyle(Color.studioMuted)
            } else if report.reviewedExamples > 0 {
                Text("Aprendeu com \(plural(report.reviewedExamples, "transição revisada", "transições revisadas")) pela IA, todas do mesmo par de músicas. Com revisões de pelo menos 2 pares diferentes, aparece aqui quanto o modelo concorda com a IA em pares que não viu no treino.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
            } else {
                Text("Treinado só com exemplos sorteados das suas músicas, então o modelo aprende a imitar a regra fixa. Revise mixes com a IA para ele aprender além dela.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
            }

            Divider()

            // Detalhes técnicos do treino (épocas, seleção, valStyleAccuracy, loss)
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 14) {
                    Text(String(format: "Loss: %.3f → %.3f", report.initialLoss, report.finalLoss))
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioMuted)

                    if let valAcc = report.valStyleAccuracy {
                        Text("Imitação da regra (fora do treino): \(Int(valAcc.rounded()))%")
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioMuted)
                    }
                }

                if let maxEpochs = report.maxEpochs, let sel = report.epochSelection, sel != .none {
                    Text("Rodadas usadas: \(report.epochs) de \(maxEpochs), escolhidas pelo menor erro \(sel == .reviewed ? "nas transições revisadas de teste" : "nos exemplos de teste").")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }

                if let excluded = report.reviewedForcedExcluded, excluded > 0 {
                    Text("\(plural(excluded, "troca que só seguiu", "trocas que só seguiram")) uma regra da conferência \(excluded == 1 ? "ficou" : "ficaram") fora deste treino.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                }
            }
        }
        .padding(20)
        .studioPanel()
    }

    private func agreementCard(title: String, agreement: Double, ci: [Double]?, valueColor: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(Color.studioMuted)
            Text("\(Int(agreement.rounded()))%")
                .studioNumericFont(.title2, weight: .semibold)
                .foregroundStyle(valueColor)
            if let ci, ci.count >= 2 {
                Text("IC 95% Clopper-Pearson: entre \(Int(ci[0].rounded()))% e \(Int(ci[1].rounded()))%")
                    .studioNumericFont(.caption2)
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 10)
    }

    private func confusionPill(_ label: String, count: Int, color: Color) -> some View {
        HStack(spacing: 5) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Color.studioMuted)
            Text("\(count)")
                .studioNumericFont(.caption, weight: .bold)
                .foregroundStyle(color)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .studioCard(cornerRadius: 6)
    }

    // MARK: - Placar de Testes de Escuta às Cegas

    private var listeningScoreboardPanel: some View {
        let listening = store.listening

        return VStack(alignment: .leading, spacing: 12) {
            Text("Testes de escuta às cegas (A/B)")
                .font(.headline)
                .foregroundStyle(Color.studioFG)

            if let listening, listening.all.total > 0 || (listening.model?.total ?? 0) > 0 {
                HStack(spacing: 12) {
                    listeningCard(title: "Histórico completo", score: listening.all)
                    if let activeScore = listening.model {
                        listeningCard(title: "Modelo em uso", score: activeScore)
                    }
                }
            } else {
                Text("Nenhum voto registrado ainda. Compare transições às cegas na aba Mix para avaliar o modelo contra a regra fixa.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(20)
        .studioPanel()
    }

    private func listeningCard(title: String, score: ListeningScore) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
                Spacer()
                BadgePill("\(score.total) votos", color: .studioAccent)
            }

            HStack(spacing: 14) {
                scoreColumn(label: "Modelo", value: score.netWins, color: .studioOK)
                scoreColumn(label: "Regra fixa", value: score.ruleWins, color: .studioWarn)
                scoreColumn(label: "Empates", value: score.ties, color: .studioMuted)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 10)
    }

    private func scoreColumn(label: String, value: Int, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)
            Text("\(value)")
                .studioNumericFont(.title3, weight: .semibold)
                .foregroundStyle(color)
        }
    }

    // MARK: - Gerenciador de Modelos Salvos & Externos

    private var modelsManagerPanel: some View {
        let activePath = store.activeModelPath
        let activeIsExternal = activePath != nil && !store.models.contains(where: { $0.path == activePath })

        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Text("Modelos salvos")
                    .font(.headline)
                    .foregroundStyle(Color.studioFG)

                Spacer()

                Button {
                    Task { await pickExternalModel() }
                } label: {
                    Label("Procurar modelo (.pt)…", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                if activePath != nil {
                    Button("Voltar ao padrão") {
                        Task { await store.selectActiveModel(nil) }
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                }
            }

            if activeIsExternal, let extPath = activePath {
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(URL(fileURLWithPath: extPath).lastPathComponent)
                            .studioNumericFont(.callout, weight: .medium)
                            .foregroundStyle(Color.studioFG)
                        Text(extPath)
                            .studioNumericFont(.caption)
                            .foregroundStyle(Color.studioSubtle)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    Spacer()
                    BadgePill("Externo · Em uso", color: .studioOK, icon: "checkmark.circle.fill")
                }
                .padding(10)
                .studioCard(cornerRadius: 10)
            }

            if store.models.isEmpty {
                Text("Nenhum modelo treinado ainda.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioSubtle)
            } else {
                VStack(spacing: 0) {
                    ForEach(Array(store.models.enumerated()), id: \.element.path) { idx, model in
                        let isActive = activePath == model.path

                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(model.name)
                                    .studioNumericFont(.callout, weight: .medium)
                                    .foregroundStyle(Color.studioFG)
                                    .lineLimit(1)
                                Text(String(format: "%.0f KB", model.sizeKb))
                                    .studioNumericFont(.caption)
                                    .foregroundStyle(Color.studioSubtle)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)

                            if isActive {
                                BadgePill("Em uso", color: .studioOK, icon: "checkmark.circle.fill")
                            } else {
                                Button("Usar este") {
                                    Task { await store.selectActiveModel(model.path) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                        .padding(.vertical, 9)

                        if idx < store.models.count - 1 {
                            Divider()
                        }
                    }
                }
            }
        }
        .padding(20)
        .studioPanel()
    }

    // MARK: - Helpers & Ações

    private func fieldLabel(_ title: String, value: String?) -> some View {
        HStack {
            Text(title)
                .font(.subheadline.weight(.medium))
                .foregroundStyle(Color.studioFG)
            Spacer()
            if let value {
                Text(value)
                    .studioNumericFont(.callout, weight: .semibold)
                    .foregroundStyle(Color.studioFG)
            }
        }
    }

    private func plural(_ n: Int, _ one: String, _ many: String) -> String {
        "\(n) \(n == 1 ? one : many)"
    }

    private func epochSelectionTitle(_ method: EpochSelectionMethod) -> String {
        switch method {
        case .reviewed: return "Parada: revisadas"
        case .rule_val: return "Parada: validação regra"
        case .none: return "Parada: última época"
        }
    }

    private func schemeTitle(_ scheme: ReviewedValidationScheme, folds: Int?) -> String {
        switch scheme {
        case .leave_one_pair_out:
            return folds.map { "Leave-One-Pair-Out (\($0) dobras)" } ?? "Leave-One-Pair-Out"
        case .group_kfold:
            return folds.map { "Group K-Fold (\($0) dobras)" } ?? "Group K-Fold"
        case .holdout:
            return "Holdout"
        }
    }

    private func syncSelectedTracks() {
        let validIds = Set(store.tracks.map(\.trackId))
        if selectedTrackIds.isEmpty {
            selectedTrackIds = validIds
        } else {
            selectedTrackIds = selectedTrackIds.intersection(validIds)
            if selectedTrackIds.isEmpty && !validIds.isEmpty {
                selectedTrackIds = validIds
            }
        }
    }

    private func startTraining() async {
        let trimmedName = outputName.trimmingCharacters(in: .whitespacesAndNewlines)
        let payload = TrainRequestPayload(
            trackIds: effectiveTrackIdsForTrain,
            outputName: trimmedName.isEmpty ? "automix_policy.pt" : trimmedName,
            epochs: Int(epochs.rounded()),
            nPairs: Int(nPairs.rounded()),
            batchSize: batchSize,
            lr: lr,
            device: device,
            useReviewed: useReviewed,
            includeFlagForced: includeForced
        )
        await store.startTraining(payload)
    }

    private func pickExternalModel() async {
        guard let path = await NativeDialogs.pickModelFile() else { return }
        await store.selectActiveModel(path)
    }
}

private struct TrainerTagFlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var totalWidth: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            totalWidth = max(totalWidth, x + size.width)
            rowHeight = max(rowHeight, size.height)
            x += size.width + spacing
        }

        return CGSize(width: min(maxWidth, totalWidth), height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            rowHeight = max(rowHeight, size.height)
            x += size.width + spacing
        }
    }
}

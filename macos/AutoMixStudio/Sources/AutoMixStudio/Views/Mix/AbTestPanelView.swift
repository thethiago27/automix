import AutoMixCore
import SwiftUI

/// Comparação às cegas que ensina o modelo de estilo embutido.
///
/// Uma versão é o estilo que está no mix; a outra é o que o AutoMix escolheria hoje ou outra opção para testar.
/// O voto ensina na hora, sem treino. "Nenhuma" revela as duas versões e pergunta qual estilo você usaria.
public struct AbTestPanelView: View {
    public let store: StudioStore
    public let index: Int
    public let resetKey: String

    @State private var testData: AbTestData?
    @State private var voteResult: AbVoteResult?
    /// "Nenhuma" já revelou as duas versões e espera o estilo que você usaria (ou "Pular").
    @State private var pendingNeither: AbVoteResult?
    @State private var heardA = false
    @State private var heardB = false
    @State private var isPreparing = false
    @State private var isVoting = false
    @State private var excludedStyles: [String] = []
    @State private var showAdvanced = false
    @State private var confirmReset = false

    public init(store: StudioStore, index: Int, resetKey: String) {
        self.store = store
        self.index = index
        self.resetKey = resetKey
    }

    private var bothHeard: Bool {
        heardA && heardB
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header

            if let testData {
                testContent(testData)
            }

            if let pendingNeither {
                preferredStylePicker(pendingNeither)
            } else if let voteResult {
                resultCard(voteResult)
            }

            learningFooter
        }
        .padding(16)
        .studioPanel()
        .task {
            // O estado inicial traz o resumo salvo; sem ajuste feito ainda, pede o ajuste com o que já foi gravado
            if store.learning?.fitted != true {
                await store.refreshLearning()
            }
        }
        .onChange(of: resetKey) { _, _ in
            testData = nil
            voteResult = nil
            pendingNeither = nil
            heardA = false
            heardB = false
            excludedStyles = []
        }
        .confirmationDialog("Recomeçar do zero?", isPresented: $confirmReset, titleVisibility: .visible) {
            Button("Recomeçar do zero", role: .destructive) {
                Task { await store.resetLearning() }
            }
            Button("Cancelar", role: .cancel) {}
        } message: {
            Text("O AutoMix volta a escolher os estilos só pela regra fixa. Seus votos continuam guardados, mas deixam de contar.")
        }
    }

    // MARK: - Cabeçalho

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Label {
                    Text("Ensinar o AutoMix às cegas")
                        .font(.headline)
                        .foregroundStyle(Color.studioFG)
                } icon: {
                    Image(systemName: "ear")
                        .foregroundStyle(Color.studioFX)
                }

                Text("Ouça duas versões desta transição sem saber qual é qual e escolha a melhor. O AutoMix aprende na hora com o seu voto.")
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer()

            Button {
                Task { await prepareTapped() }
            } label: {
                HStack(spacing: 6) {
                    if isPreparing {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Image(systemName: testData?.exhausted == true ? "arrow.counterclockwise" : "ear.badge.waveform")
                    }
                    Text(prepareButtonTitle)
                }
            }
            .buttonStyle(.bordered)
            .disabled(store.isBusy || isPreparing || isVoting || pendingNeither != nil)
        }
    }

    private var wantsOtherOptions: Bool {
        guard let voteResult else { return false }
        return voteResult.winner == .neither && voteResult.preferredStyle == nil
    }

    private var prepareButtonTitle: String {
        if isPreparing {
            return "Preparando…"
        }
        if testData?.exhausted == true {
            return "Recomeçar sugestões"
        }
        if wantsOtherOptions {
            return "Testar outras opções"
        }
        return (voteResult != nil || testData != nil) ? "Comparar de novo" : "Preparar comparação"
    }

    // MARK: - Teste em andamento

    @ViewBuilder
    private func testContent(_ data: AbTestData) -> some View {
        switch data {
        case .sameStyle(_, let styleTitle, let isExhausted, let message):
            HStack(spacing: 10) {
                Image(systemName: isExhausted ? "arrow.counterclockwise.circle.fill" : "equal.circle.fill")
                    .foregroundStyle(isExhausted ? Color.studioWarn : Color.studioAccent)
                Text(message ?? (isExhausted
                    ? "Todas as opções de estilo já foram descartadas nesta transição."
                    : "As duas versões seriam \(styleTitle): não há o que comparar."))
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .studioCard(cornerRadius: 8)

        case .pair(let testId, _, _, _, let clipA, let clipB):
            if voteResult == nil && pendingNeither == nil {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 10) {
                        clipPlayButton(slot: .a, label: "Ouvir Versão A", clip: clipA, heard: heardA)
                        clipPlayButton(slot: .b, label: "Ouvir Versão B", clip: clipB, heard: heardB)
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text(bothHeard ? "Qual soa melhor?" : "Ouça as duas versões para liberar os votos.")
                            .font(.caption)
                            .foregroundStyle(Color.studioMuted)

                        HStack(spacing: 8) {
                            voteButton("Versão A", testId: testId, choice: .a)
                            voteButton("Empate", testId: testId, choice: .same)
                            voteButton("Versão B", testId: testId, choice: .b)

                            Button {
                                Task { await submitVote(testId: testId, choice: .neither, askPreferred: true) }
                            } label: {
                                Label("Nenhuma", systemImage: "xmark.circle")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .tint(Color.studioBad)
                            .disabled(!bothHeard || isVoting)
                            .help("Nenhuma das duas agradou: o AutoMix mostra o que era cada uma e pergunta qual estilo você usaria.")
                        }
                    }
                }
            }
        }
    }

    private func voteButton(_ title: String, testId: String, choice: AbVoteChoice) -> some View {
        Button(title) {
            Task { await submitVote(testId: testId, choice: choice) }
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(!bothHeard || isVoting)
    }

    // MARK: - "Nenhuma": qual estilo você usaria?

    private func preferredStylePicker(_ res: AbVoteResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(Color.studioBad)
                Text("Nenhuma das duas agradou.")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.studioFG)
            }

            Text(revealDetails(res))
                .font(.caption)
                .foregroundStyle(Color.studioMuted)

            Text("Qual estilo você usaria aqui?")
                .font(.subheadline)
                .foregroundStyle(Color.studioFG)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: 6)], alignment: .leading, spacing: 6) {
                ForEach(TransitionStyle.allCases) { style in
                    let played = style == res.aStyle || style == res.bStyle
                    let meta = MusicMetadata.transitionStyleMeta[style]
                    Button {
                        Task { await submitPreferred(style.rawValue) }
                    } label: {
                        Text(meta?.title ?? style.rawValue)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(played || isVoting)
                    .help(played ? "Você acabou de ouvir essa versão." : (meta?.desc ?? ""))
                }
            }

            HStack {
                Text("O estilo escolhido ganha das duas versões que você ouviu.")
                    .font(.caption)
                    .foregroundStyle(Color.studioSubtle)
                Spacer()
                Button("Pular") {
                    Task { await submitPreferred(nil) }
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .disabled(isVoting)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 8, borderColor: Color.studioLineStrong)
    }

    // MARK: - Resultado do voto

    private func resultCard(_ res: AbVoteResult) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: res.winner == .neither && res.preferredStyle == nil ? "xmark.circle.fill" : "checkmark.seal.fill")
                    .foregroundStyle(winnerColor(res))
                Text(winnerSummary(res))
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.studioFG)
            }

            Text(revealDetails(res))
                .font(.caption)
                .foregroundStyle(Color.studioMuted)

            Text(learnedText(res))
                .font(.caption)
                .foregroundStyle(res.learned.isEmpty ? Color.studioSubtle : Color.studioFG)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(cornerRadius: 8, borderColor: Color.studioLineStrong)
    }

    private func winnerColor(_ res: AbVoteResult) -> Color {
        switch res.winner {
        case .mix: return Color.studioAccent
        case .model, .alternative: return Color.studioFX
        case .tie: return Color.studioMuted
        case .neither: return res.preferredStyle == nil ? Color.studioBad : Color.studioFX
        }
    }

    private func winnerSummary(_ res: AbVoteResult) -> String {
        switch res.winner {
        case .tie: return "Empate registrado."
        case .mix: return "Você preferiu o que já está no mix."
        case .model: return "Você preferiu o que o AutoMix escolheria hoje."
        case .alternative: return "Você preferiu a outra opção."
        case .neither:
            if let title = res.preferredStyleTitle {
                return "Anotado: aqui você usaria \(title)."
            }
            return "Nenhuma das duas agradou."
        }
    }

    private func roleText(_ role: AbSideRole) -> String {
        switch role {
        case .mix: return "o que está no seu mix"
        case .model: return "a escolha atual do AutoMix"
        case .alternative: return "outra opção"
        }
    }

    private func revealDetails(_ res: AbVoteResult) -> String {
        "A era \(roleText(res.aRole)) (\(res.aStyleTitle)) · B era \(roleText(res.bRole)) (\(res.bStyleTitle))."
    }

    private func learnedText(_ res: AbVoteResult) -> String {
        guard let first = res.learned.first else {
            if res.winner == .tie {
                return "Empate não muda o que o AutoMix escolhe."
            }
            return "Sem um estilo escolhido, nada muda no que o AutoMix escolhe. Teste outras opções para ensinar."
        }
        let losers = res.learned.map(\.loserTitle)
        return "O AutoMix aprendeu: aqui você prefere \(first.winnerTitle) a \(joinPt(losers)). Isso vale para esta transição e para as bem parecidas."
    }

    // MARK: - O que já aprendeu

    private var learningFooter: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(learningLine)
                .font(.caption)
                .foregroundStyle(Color.studioSubtle)

            DisclosureGroup(isExpanded: $showAdvanced) {
                VStack(alignment: .leading, spacing: 6) {
                    if let recent = store.learning?.recent, !recent.isEmpty {
                        Text("Últimas preferências aprendidas")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Color.studioMuted)
                        ForEach(Array(recent.enumerated()), id: \.offset) { _, item in
                            Text("• \(item.winnerTitle) em vez de \(item.loserTitle) (\(sourceText(item.source)))")
                                .font(.caption)
                                .foregroundStyle(Color.studioMuted)
                        }
                    }

                    Text("Também aprende com os estilos que você troca à mão, quando o mix é exportado, e com as revisões da IA.")
                        .font(.caption)
                        .foregroundStyle(Color.studioSubtle)
                        .fixedSize(horizontal: false, vertical: true)

                    Button("Recomeçar do zero", role: .destructive) {
                        confirmReset = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(store.learning?.isEmpty ?? true)
                }
                .padding(.top, 6)
            } label: {
                Text("Avançado")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(Color.studioMuted)
            }
        }
    }

    private var learningLine: String {
        guard let learning = store.learning, !learning.isEmpty else {
            return "Ainda não aprendeu nada: escolhe os estilos como a regra fixa."
        }
        var parts: [String] = []
        if learning.votes > 0 {
            parts.append(plural(learning.votes, "voto", "votos"))
        }
        if learning.edits > 0 {
            parts.append(plural(learning.edits, "troca sua", "trocas suas"))
        }
        if learning.reviews > 0 {
            parts.append(plural(learning.reviews, "revisão da IA", "revisões da IA"))
        }
        return parts.isEmpty ? "O AutoMix já aprendeu com você." : "O AutoMix já aprendeu com \(joinPt(parts))."
    }

    private func sourceText(_ source: String?) -> String {
        switch source {
        case "ab_vote": return "voto"
        case "manual_edit": return "troca sua"
        case "ai_review": return "revisão da IA"
        default: return "aprendido"
        }
    }

    private func plural(_ n: Int, _ one: String, _ many: String) -> String {
        "\(n) \(n == 1 ? one : many)"
    }

    private func joinPt(_ items: [String]) -> String {
        guard items.count > 1, let last = items.last else { return items.first ?? "" }
        return items.dropLast().joined(separator: ", ") + " e " + last
    }

    // MARK: - Reprodução

    @ViewBuilder
    private func clipPlayButton(slot: AbVoteChoice, label: String, clip: AbTestClip, heard: Bool) -> some View {
        let resolved = store.api.resolveURL(clip.audioUrl)?.absoluteString ?? clip.audioUrl
        let isPlayingClip = store.audioEngine.playing && store.playingUrl == resolved

        if heard {
            Button {
                toggleClipPlayback(slot: slot, clip: clip, isPlayingClip: isPlayingClip)
            } label: {
                clipButtonLabel(slot: slot, label: label, heard: true, isPlayingClip: isPlayingClip)
            }
            .buttonStyle(.bordered)
        } else {
            Button {
                toggleClipPlayback(slot: slot, clip: clip, isPlayingClip: isPlayingClip)
            } label: {
                clipButtonLabel(slot: slot, label: label, heard: false, isPlayingClip: isPlayingClip)
            }
            .buttonStyle(.borderedProminent)
        }
    }

    @ViewBuilder
    private func clipButtonLabel(slot: AbVoteChoice, label: String, heard: Bool, isPlayingClip: Bool) -> some View {
        HStack(spacing: 6) {
            Image(systemName: isPlayingClip ? "pause.fill" : "play.fill")
            Text(isPlayingClip ? "Pausar \(slot == .a ? "A" : "B")" : label)
            if heard {
                Image(systemName: "checkmark.circle.fill")
                    .font(.caption)
                    .foregroundStyle(Color.studioOK)
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func toggleClipPlayback(slot: AbVoteChoice, clip: AbTestClip, isPlayingClip: Bool) {
        if isPlayingClip {
            store.audioEngine.pause()
        } else {
            if slot == .a { heardA = true }
            if slot == .b { heardB = true }
            store.playAbClip(slot: slot, clip: clip, transitionIndex: index)
        }
    }

    // MARK: - Ações

    private func prepareTapped() async {
        if !wantsOtherOptions || testData?.exhausted == true {
            excludedStyles = []
        }
        await prepareComparison(excludeStyles: excludedStyles)
    }

    private func prepareComparison(excludeStyles: [String]) async {
        isPreparing = true
        voteResult = nil
        pendingNeither = nil
        heardA = false
        heardB = false
        defer { isPreparing = false }
        testData = await store.startAbTest(index, excludeStyles: excludeStyles)
    }

    private func submitVote(testId: String, choice: AbVoteChoice, askPreferred: Bool = false) async {
        isVoting = true
        defer { isVoting = false }
        if let res = await store.voteAbTest(testId, choice: choice, askPreferred: askPreferred) {
            if res.needsPreferred {
                pendingNeither = res
            } else {
                voteResult = res
            }
        }
    }

    private func submitPreferred(_ style: String?) async {
        guard case .pair(let testId, _, _, _, _, _)? = testData, let pending = pendingNeither else { return }
        isVoting = true
        defer { isVoting = false }
        if let res = await store.voteAbTest(testId, choice: .neither, preferredStyle: style) {
            for played in [pending.aStyle.rawValue, pending.bStyle.rawValue] where !excludedStyles.contains(played) {
                excludedStyles.append(played)
            }
            pendingNeither = nil
            voteResult = res
        }
    }
}

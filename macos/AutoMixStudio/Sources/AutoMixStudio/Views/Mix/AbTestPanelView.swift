import AutoMixCore
import SwiftUI

public struct AbTestPanelView: View {
    public let store: StudioStore
    public let index: Int
    public let resetKey: String

    @State private var testData: AbTestData?
    @State private var voteResult: AbVoteResult?
    @State private var heardA = false
    @State private var heardB = false
    @State private var isPreparing = false
    @State private var isVoting = false

    public init(store: StudioStore, index: Int, resetKey: String) {
        self.store = store
        self.index = index
        self.resetKey = resetKey
    }

    private var hasModel: Bool {
        guard let path = store.activeModelPath else { return false }
        return !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var bothHeard: Bool {
        heardA && heardB
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Label {
                        Text("Comparar às cegas: regra fixa ou rede neural")
                            .font(.headline)
                            .foregroundStyle(Color.studioFG)
                    } icon: {
                        Image(systemName: "ear")
                            .foregroundStyle(Color.studioFX)
                    }

                    Text(
                        hasModel
                            ? "Você ouve as duas versões desta transição sem saber qual é qual e escolhe a melhor. Os votos mostram se vale usar o modelo."
                            : "Escolha um modelo treinado em Treinador IA para comparar com a regra fixa."
                    )
                    .font(.subheadline)
                    .foregroundStyle(Color.studioMuted)
                    .fixedSize(horizontal: false, vertical: true)
                }

                Spacer()

                Button {
                    Task { await prepareComparison() }
                } label: {
                    HStack(spacing: 6) {
                        if isPreparing {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "ear.badge.waveform")
                        }
                        Text(
                            isPreparing
                                ? "Preparando…"
                                : (voteResult != nil || testData != nil ? "Comparar de novo" : "Preparar comparação")
                        )
                    }
                }
                .buttonStyle(.bordered)
                .disabled(!hasModel || store.isBusy || isPreparing)
            }

            if let testData {
                switch testData {
                case .sameStyle(_, let styleTitle):
                    HStack(spacing: 8) {
                        Image(systemName: "equal.circle.fill")
                            .foregroundStyle(Color.studioAccent)
                        Text("A regra fixa e o modelo escolhem \(styleTitle) aqui: não há o que comparar.")
                            .font(.subheadline)
                            .foregroundStyle(Color.studioMuted)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .studioCard(cornerRadius: 8)

                case .pair(let testId, _, _, _, let clipA, let clipB):
                    if voteResult == nil {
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
                                    Button("Versão A") {
                                        Task { await submitVote(testId: testId, choice: .a) }
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(!bothHeard || isVoting)

                                    Button("Empate") {
                                        Task { await submitVote(testId: testId, choice: .same) }
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(!bothHeard || isVoting)

                                    Button("Versão B") {
                                        Task { await submitVote(testId: testId, choice: .b) }
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(!bothHeard || isVoting)
                                }
                            }
                        }
                    }
                }
            }

            if let voteResult {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.seal.fill")
                            .foregroundStyle(
                                voteResult.winner == .net
                                    ? Color.studioFX
                                    : (voteResult.winner == .rule ? Color.studioAccent : Color.studioMuted)
                            )
                        Text(winnerSummary(voteResult.winner))
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(Color.studioFG)
                    }

                    Text(revealDetails(voteResult))
                        .font(.caption)
                        .foregroundStyle(Color.studioMuted)

                    if let score = voteResult.listeningTests.model ?? store.listening?.model, score.total > 0 {
                        Text(
                            "Placar com este modelo: Rede neural \(score.netWins) · Regra fixa \(score.ruleWins) · Empates \(score.ties) (total \(score.total))"
                        )
                        .studioNumericFont(.caption)
                        .foregroundStyle(Color.studioSubtle)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .studioCard(cornerRadius: 8, borderColor: Color.studioLineStrong)
            } else if let score = store.listening?.model, score.total > 0 {
                Text(
                    "Placar acumulado do modelo ativo: Rede neural \(score.netWins) · Regra fixa \(score.ruleWins) · Empates \(score.ties)"
                )
                .studioNumericFont(.caption)
                .foregroundStyle(Color.studioSubtle)
            }
        }
        .padding(16)
        .studioPanel()
        .onChange(of: resetKey) { _, _ in
            testData = nil
            voteResult = nil
            heardA = false
            heardB = false
        }
    }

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

    private func prepareComparison() async {
        isPreparing = true
        voteResult = nil
        heardA = false
        heardB = false
        defer { isPreparing = false }
        testData = await store.startAbTest(index)
    }

    private func submitVote(testId: String, choice: AbVoteChoice) async {
        isVoting = true
        defer { isVoting = false }
        if let res = await store.voteAbTest(testId, choice: choice) {
            voteResult = res
        }
    }

    private func winnerSummary(_ winner: AbWinner) -> String {
        switch winner {
        case .tie: return "Empate registrado."
        case .rule: return "Você preferiu a Regra fixa."
        case .net: return "Você preferiu a Rede neural."
        }
    }

    private func revealDetails(_ res: AbVoteResult) -> String {
        let aDesc = res.aIs == .rule
            ? "Regra fixa (\(res.ruleStyleTitle))"
            : "Rede neural (\(res.netStyleTitle))"
        let bDesc = res.bIs == .rule
            ? "Regra fixa (\(res.ruleStyleTitle))"
            : "Rede neural (\(res.netStyleTitle))"
        return "A era \(aDesc) · B era \(bDesc)."
    }
}

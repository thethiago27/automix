import Foundation

public struct AuditIssueText: Hashable, Sendable {
    public let title: String
    public let fix: String

    public init(title: String, fix: String) {
        self.title = title
        self.fix = fix
    }
}

public struct PlainIssue: Hashable, Sendable, Identifiable {
    public let level: IssueSeverity
    public let title: String
    public let fix: String
    public let technical: String
    public let code: String

    public var id: String { "\(level.rawValue)::\(code)::\(technical)" }

    public init(level: IssueSeverity, title: String, fix: String, technical: String, code: String) {
        self.level = level
        self.title = title
        self.fix = fix
        self.technical = technical
        self.code = code
    }
}

/// Tradução dos códigos da auditoria (`/api/plan/audit`) para linguagem direta em pt-BR.
public enum AuditTranslator {
    public static let issueText: [String: AuditIssueText] = [
        "BASS_CLASH_HIGH": AuditIssueText(
            title: "Graves embolando",
            fix: "Os graves das duas músicas tocam juntos. Tente o estilo \"Troca de graves\" ou otimize de novo."
        ),
        "BASS_CLASH_MODERATE": AuditIssueText(
            title: "Graves um pouco embolados",
            fix: "Há sobreposição leve de grave. \"Troca de graves\" costuma resolver."
        ),
        "VOCAL_CLASH_HIGH": AuditIssueText(
            title: "Vozes se atropelando",
            fix: "As vozes das duas músicas aparecem ao mesmo tempo. Tente \"Ponte vocal\" ou uma transição mais curta."
        ),
        "HARMONIC_CLASH": AuditIssueText(
            title: "Tons pouco compatíveis",
            fix: "As tonalidades podem soar desafinadas juntas. Encurte a transição ou ajuste o tom de uma das músicas."
        ),
        "BPM_JUMP_LARGE": AuditIssueText(
            title: "Salto grande de andamento",
            fix: "A diferença de BPM é grande. Uma transição mais longa ou \"Saída com eco\" disfarça melhor."
        ),
        "TEMPO_RAMP_MISMATCH": AuditIssueText(
            title: "Ajuste de andamento inadequado",
            fix: "A rampa de BPM não combina com a diferença de andamento. Veja \"Ajuste de andamento\" em Avançado."
        ),
        "DDSP_UNDERPERFORMING": AuditIssueText(
            title: "Otimização abaixo do esperado",
            fix: "Otimize de novo ou troque o estilo."
        ),
        "MISSING_DDSP_CURVES": AuditIssueText(
            title: "Transição não otimizada",
            fix: "Ela usa um crossfade simples. Clique em \"Otimizar de novo\"."
        ),
        "LOUDNESS_CONTINUITY_DIP": AuditIssueText(
            title: "Queda de volume",
            fix: "O volume cai no meio da transição. Otimize de novo ou ajuste o estilo."
        ),
        "STYLE_FX_MISMATCH": AuditIssueText(
            title: "Estilo sem o efeito correspondente",
            fix: "O estilo escolhido depende de um efeito que não está configurado. Escolha o estilo de novo."
        ),
        "FX_OUT_OF_BOUNDS": AuditIssueText(
            title: "Efeito fora do trecho tocado",
            fix: "Um efeito começa ou termina fora da parte da música que entra no mix."
        ),
        "LOOP_OUT_OF_BOUNDS": AuditIssueText(
            title: "Loop fora da zona solo",
            fix: "Reposicione o loop dentro da zona solo da música ou use Loop-Out/Loop-In na transição."
        ),
        "CUE_IN_NOT_BAR_ALIGNED": AuditIssueText(
            title: "Entrada fora do compasso",
            fix: "O ponto de entrada não cai no início de um compasso. Mova em passos de 1 compasso."
        ),
        "CUE_OUT_NOT_BAR_ALIGNED": AuditIssueText(
            title: "Saída fora do compasso",
            fix: "O ponto de saída não cai no início de um compasso. Mova em passos de 1 compasso."
        ),
        "SOLO_TOO_SHORT": AuditIssueText(
            title: "Música toca pouco sozinha",
            fix: "Entre uma transição e outra sobra pouco tempo da música. Afaste a entrada ou a saída."
        ),
        "PITCH_SHIFT_EXCESSIVE": AuditIssueText(
            title: "Mudança de tom exagerada",
            fix: "Mais de 1 semitom de ajuste pode soar artificial."
        ),
        "ENERGY_ARC_MISMATCH": AuditIssueText(
            title: "Ordem foge da energia escolhida",
            fix: "A sequência não segue a curva de energia pedida. Refaça o mix ou reordene as músicas."
        ),
        "REPETITIVE_STYLES": AuditIssueText(
            title: "Todas as transições iguais",
            fix: "Variar o estilo em algumas transições deixa o set mais vivo."
        ),
        "KEY_CHANGE_IN_TRANSITION": AuditIssueText(
            title: "Música muda de tom na transição",
            fix: "Uma das músicas está em outro tom nesse trecho. A compatibilidade já considera isso; se soar desafinado, mude a entrada ou a saída."
        ),
        "SOLO_STOP_FX": AuditIssueText(
            title: "Efeito de parada no meio da música",
            fix: "Freio, spinback e eco de saída zeram o som seco e causam retomada brusca no meio da faixa. Troque por filtro, riser ou phaser."
        ),
        "SOLO_FX_OVERLAP": AuditIssueText(
            title: "Efeito ou loop sobreposto",
            fix: "Um efeito ou loop cai dentro de um corte interno ou atropela outro efeito na mesma batida."
        ),
        "SOLO_VOCAL_TRUNCATION": AuditIssueText(
            title: "Efeito ou corte em cima da voz",
            fix: "Há repetição rápida ou corte atravessando trecho cantado. Prefira um filtro/riser ou mova para um compasso instrumental."
        ),
        "CUT_NOT_BAR_ALIGNED": AuditIssueText(
            title: "Corte interno fora do compasso",
            fix: "O corte não começa ou termina no início de um compasso. Ajuste em passos de 4 batidas."
        ),
    ]

    public static let levelLabel: [IssueSeverity: String] = [
        .critical: "Problema",
        .warning: "Atenção",
        .info: "Dica",
    ]

    private static let levelRank: [IssueSeverity: Int] = [
        .info: 1,
        .warning: 2,
        .critical: 3,
    ]

    public static func toPlainIssue(_ issue: AuditIssueData) -> PlainIssue {
        let known = issueText[issue.code]
        return PlainIssue(
            level: issue.severity,
            title: known?.title ?? issue.message,
            fix: known?.fix ?? issue.suggestion,
            technical: issue.message,
            code: issue.code
        )
    }

    public static func issuesFor(_ audit: MixAuditData?, target: String) -> [PlainIssue] {
        guard let audit else { return [] }
        return audit.issues
            .filter { $0.target == target && !$0.resolved }
            .map(toPlainIssue)
            .sorted { (levelRank[$0.level] ?? 0) > (levelRank[$1.level] ?? 0) }
    }

    public static func worstLevel(_ issues: [PlainIssue]) -> IssueSeverity? {
        let serious = issues.filter { $0.level != .info }
        guard !serious.isEmpty else { return nil }
        return serious.contains(where: { $0.level == .critical }) ? .critical : .warning
    }
}

// MARK: - Aliases globais compatíveis com `frontend/src/utils/audit.ts`

public let ISSUE_TEXT = AuditTranslator.issueText
public let LEVEL_LABEL = AuditTranslator.levelLabel

public func toPlainIssue(_ issue: AuditIssueData) -> PlainIssue {
    AuditTranslator.toPlainIssue(issue)
}

public func issuesFor(_ audit: MixAuditData?, target: String) -> [PlainIssue] {
    AuditTranslator.issuesFor(audit, target: target)
}

public func worstLevel(_ issues: [PlainIssue]) -> IssueSeverity? {
    AuditTranslator.worstLevel(issues)
}

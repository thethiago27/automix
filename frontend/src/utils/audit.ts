import type { AuditIssueData, MixAuditData } from '../types/studio';

/**
 * Tradução dos códigos da auditoria (`/api/plan/audit`) para linguagem direta.
 * A mensagem técnica original continua disponível como detalhe.
 */
const ISSUE_TEXT: Record<string, { title: string; fix: string }> = {
  BASS_CLASH_HIGH: {
    title: 'Graves embolando',
    fix: 'Os graves das duas músicas tocam juntos. Tente o estilo "Troca de graves" ou otimize de novo.',
  },
  BASS_CLASH_MODERATE: {
    title: 'Graves um pouco embolados',
    fix: 'Há sobreposição leve de grave. "Troca de graves" costuma resolver.',
  },
  VOCAL_CLASH_HIGH: {
    title: 'Vozes se atropelando',
    fix: 'As vozes das duas músicas aparecem ao mesmo tempo. Tente "Ponte vocal" ou uma transição mais curta.',
  },
  HARMONIC_CLASH: {
    title: 'Tons pouco compatíveis',
    fix: 'As tonalidades podem soar desafinadas juntas. Encurte a transição ou ajuste o tom de uma das músicas.',
  },
  BPM_JUMP_LARGE: {
    title: 'Salto grande de andamento',
    fix: 'A diferença de BPM é grande. Uma transição mais longa ou "Saída com eco" disfarça melhor.',
  },
  TEMPO_RAMP_MISMATCH: {
    title: 'Ajuste de andamento inadequado',
    fix: 'A rampa de BPM não combina com a diferença de andamento. Veja "Ajuste de andamento" em Avançado.',
  },
  DDSP_UNDERPERFORMING: {
    title: 'Otimização abaixo do esperado',
    fix: 'Otimize de novo ou troque o estilo.',
  },
  MISSING_DDSP_CURVES: {
    title: 'Transição não otimizada',
    fix: 'Ela usa um crossfade simples. Clique em "Otimizar de novo".',
  },
  LOUDNESS_CONTINUITY_DIP: {
    title: 'Queda de volume',
    fix: 'O volume cai no meio da transição. Otimize de novo ou ajuste o estilo.',
  },
  STYLE_FX_MISMATCH: {
    title: 'Estilo sem o efeito correspondente',
    fix: 'O estilo escolhido depende de um efeito que não está configurado. Escolha o estilo de novo.',
  },
  FX_OUT_OF_BOUNDS: {
    title: 'Efeito fora do trecho tocado',
    fix: 'Um efeito começa ou termina fora da parte da música que entra no mix.',
  },
  LOOP_OUT_OF_BOUNDS: {
    title: 'Loop fora da zona solo',
    fix: 'Reposicione o loop dentro da zona solo da música ou use Loop-Out/Loop-In na transição.',
  },
  CUE_IN_NOT_BAR_ALIGNED: {
    title: 'Entrada fora do compasso',
    fix: 'O ponto de entrada não cai no início de um compasso. Mova em passos de 1 compasso.',
  },
  CUE_OUT_NOT_BAR_ALIGNED: {
    title: 'Saída fora do compasso',
    fix: 'O ponto de saída não cai no início de um compasso. Mova em passos de 1 compasso.',
  },
  SOLO_TOO_SHORT: {
    title: 'Música toca pouco sozinha',
    fix: 'Entre uma transição e outra sobra pouco tempo da música. Afaste a entrada ou a saída.',
  },
  PITCH_SHIFT_EXCESSIVE: {
    title: 'Mudança de tom exagerada',
    fix: 'Mais de 1 semitom de ajuste pode soar artificial.',
  },
  ENERGY_ARC_MISMATCH: {
    title: 'Ordem foge da energia escolhida',
    fix: 'A sequência não segue a curva de energia pedida. Refaça o mix ou reordene as músicas.',
  },
  REPETITIVE_STYLES: {
    title: 'Todas as transições iguais',
    fix: 'Variar o estilo em algumas transições deixa o set mais vivo.',
  },
};

export type IssueLevel = AuditIssueData['severity'];

export const LEVEL_LABEL: Record<IssueLevel, string> = {
  critical: 'Problema',
  warning: 'Atenção',
  info: 'Dica',
};

export interface PlainIssue {
  level: IssueLevel;
  title: string;
  fix: string;
  technical: string;
  code: string;
}

export function toPlainIssue(issue: AuditIssueData): PlainIssue {
  const known = ISSUE_TEXT[issue.code];
  return {
    level: issue.severity,
    title: known?.title ?? issue.message,
    fix: known?.fix ?? issue.suggestion,
    technical: issue.message,
    code: issue.code,
  };
}

const LEVEL_RANK: Record<IssueLevel, number> = { info: 1, warning: 2, critical: 3 };

/** Problemas ainda abertos de um alvo (`transition:0`, `track:t2`, `setlist`), do mais grave ao mais leve. */
export function issuesFor(audit: MixAuditData | null, target: string): PlainIssue[] {
  if (!audit) return [];
  return audit.issues
    .filter((i) => i.target === target && !i.resolved)
    .map(toPlainIssue)
    .sort((a, b) => LEVEL_RANK[b.level] - LEVEL_RANK[a.level]);
}

/** Pior nível entre os problemas (ignora dicas), ou null se está tudo certo. */
export function worstLevel(issues: PlainIssue[]): IssueLevel | null {
  const serious = issues.filter((i) => i.level !== 'info');
  if (serious.length === 0) return null;
  return serious.some((i) => i.level === 'critical') ? 'critical' : 'warning';
}

export const LEVEL_TEXT_CLASS: Record<IssueLevel, string> = {
  critical: 'text-bad',
  warning: 'text-warn',
  info: 'text-muted',
};

"""Textos em português simples que o AutoMix Studio mostra ao usuário (progresso, avisos e erros).

O motor de render e o revisor por IA também são usados pela CLI e emitem mensagens técnicas
("Mixando transição t2 -> t3 (eq_blend, 32 batidas)..."). O servidor guarda essas mensagens no
log da tarefa e mostra na interface a versão simples gerada aqui. Uma mensagem técnica que não é
reconhecida nunca vai para a tela: cai num texto genérico.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# Mesmos nomes de `TRANSITION_STYLE_META` em frontend/src/utils/music.ts.
STYLE_TITLES: dict[str, str] = {
    "bass_swap": "Troca de graves",
    "eq_blend": "Mistura longa",
    "filter_sweep": "Varredura de filtro",
    "echo_out": "Saída com eco",
    "stem_vocal_bridge": "Ponte vocal",
    "drop_swap": "Troca no drop",
    "vinyl_brake_cut": "Freio de vinil",
}

# Mesmos rótulos de `VERDICT_LABEL` em frontend/src/components/ReviewModal.tsx.
VERDICT_LABELS: dict[str, str] = {
    "impeccable": "impecável",
    "improved": "melhorado",
    "approved": "aprovado",
    "needs_attention": "precisa de atenção",
}

# O que a IA está fazendo quando chama cada ferramenta do revisor (reviewer/agent.py).
_REVIEW_TOOL_STEPS: dict[str, str] = {
    "get_mix_audit": "A IA está conferindo o mix inteiro…",
    "inspect_track_structure": "A IA está estudando a estrutura de uma música…",
    "inspect_transition_window": "A IA está estudando uma transição…",
    "update_transition": "A IA está ajustando uma transição…",
    "update_track_settings": "A IA está ajustando uma música…",
    "reorder_setlist": "A IA está mudando a ordem das músicas…",
    "audit_transition_audio": "A IA está ouvindo uma transição…",
    "revert_last_change": "A IA está desfazendo o último ajuste…",
    "finalize_review": "A IA está fechando a revisão…",
}
REVIEW_FALLBACK = "A IA está revisando o mix…"
RENDER_FALLBACK = "Montando o mix…"

# Abertura da mensagem de erro de cada tipo de tarefa (`JobManager.submit(kind, ...)`).
_JOB_FAILURE_LEAD: dict[str, str] = {
    "analyze": "Não foi possível analisar as músicas.",
    "demo": "Não foi possível criar as músicas de exemplo.",
    "auto_plan": "Não foi possível criar o mix.",
    "review": "A revisão com IA não terminou.",
    "render": "Não foi possível exportar o mix.",
    "train": "O treino do modelo não terminou.",
    "project_open": "Não foi possível abrir o projeto.",
}

_RE_RENDER_TRACK = re.compile(r"^\s*\[(\d+)/(\d+)\]\s*Carregando")
_RE_RENDER_TRANSITION = re.compile(r"^\s*Mixando transição (\S+) -> (\S+) \((\w+)")
_RE_REVIEW_TOOL = re.compile(r"LLM chamou ferramenta:\s*(\w+)")
_RE_REVIEW_INITIAL = re.compile(r"Auditoria inicial: score ([\d.]+)/100 \((\d+) críticos, (\d+) avisos\)")


def plural(n: int, one: str, many: str) -> str:
    """`plural(1, "música", "músicas")` → "1 música"; `plural(3, ...)` → "3 músicas"."""
    return f"{n} {one if n == 1 else many}"


def format_duration(seconds: float) -> str:
    """Duração no formato do player: "4:05" ou "1:02:09"."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def verdict_label(verdict: str) -> str:
    return VERDICT_LABELS.get(verdict, verdict)


def review_done(
    verdict: str,
    score_before: float,
    score_after: float,
    n_changes: int,
    *,
    lead: str = "Revisão pronta",
) -> str:
    """Resumo de uma revisão por IA concluída, ex. "Revisão pronta (melhorado): 3 ajustes, nota 62 → 81"."""
    if n_changes:
        detail = f"{plural(n_changes, 'ajuste', 'ajustes')}, nota {score_before:.0f} → {score_after:.0f}"
    else:
        detail = f"nenhum ajuste necessário, nota {score_after:.0f}"
    return f"{lead} ({verdict_label(verdict)}): {detail}"


def train_done(
    style_accuracy_pct: float,
    *,
    reviewed_examples: int = 0,
    net_agreement_pct: float | None = None,
    rule_agreement_pct: float | None = None,
) -> str:
    """Resumo de um treino concluído.

    Com transições de teste revisadas pela IA, mostra se o modelo já escolhe como a revisão melhor
    que a regra fixa; senão, só o acerto nos exemplos.
    """
    if net_agreement_pct is not None and rule_agreement_pct is not None:
        return (
            f"Modelo treinado: escolhe o mesmo estilo que a revisão da IA em {net_agreement_pct:.0f}% "
            f"das transições de teste (a regra fixa escolhe em {rule_agreement_pct:.0f}%)"
        )
    if reviewed_examples:
        return (
            f"Modelo treinado com {plural(reviewed_examples, 'transição revisada', 'transições revisadas')} "
            f"pela IA: acerta o estilo em {style_accuracy_pct:.0f}% dos exemplos"
        )
    return f"Modelo treinado: acerta o estilo em {style_accuracy_pct:.0f}% dos exemplos"


def render_step(raw: str, track_ids: Sequence[str] = ()) -> str:
    """Traduz uma mensagem de progresso de `render_mix` para a interface."""
    if m := _RE_RENDER_TRACK.match(raw):
        return f"Preparando a música {m.group(1)} de {m.group(2)}…"
    if m := _RE_RENDER_TRANSITION.match(raw):
        ids = list(track_ids)
        style = STYLE_TITLES.get(m.group(3))
        suffix = f" ({style})" if style else ""
        if m.group(1) in ids and m.group(2) in ids:
            return f"Juntando a música {ids.index(m.group(1)) + 1} com a {ids.index(m.group(2)) + 1}{suffix}…"
        return f"Fazendo uma transição{suffix}…"
    if raw.lstrip().startswith("Masterizando"):
        return "Ajustando o volume final do mix…"
    return RENDER_FALLBACK


def review_step(raw: str) -> str | None:
    """Traduz uma mensagem de progresso do revisor por IA.

    Devolve `None` quando a mensagem é só detalhe técnico (resultado de uma ferramenta, resumo
    final): a interface continua mostrando o passo anterior e o texto técnico fica só no log.
    """
    if m := _RE_REVIEW_TOOL.search(raw):
        return _REVIEW_TOOL_STEPS.get(m.group(1), REVIEW_FALLBACK)
    if m := _RE_REVIEW_INITIAL.search(raw):
        score = float(m.group(1))
        critical, warnings = int(m.group(2)), int(m.group(3))
        if critical or warnings:
            return (
                f"Conferência inicial: nota {score:.0f}, "
                f"{plural(critical, 'problema', 'problemas')} e {plural(warnings, 'aviso', 'avisos')}"
            )
        return f"Conferência inicial: nota {score:.0f}, nenhum problema"
    text = raw.strip()
    if text.startswith("Carregando análises"):
        return "Carregando as análises das músicas…"
    if text.startswith("Renderizando folha diagnóstica"):
        return "Preparando uma imagem do mix para a IA analisar…"
    if text.startswith("Iniciando revisão"):
        return "A IA começou a revisar o mix…"
    if text.startswith("Consolidando relatório"):
        return "A IA está escrevendo o resumo da revisão…"
    return None


def describe_error(exc: BaseException) -> str:
    """Explicação curta de uma exceção. Os casos conhecidos ganham uma dica do que fazer."""
    text = str(exc).strip()
    if "AI_GATEWAY_API_KEY" in text:
        return "Falta a chave AI_GATEWAY_API_KEY. Cole a chave na janela da revisão ou defina no terminal."
    if isinstance(exc, FileNotFoundError):
        name = getattr(exc, "filename", None)
        return f"Arquivo não encontrado: {name}" if name else (text or "Arquivo não encontrado.")
    if isinstance(exc, MemoryError):
        return "Faltou memória. Tente com menos músicas ou feche outros programas."
    return f"Detalhe: {text}" if text else f"Detalhe: {type(exc).__name__}"


def job_failure(kind: str, exc: BaseException) -> str:
    """Mensagem de erro de uma tarefa em segundo plano, como aparece no aviso da interface."""
    lead = _JOB_FAILURE_LEAD.get(kind, "A tarefa não terminou.")
    return f"{lead} {describe_error(exc)}"

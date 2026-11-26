"""Textos em português simples que o AutoMix Studio mostra ao usuário (progresso, avisos e erros).

O motor de render e o revisor por IA também são usados pela CLI e emitem mensagens técnicas
("Mixando transição t2 -> t3 (eq_blend, 32 batidas)..."). O servidor guarda essas mensagens no
log da tarefa e mostra na interface a versão simples gerada aqui. Uma mensagem técnica que não é
reconhecida nunca vai para a tela: cai num texto genérico.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..domain import MixPlan

# Mesmos nomes de `TRANSITION_STYLE_META` em frontend/src/utils/music.ts.
STYLE_TITLES: dict[str, str] = {
    "bass_swap": "Troca de graves",
    "eq_blend": "Mistura longa",
    "filter_sweep": "Varredura de filtro",
    "echo_out": "Saída com eco",
    "stem_vocal_bridge": "Ponte vocal",
    "drop_swap": "Troca no drop",
    "vinyl_brake_cut": "Freio de vinil",
    "loop_out_blend": "Loop na saída",
    "backspin_cut": "Spinback no prato",
    "riser_drop_swap": "Subida no drop",
    "crossfade": "Crossfade",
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
    "inspect_track_window": "A IA está analisando um trecho da música…",
    "inspect_transition_window": "A IA está estudando uma transição…",
    "update_transition": "A IA está ajustando uma transição…",
    "update_track_settings": "A IA está ajustando uma música…",
    "reorder_setlist": "A IA está mudando a ordem das músicas…",
    "audit_transition_audio": "A IA está medindo o áudio de uma transição…",
    "request_transition_audio": "A IA pediu para ouvir o áudio de uma transição…",
    "revert_last_change": "A IA está desfazendo o último ajuste…",
    "finalize_review": "A IA está fechando a revisão…",
}
REVIEW_FALLBACK = "A IA está revisando o mix…"
# Ferramentas do compositor (modo "Criar com IA"), na mesma forma do log do revisor
_COMPOSE_TOOL_STEPS: dict[str, str] = {
    "inspect_track": "A IA está ouvindo as músicas…",
    "list_transition_options": "A IA está comparando entradas e saídas…",
    "preview_transition_option": "A IA pediu para ouvir uma opção de transição…",
    "submit_mix": "A IA montou a ordem e as transições…",
    "finalize_composition": "A IA está explicando as escolhas…",
}
COMPOSE_FALLBACK = "A IA está montando o mix…"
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
    "ab_test": "Não foi possível preparar o teste de escuta.",
}

# Mensagem final de cada tipo de tarefa cancelada pelo usuário.
_JOB_CANCELLED: dict[str, str] = {
    "analyze": "Análise cancelada. As músicas já analisadas continuam na biblioteca.",
    "demo": "Criação das músicas de exemplo cancelada.",
    "auto_plan": "Criação do mix cancelada. O mix anterior continua como estava.",
    "review": "Revisão com IA cancelada. O mix continua como estava.",
    "render": "Exportação cancelada.",
    "train": "Treino cancelado. Nenhum modelo novo foi salvo.",
    "ab_test": "Teste de escuta cancelado.",
}

# Avisos de conflito de versão do mix (ETag/If-Match → 412; mudança durante o cálculo → 409).
PLAN_STALE_412 = (
    "O mix mudou desde que esta tela foi carregada (talvez a revisão da IA tenha terminado). "
    "A versão atual foi recarregada: confira e refaça a mudança."
)
PLAN_CHANGED_409 = "O mix mudou enquanto esta mudança era calculada. Nada foi gravado: tente de novo."
PENDING_REVIEW_CONFLICT_409 = (
    "O mix mudou depois que a revisão começou. Usar a revisão descarta estas mudanças suas:"
)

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
    style_accuracy_pct: float | None,
    *,
    reviewed_examples: int = 0,
    net_agreement_pct: float | None = None,
    rule_agreement_pct: float | None = None,
    net_ci_pct: Sequence[float] | None = None,
) -> str:
    """Resumo de um treino concluído.

    Com transições revisadas avaliadas fora do treino, mostra o acordo do modelo e o da regra fixa com a
    revisão (com a margem de erro do modelo). É só indicação: com poucas revisões a margem é larga, e a
    decisão de usar o modelo deve vir do teste de escuta. Sem revisadas, mostra quanto imita a regra.
    """
    if net_agreement_pct is not None and rule_agreement_pct is not None:
        margin = ""
        if net_ci_pct is not None and len(net_ci_pct) == 2:
            margin = f" (margem: {net_ci_pct[0]:.0f}–{net_ci_pct[1]:.0f}%)"
        return (
            f"Modelo treinado: escolhe o mesmo estilo que a revisão da IA em {net_agreement_pct:.0f}%{margin} "
            f"das transições de teste; a regra fixa, em {rule_agreement_pct:.0f}%"
        )
    if reviewed_examples:
        return f"Modelo treinado com {plural(reviewed_examples, 'transição revisada', 'transições revisadas')} pela IA"
    if style_accuracy_pct is not None:
        return f"Modelo treinado: imita a regra fixa em {style_accuracy_pct:.0f}% dos exemplos de teste"
    return "Modelo treinado"


def review_conflict(n_user_changes: int) -> str:
    """Revisão terminada sobre um mix que o usuário mudou no meio do caminho: guardada, não aplicada."""
    what = plural(n_user_changes, "mudança sua", "mudanças suas") if n_user_changes else "mudanças suas"
    return (
        f"A revisão terminou, mas o mix mudou enquanto a IA trabalhava ({what}). "
        "Nada foi sobrescrito: abra a revisão para escolher o que fazer."
    )


AB_TEST_SAME_STYLE = "A regra fixa e o modelo escolhem o mesmo estilo aqui: não há o que comparar."
AB_TEST_EXHAUSTED = (
    "Todos os estilos disponíveis já foram descartados nesta transição. "
    "Recomece as sugestões ou escolha um estilo manualmente."
)
_AB_TEST_STEPS = (
    "Perguntando ao modelo e à regra fixa qual estilo usar…",
    "Ajustando as curvas das duas versões…",
    "Preparando a versão A…",
    "Preparando a versão B…",
)


def ab_test_step(step: int) -> str:
    """Progresso do teste de escuta, sem revelar qual versão é a regra e qual é o modelo."""
    return _AB_TEST_STEPS[max(0, min(step, len(_AB_TEST_STEPS) - 1))]


def job_cancelling(kind: str) -> str:
    return "Cancelando… a tarefa para no próximo ponto seguro."


def job_cancelled(kind: str, extra: Mapping[str, Any] | None = None) -> str:
    by_llm = bool(extra and extra.get("planner") == "llm")
    if kind == "auto_plan" and extra and extra.get("plan_created"):
        if by_llm:
            return "Mix da IA criado; o ajuste final foi cancelado."
        return "Mix criado; a revisão com IA foi cancelada."
    if kind == "auto_plan" and by_llm:
        return "Criação do mix com IA cancelada. O mix anterior continua como estava."
    return _JOB_CANCELLED.get(kind, "Tarefa cancelada.")


MIX_REPLACED = "O mix foi trocado por outro (as músicas não são mais as mesmas)."
OTHER_PLAN_CHANGES = "Outros detalhes do mix mudaram."


def _track_label(index: int, file: str) -> str:
    return f"Música {index + 1} ({Path(file).stem})"


def describe_plan_changes(base: MixPlan, current: MixPlan, *, limit: int = 12) -> list[str]:
    """O que mudou de `base` para `current`, em frases curtas, por música (id) e por transição (par).

    Serve para o usuário decidir o que fazer com uma revisão em conflito: ela foi calculada sobre `base`,
    e o mix atual é `current`. Índices mudam ao reordenar, por isso a comparação é por id e por par.
    """
    out: list[str] = []
    base_ids = [t.id for t in base.tracks]
    cur_ids = [t.id for t in current.tracks]
    # O planner numera as faixas por posição (t1…tN): um mix novo reaproveita os ids com outras músicas
    base_files = {t.id: str(Path(t.file)) for t in base.tracks}
    if set(base_ids) != set(cur_ids) or any(base_files[t.id] != str(Path(t.file)) for t in current.tracks):
        return [MIX_REPLACED]
    if base_ids != cur_ids:
        out.append("A ordem das músicas mudou.")

    base_tracks = {t.id: t for t in base.tracks}
    for i, t in enumerate(current.tracks):
        old = base_tracks[t.id]
        label = _track_label(i, t.file)
        if old.cue_in != t.cue_in:
            out.append(f"{label}: ponto de entrada mudou ({old.cue_in} → {t.cue_in}).")
        if old.cue_out != t.cue_out:
            out.append(f"{label}: ponto de saída mudou ({old.cue_out} → {t.cue_out}).")
        if old.pitch_shift_semitones != t.pitch_shift_semitones:
            out.append(f"{label}: tom mudou ({old.pitch_shift_semitones:+d} → {t.pitch_shift_semitones:+d}).")
        if abs(old.gain_db - t.gain_db) > 1e-6:
            out.append(f"{label}: volume mudou ({old.gain_db:+.1f} → {t.gain_db:+.1f} dB).")
        if old.fx != t.fx:
            out.append(f"{label}: efeitos mudaram.")
        if old.loops != t.loops or old.cuts != t.cuts:
            out.append(f"{label}: loops ou cortes mudaram.")

    names = {t.id: Path(t.file).stem for t in current.tracks}
    base_trs = {(tr.from_id, tr.to_id): tr for tr in base.transitions}
    cur_trs = {(tr.from_id, tr.to_id): tr for tr in current.transitions}
    for pair, tr in cur_trs.items():
        label = f"Transição {names.get(pair[0], pair[0])} → {names.get(pair[1], pair[1])}"
        old_tr = base_trs.get(pair)
        if old_tr is None:
            continue  # par novo: já coberto por "A ordem das músicas mudou"
        if old_tr.style != tr.style:
            out.append(
                f"{label}: estilo {STYLE_TITLES.get(old_tr.style, old_tr.style)} → "
                f"{STYLE_TITLES.get(tr.style, tr.style)}."
            )
        if old_tr.beats != tr.beats:
            out.append(f"{label}: duração {old_tr.beats} → {tr.beats} batidas.")
        other = (
            old_tr.tempo_ramp != tr.tempo_ramp
            or (old_tr.use_stems, old_tr.stem_mode) != (tr.use_stems, tr.stem_mode)
            or old_tr.fx_out != tr.fx_out
            or old_tr.fx_in != tr.fx_in
            or old_tr.loop_a != tr.loop_a
            or old_tr.loop_b != tr.loop_b
        )
        if other:
            out.append(f"{label}: efeitos, loops ou rampa de andamento mudaram.")
        elif old_tr.curves != tr.curves and old_tr.style == tr.style and old_tr.beats == tr.beats:
            out.append(f"{label}: curvas de volume e EQ mudaram.")

    if base.master != current.master:
        out.append("Os ajustes finais do mix (volume-alvo, pico) mudaram.")
    if base.notes != current.notes:
        out.append("As anotações do mix mudaram.")
    if len(out) > limit:
        rest = len(out) - (limit - 1)
        out = out[: limit - 1] + [f"E mais {plural(rest, 'mudança', 'mudanças')}."]
    return out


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
    if text.startswith("Renderizando trechos de áudio"):
        return "Preparando o áudio das transições para a IA ouvir…"
    if text.startswith("Enviando áudio renderizado"):
        return "A IA está ouvindo o áudio atualizado das transições…"
    if text.startswith("Iniciando revisão"):
        return "A IA começou a revisar o mix…"
    if text.startswith("Consolidando relatório"):
        return "A IA está escrevendo o resumo da revisão…"
    return None


def describe_error(exc: BaseException) -> str:
    """Explicação curta de uma exceção. Os casos conhecidos ganham uma dica do que fazer."""
    text = str(exc).strip()
    if "GEMINI_API_KEY" in text:
        return "Falta a chave GEMINI_API_KEY. Cole a chave na janela da revisão ou defina no terminal."
    if isinstance(exc, FileNotFoundError):
        name = getattr(exc, "filename", None)
        return f"Arquivo não encontrado: {name}" if name else (text or "Arquivo não encontrado.")
    if isinstance(exc, MemoryError):
        return "Faltou memória. Tente com menos músicas ou feche outros programas."
    return f"Detalhe: {text}" if text else f"Detalhe: {type(exc).__name__}"


def job_failure(kind: str, exc: BaseException, extra: Mapping[str, Any] | None = None) -> str:
    """Mensagem de erro de uma tarefa em segundo plano, como aparece no aviso da interface."""
    lead = _JOB_FAILURE_LEAD.get(kind, "A tarefa não terminou.")
    if kind == "auto_plan" and extra and extra.get("planner") == "llm":
        lead = (
            "O mix da IA foi criado, mas o ajuste final não terminou."
            if extra.get("plan_created")
            else "Não foi possível criar o mix com a IA. O mix anterior continua como estava."
        )
    return f"{lead} {describe_error(exc)}"


def compose_step(raw: str) -> str | None:
    """Traduz uma mensagem de progresso do compositor por IA ("Criar com IA").

    Devolve `None` para detalhe técnico: a interface continua no passo anterior e o texto fica só no log.
    """
    if m := _RE_REVIEW_TOOL.search(raw):
        return _COMPOSE_TOOL_STEPS.get(m.group(1), COMPOSE_FALLBACK)
    text = raw.strip()
    if text.startswith("Preparando a biblioteca"):
        return "Preparando as músicas para a IA…"
    if text.startswith("Renderizando prévias de áudio"):
        return "Preparando prévias das músicas para a IA ouvir…"
    if text.startswith("Enviando prévia de áudio"):
        return "A IA está ouvindo a prévia de uma transição…"
    if text.startswith("Iniciando composição"):
        return "A IA começou a montar o mix…"
    if text.startswith("! Envio com"):
        return "A IA está corrigindo transições que não cabiam…"
    if text.startswith("✓ Envio aceito"):
        return "O motor aceitou as escolhas da IA…"
    if text.startswith("Montando as transições"):
        return "Montando as transições que a IA escolheu…"
    return None

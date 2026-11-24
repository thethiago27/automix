"""Transforma o resultado de uma revisão por IA em exemplos de treino para a `TransitionPolicyNet`.

A IA propõe, a auditoria confere e a rede aprende: só entram transições de revisões que não pioraram
a nota do mix, cuja nota não caiu e que terminaram boas o bastante. O rótulo é o estado FINAL de cada
transição (comparando o plano recebido com o plano revisado), nunca a lista de ajustes intermediários.

Quando o estilo original veio da própria rede e a IA não o mudou, a transição fica de fora: seria a rede
aprendendo com ela mesma. Se a IA trocou o estilo escolhido pela rede, entra (é a correção que interessa).

Para cada troca de estilo fica registrado quais problemas da auditoria estavam abertos naquela transição
quando a IA fez a troca e qual deles, se algum, tem no prompt do revisor exatamente o estilo escolhido
(`PROMPT_STYLE_RULES`). Essas trocas "forçadas por bandeira" são separadas das "livres" no treino.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ..domain import MusicalKey, TrackEntry, TransitionSpec, harmonic_compatibility
from ..ml import ReviewedTransition, append_reviewed_transitions
from .audit import _resolve_path
from .models import ReviewChange, ReviewResult, style_flag_for

# Nota mínima (0..100) da transição no mix revisado para virar exemplo de treino.
DEFAULT_MIN_TRANSITION_SCORE = 70.0


def _first_style_before(changes: list[ReviewChange], pair: tuple[str, str]) -> str | None:
    """Estilo original antes da primeira troca registrada em `changes` para `pair` (útil em pares novos)."""
    for ch in changes:
        if (
            ch.pair is not None
            and tuple(ch.pair) == pair
            and ch.style_before is not None
            and ch.style_before != ch.style_after
        ):
            return ch.style_before
    return None


def _style_change_flags(
    changes: list[ReviewChange],
    pair: tuple[str, str],
    final_style: str,
) -> tuple[tuple[str, ...], str | None]:
    """Bandeiras abertas quando a IA deixou a transição `pair` no estilo final, e a que manda esse estilo.

    Olha a última mudança de estilo do par que terminou em `final_style` (as revertidas já saíram da lista).
    Sem mudança de estilo registrada, devolve `((), None)`.
    """
    for ch in reversed(changes):
        if (
            ch.pair is not None
            and tuple(ch.pair) == pair
            and ch.style_after == final_style
            and ch.style_before is not None
            and ch.style_before != ch.style_after
        ):
            codes = tuple(ch.issue_codes)
            return codes, style_flag_for(final_style, codes)
    return (), None


def reviewed_transitions_from_result(
    result: ReviewResult,
    *,
    base_dir: Path | None = None,
    min_transition_score: float = DEFAULT_MIN_TRANSITION_SCORE,
) -> list[ReviewedTransition]:
    """Transições do mix revisado que servem de exemplo de treino (lista vazia se a revisão piorou o mix)."""
    if result.initial_plan is None or result.score_after < result.score_before:
        return []

    before = {(t.from_id, t.to_id): t.score for t in result.audit_before.transitions}
    after = {(t.from_id, t.to_id): t.score for t in result.audit_after.transitions}
    initial = {(t.from_id, t.to_id): t for t in result.initial_plan.transitions}
    tracks = {t.id: t for t in result.plan.tracks}
    created_at = datetime.now(UTC).isoformat(timespec="seconds")

    out: list[ReviewedTransition] = []
    for tr in result.plan.transitions:
        pair = (tr.from_id, tr.to_id)
        score_after = after.get(pair)
        score_before = before.get(pair)
        if score_after is None or score_after < min_transition_score:
            continue
        if score_before is not None and score_after < score_before:
            continue
        init_tr = initial.get(pair)
        from_model = init_tr is not None and float(init_tr.metrics.get("style_from_model", 0.0)) >= 0.5
        if from_model and init_tr is not None and init_tr.style == tr.style:
            continue

        ea, eb = tracks[tr.from_id], tracks[tr.to_id]
        if init_tr is not None:
            orig_style: str | None = init_tr.style
            if tr.style == orig_style:
                flags, style_flag = (), None
            else:
                flags, style_flag = _style_change_flags(result.changes, pair, tr.style)
        else:
            first_before = _first_style_before(result.changes, pair)
            if first_before is not None and first_before != tr.style:
                orig_style = first_before
                flags, style_flag = _style_change_flags(result.changes, pair, tr.style)
            else:
                orig_style = None
                flags, style_flag = (), None

        ka = MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones)
        kb = MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones)
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)

        out.append(ReviewedTransition(
            file_a=str(_resolve_path(ea.file, base_dir)),
            file_b=str(_resolve_path(eb.file, base_dir)),
            analysis_a=str(_resolve_path(ea.analysis, base_dir)) if ea.analysis else None,
            analysis_b=str(_resolve_path(eb.analysis, base_dir)) if eb.analysis else None,
            cue_out_a=int(ea.cue_out),
            cue_in_b=int(eb.cue_in),
            beats=int(tr.beats),
            bpm_a=float(ea.bpm),
            bpm_b=float(eb.bpm),
            camelot_score=round(float(hm.score), 4),
            style=tr.style,
            original_style=orig_style,
            original_from_model=from_model,
            use_stems=bool(tr.use_stems),
            stem_mode=str(tr.stem_mode),
            tempo_ramp=str(tr.tempo_ramp),
            score_before=score_before,
            score_after=float(score_after),
            review_score_before=float(result.score_before),
            review_score_after=float(result.score_after),
            model_id=result.model_id,
            created_at=created_at,
            audit_flags=flags,
            style_flag=style_flag,
            flags_recorded=True,
        ))
    return out


# (estilo que o AutoMix escolheria na janela, veio do modelo embutido) para uma transição do plano final;
# None quando faltam as análises das faixas.
EngineStyleFn = Callable[[TrackEntry, TrackEntry, TransitionSpec], "tuple[str, bool] | None"]


def composed_transitions_for_training(
    result: ReviewResult,
    *,
    engine_style: EngineStyleFn,
    base_dir: Path | None = None,
    min_transition_score: float = DEFAULT_MIN_TRANSITION_SCORE,
) -> list[ReviewedTransition]:
    """Exemplos de um mix composto pela IA ("Criar com IA") e depois ajustado pela revisão (`result`).

    Um registro por transição FINAL que terminou com nota mínima e não piorou no ajuste. O rótulo é o estilo
    final; `original_style` é o que o AutoMix escolheria na mesma janela final (regra completa + modelo
    embutido), então só ensina o modelo onde a IA discordou dele. Se o ajuste trocou o estilo por uma bandeira
    da auditoria, a troca fica marcada como forçada (fora do modelo, como nas revisões).
    """
    if result.initial_plan is None:
        return []
    before = {(t.from_id, t.to_id): t.score for t in result.audit_before.transitions}
    after = {(t.from_id, t.to_id): t.score for t in result.audit_after.transitions}
    composed = {(t.from_id, t.to_id): t for t in result.initial_plan.transitions}
    tracks = {t.id: t for t in result.plan.tracks}
    created_at = datetime.now(UTC).isoformat(timespec="seconds")

    out: list[ReviewedTransition] = []
    for tr in result.plan.transitions:
        pair = (tr.from_id, tr.to_id)
        score_after = after.get(pair)
        score_before = before.get(pair)
        if score_after is None or score_after < min_transition_score:
            continue
        if score_before is not None and score_after < score_before:
            continue
        ea, eb = tracks[tr.from_id], tracks[tr.to_id]
        engine = engine_style(ea, eb, tr)
        if engine is None:
            continue
        orig_style, from_model = engine
        comp_tr = composed.get(pair)
        if comp_tr is not None and comp_tr.style != tr.style:
            flags, style_flag = _style_change_flags(result.changes, pair, tr.style)
        else:
            flags, style_flag = (), None

        ka = MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones)
        kb = MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones)
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)
        out.append(ReviewedTransition(
            file_a=str(_resolve_path(ea.file, base_dir)),
            file_b=str(_resolve_path(eb.file, base_dir)),
            analysis_a=str(_resolve_path(ea.analysis, base_dir)) if ea.analysis else None,
            analysis_b=str(_resolve_path(eb.analysis, base_dir)) if eb.analysis else None,
            cue_out_a=int(ea.cue_out),
            cue_in_b=int(eb.cue_in),
            beats=int(tr.beats),
            bpm_a=float(ea.bpm),
            bpm_b=float(eb.bpm),
            camelot_score=round(float(hm.score), 4),
            style=tr.style,
            original_style=orig_style,
            original_from_model=bool(from_model),
            use_stems=bool(tr.use_stems),
            stem_mode=str(tr.stem_mode),
            tempo_ramp=str(tr.tempo_ramp),
            score_before=score_before,
            score_after=float(score_after),
            review_score_before=float(result.score_before),
            review_score_after=float(result.score_after),
            model_id=result.model_id,
            created_at=created_at,
            audit_flags=flags,
            style_flag=style_flag,
            flags_recorded=True,
            source="llm_compose",
        ))
    return out


def record_review_for_training(
    result: ReviewResult,
    dataset_path: str | Path,
    *,
    base_dir: Path | None = None,
    min_transition_score: float = DEFAULT_MIN_TRANSITION_SCORE,
) -> list[ReviewedTransition]:
    """Grava no `.jsonl` as transições aprovadas desta revisão e devolve as que foram gravadas."""
    examples = reviewed_transitions_from_result(
        result, base_dir=base_dir, min_transition_score=min_transition_score,
    )
    append_reviewed_transitions(dataset_path, examples)
    return examples

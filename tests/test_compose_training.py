"""Sinal fraco do modo "Criar com IA": a escolha final da IA × o que o AutoMix escolheria na mesma janela."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from automix.ml import ReviewedTransition, append_reviewed_transitions, load_reviewed_transitions
from automix.ml.review_dataset import DATASET_VERSION
from automix.ml.style_learner import SOURCE_WEIGHTS, collect_preferences
from automix.planner import AutoMixPlanner, PlanOptions
from automix.planner.auto import engine_style_for_window
from automix.reviewer import ReviewChange, ReviewResult, ReviewSession, composed_transitions_for_training
from tests.test_planner_directives import engine_directives
from tests.test_planner_golden import _long4


def _composed(tmp_path: Path):
    """Mix "da IA" sobre faixas sintéticas: as decisões do motor, com o estilo da transição #1 trocado."""
    lib = [dataclasses.replace(a, file=str(tmp_path / Path(a.file).name)) for a in _long4()]
    opts = PlanOptions(ddsp_steps=2, energy_arc="keep_order")
    engine = AutoMixPlanner(dataclasses.replace(opts, dry_run=True)).plan(lib)
    d = engine_directives(engine, origin="llm")
    wanted = "echo_out" if engine.transitions[0].style != "echo_out" else "filter_sweep"
    d.choices[0] = dataclasses.replace(d.choices[0], style=wanted)
    plan = AutoMixPlanner(opts).plan(lib, directives=d)
    return lib, opts, plan, engine.transitions[0].style, wanted


def _result(plan, analyses, *, changes=None, after_plan=None) -> ReviewResult:
    s = ReviewSession(plan, analyses, ddsp_steps=10)
    final = after_plan or s.plan
    return ReviewResult(
        plan=final, model_id="fake", verdict="approved", summary="ok", highlights=[],
        remaining_recommendations=[], score_before=s.initial_audit.overall_score,
        score_after=s.current_audit.overall_score, audit_before=s.initial_audit, audit_after=s.current_audit,
        changes=list(changes or []), turns_used=1, usage={}, notes_added=[], initial_plan=s.initial_plan,
    )


def _engine_fn(lib, opts):
    by_name = {Path(a.file).name: a for a in lib}

    def fn(ea, eb, tr):
        return engine_style_for_window(
            by_name[Path(ea.file).name], by_name[Path(eb.file).name], ea.cue_out, eb.cue_in, tr.beats,
            options=opts, shift_a=ea.pitch_shift_semitones, shift_b=eb.pitch_shift_semitones,
        )

    return fn


def test_one_row_per_final_transition_compared_with_the_engine_choice(tmp_path: Path) -> None:
    lib, opts, plan, engine_style, wanted = _composed(tmp_path)
    analyses = {a.file: a for a in lib}
    res = _result(plan, analyses)
    rows = composed_transitions_for_training(res, engine_style=_engine_fn(lib, opts), min_transition_score=0.0)
    assert len(rows) == len(plan.transitions)
    assert all(r.source == "llm_compose" and r.flags_recorded for r in rows)
    first = rows[0]
    assert (first.style, first.original_style) == (wanted, engine_style)
    assert first.style_changed and first.label_origin == "free"
    # Onde a IA concordou com o motor, o registro existe mas não ensina nada (estilo igual)
    assert all(not r.style_changed for r in rows[1:])


def test_a_polish_swap_under_an_audit_flag_is_marked_forced(tmp_path: Path) -> None:
    lib, opts, plan, _, wanted = _composed(tmp_path)
    analyses = {a.file: a for a in lib}
    s = ReviewSession(plan, analyses, ddsp_steps=10)
    assert s.update_transition(0, reason="graves", style="bass_swap", reoptimize_ddsp=False)["ok"]
    change = s.changes[-1].model_copy(update={"issue_codes": ["BASS_CLASH_HIGH"]})
    res = _result(plan, analyses, changes=[change], after_plan=s.plan)
    rows = composed_transitions_for_training(res, engine_style=_engine_fn(lib, opts), min_transition_score=0.0)
    first = rows[0]
    assert first.style == "bass_swap" and first.style_flag == "BASS_CLASH_HIGH"
    if first.style_changed:
        assert first.label_origin == "forced"
    assert isinstance(change, ReviewChange)


def test_low_or_worsened_transitions_are_left_out(tmp_path: Path) -> None:
    lib, opts, plan, _, _ = _composed(tmp_path)
    res = _result(plan, {a.file: a for a in lib})
    assert composed_transitions_for_training(res, engine_style=_engine_fn(lib, opts), min_transition_score=101.0) == []
    worse = res.audit_after.model_copy(update={
        "transitions": [t.model_copy(update={"score": t.score - 5.0}) for t in res.audit_after.transitions],
    })
    res_worse = dataclasses.replace(res, audit_after=worse)
    fn = _engine_fn(lib, opts)
    assert composed_transitions_for_training(res_worse, engine_style=fn, min_transition_score=0.0) == []
    # Sem as análises de uma faixa, não dá para saber o que o motor escolheria: fica de fora
    assert composed_transitions_for_training(res, engine_style=lambda *a: None, min_transition_score=0.0) == []


def test_compose_rows_are_a_weak_ai_signal_for_the_builtin_model(tmp_path: Path) -> None:
    lib, opts, plan, engine_style, wanted = _composed(tmp_path)
    res = _result(plan, {a.file: a for a in lib})
    rows = composed_transitions_for_training(res, engine_style=_engine_fn(lib, opts), min_transition_score=0.0)
    reviews = tmp_path / "reviewed_transitions.jsonl"
    append_reviewed_transitions(reviews, rows)
    prefs, stats = collect_preferences(
        listening_path=tmp_path / "none.jsonl", reviews_path=reviews, edits_path=tmp_path / "none2.jsonl",
        analyses=lib,
    )
    assert stats.reviews == 1
    assert [(p.winner, p.loser, p.source, p.weight) for p in prefs] == [
        (wanted, engine_style, "ai_review", SOURCE_WEIGHTS["ai_review"]),
    ]


def test_source_roundtrips_and_v2_rows_default_to_review(tmp_path: Path) -> None:
    ex = ReviewedTransition(
        file_a="/a.wav", file_b="/b.wav", cue_out_a=64, cue_in_b=0, beats=16, bpm_a=124.0, bpm_b=124.0,
        camelot_score=1.0, style="echo_out", original_style="bass_swap", source="llm_compose",
    )
    raw = json.loads(ex.to_json())
    assert raw["v"] == DATASET_VERSION == 3 and raw["source"] == "llm_compose"
    assert ReviewedTransition.from_dict(raw).source == "llm_compose"
    v2 = {k: v for k, v in raw.items() if k != "source"} | {"v": 2}
    assert ReviewedTransition.from_dict(v2).source == "review"
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(v2) + "\n" + ex.to_json() + "\n", encoding="utf-8")
    assert [r.source for r in load_reviewed_transitions(path)] == ["llm_compose"]  # a mais recente da janela

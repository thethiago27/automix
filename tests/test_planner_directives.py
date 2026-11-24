"""Diretivas do planner: decisões tomadas fora do motor (ex.: pela IA) executadas pelo mesmo laço do motor."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from automix.domain import AutomationCurves, MixPlan
from automix.io import dump_mixplan
from automix.planner import AutoMixPlanner, PlanOptions, select_cue_pair
from automix.planner.auto import choice_problem, engine_style_for_window
from automix.planner.cue_selector import evaluate_cue_pair, rank_cue_pairs
from automix.planner.directives import PlanDirectiveError, PlanDirectives, TransitionChoice
from tests.test_planner_golden import _cases, _learned_model, _long4, _short3, plan_summary


def engine_directives(plan: MixPlan, *, origin: str | None = None) -> PlanDirectives:
    """As decisões que o próprio motor tomou neste plano, escritas como diretivas."""
    choices = {
        i: TransitionChoice(
            cue_out_a=plan.tracks[i].cue_out,
            cue_in_b=plan.tracks[i + 1].cue_in,
            beats=tr.beats,
            style=tr.style,
            mashup=tr.stem_mode == "vocal_mashup_a",
        )
        for i, tr in enumerate(plan.transitions)
    }
    return PlanDirectives(
        order=[t.file for t in plan.tracks], choices=choices, first_cue_in=plan.tracks[0].cue_in, origin=origin,
    )


def _build(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra):
    import automix.planner.auto as auto_mod

    tracks_fn, opts_fn, neural = _cases()[name]
    lib = tracks_fn()
    if neural:
        monkeypatch.setattr(auto_mod, "_demucs_available", lambda: True)
    return lib, PlanOptions(ddsp_steps=4, **{**opts_fn(lib, tmp_path), **extra})


def test_rank_puts_the_selector_choice_first_and_keeps_every_candidate() -> None:
    lib = _long4()
    for a, b in zip(lib, lib[1:]):
        for kw in (
            dict(mix_mode="club", creativity="club"),
            dict(mix_mode="festival", creativity="festival", requested_beats=16),
            dict(mix_mode="quick_mix", creativity="subtle", min_cue_in_a=48, min_drop_sustain_until=96),
        ):
            ranked = rank_cue_pairs(a, b, 1.0, **kw)  # type: ignore[arg-type]
            assert ranked[0] == select_cue_pair(a, b, 1.0, **kw)  # type: ignore[arg-type]
            assert all(x.score >= y.score for x, y in zip(ranked[1:], ranked[2:]))
            assert len({(c.cue_out_a, c.cue_in_b) for c in ranked}) >= 2


def test_evaluate_measures_the_same_window_as_the_selector() -> None:
    a, b = _long4()[:2]
    best = select_cue_pair(a, b, 1.0, mix_mode="club", creativity="club")
    ev = evaluate_cue_pair(a, b, best.cue_out_a, best.cue_in_b, best.transition_beats, mix_mode="club")
    for f in ("vocal_overlap", "harmonic_clash", "energy_jump", "archetype", "tiv_similarity", "transition_beats"):
        assert getattr(ev, f) == getattr(best, f), f


@pytest.mark.parametrize(
    "name",
    sorted(n for n in _cases() if n not in ("learned_preference", "policy_const_bass_festival")),
)
def test_directives_equal_to_engine_decisions_rebuild_the_same_plan(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib, opts = _build(name, tmp_path, monkeypatch, dry_run=True)
    engine = AutoMixPlanner(opts).plan(lib)
    directed = AutoMixPlanner(opts).plan(list(reversed(lib)), directives=engine_directives(engine))
    assert plan_summary(directed) == plan_summary(engine)


def test_identity_holds_with_real_ddsp_curves_too() -> None:
    lib = _long4()
    opts = PlanOptions(ddsp_steps=4, energy_arc="keep_order", creativity="festival")
    engine = AutoMixPlanner(opts).plan(lib)
    directed = AutoMixPlanner(opts).plan(lib, directives=engine_directives(engine))
    assert dump_mixplan(directed) == dump_mixplan(engine)


def test_a_learned_style_given_as_directive_drops_only_the_model_provenance() -> None:
    lib = _short3()
    opts = PlanOptions(ddsp_steps=2, dry_run=True, style_model=_learned_model(lib))
    engine = AutoMixPlanner(opts).plan(lib)
    assert engine.transitions[0].metrics["style_from_model"] == 1.0
    directed = AutoMixPlanner(opts).plan(lib, directives=engine_directives(engine))
    assert [tr.style for tr in directed.transitions] == [tr.style for tr in engine.transitions]
    assert all(tr.metrics["style_from_model"] == 0.0 for tr in directed.transitions)
    assert not any("Modelo embutido" in n for n in directed.notes)


def test_engine_style_for_window_is_the_planner_decision_without_rotation() -> None:
    # `subtle` desliga a rotação de variedade; sem Demucs não há mashup: o estilo do plano é a decisão da janela
    for lib, extra in ((_long4(), {}), (_short3(), {}), (_short3(), {"style_model": _learned_model(_short3())})):
        opts = PlanOptions(ddsp_steps=2, dry_run=True, creativity="subtle", **extra)
        plan = AutoMixPlanner(opts).plan(lib)
        by_file = {t.file: t for t in lib}
        for i, tr in enumerate(plan.transitions):
            ea, eb = plan.tracks[i], plan.tracks[i + 1]
            style, learned = engine_style_for_window(
                by_file[ea.file], by_file[eb.file], ea.cue_out, eb.cue_in, tr.beats, options=opts,
                shift_a=ea.pitch_shift_semitones, shift_b=eb.pitch_shift_semitones,
            )
            assert style == tr.style
            assert learned == (tr.metrics["style_from_model"] == 1.0)


def test_llm_origin_marks_the_plan_and_keeps_the_llm_style() -> None:
    lib = _long4()
    opts = PlanOptions(ddsp_steps=2, dry_run=True, energy_arc="keep_order")
    engine = AutoMixPlanner(opts).plan(lib)
    d = engine_directives(engine, origin="llm")
    wanted = "echo_out" if engine.transitions[1].style != "echo_out" else "filter_sweep"
    d.choices[1] = dataclasses.replace(d.choices[1], style=wanted)
    plan = AutoMixPlanner(opts).plan(lib, directives=d)
    assert plan.transitions[1].style == wanted
    assert plan.transitions[1].fx_out is not None  # o motor põe o FX do estilo, como sempre
    assert all(tr.metrics["style_from_llm"] == 1.0 and tr.metrics["style_from_model"] == 0.0
               for tr in plan.transitions)
    assert plan.notes[0].startswith("Setlist escolhido pela IA")


def test_infeasible_choice_raises_in_strict_mode_and_falls_back_otherwise() -> None:
    lib = _long4()
    opts = PlanOptions(ddsp_steps=2, dry_run=True, energy_arc="keep_order")
    engine = AutoMixPlanner(opts).plan(lib)
    d = engine_directives(engine, origin="llm")
    # Saída de A na transição 2 antes de A estar livre (entrada + transição anterior)
    d.choices[1] = dataclasses.replace(d.choices[1], cue_out_a=engine.tracks[1].cue_in + 4)
    with pytest.raises(PlanDirectiveError) as err:
        AutoMixPlanner(opts).plan(lib, directives=d)
    assert err.value.index == 1 and "cedo demais" in err.value.message

    planner = AutoMixPlanner(opts)
    plan = planner.plan(lib, directives=d, strict=False)
    plan.validate()
    assert [i for i, _ in planner.fallbacks] == [1]
    assert "style_from_llm" not in plan.transitions[1].metrics
    assert plan.transitions[0].metrics["style_from_llm"] == 1.0
    assert any(n.startswith("[IA] O motor completou a transição #2") for n in plan.notes)


def test_choice_problem_explains_each_rule() -> None:
    a, b = _long4()[:2]
    ok = TransitionChoice(cue_out_a=200, cue_in_b=0, beats=16, style="bass_swap")
    assert choice_problem(a, b, ok, min_cue_in_a=0) is None
    assert "passa do fim" in str(choice_problem(a, b, dataclasses.replace(ok, cue_out_a=999), 0))
    assert "cedo demais" in str(choice_problem(a, b, dataclasses.replace(ok, cue_out_a=40), 32))
    assert "até o fim de B" in str(choice_problem(a, b, dataclasses.replace(ok, cue_in_b=220), 0))
    assert "curto demais" in str(choice_problem(a, b, dataclasses.replace(ok, beats=2), 0))


def test_mashup_only_when_requested_and_when_it_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib, opts = _build("mashup_neural", tmp_path, monkeypatch, dry_run=True)
    engine = AutoMixPlanner(opts).plan(lib)
    assert engine.transitions[0].stem_mode == "vocal_mashup_a"

    # A mesma janela sem pedir mashup: a IA decide, o motor não converte sozinho
    d = engine_directives(engine, origin="llm")
    d.choices[0] = dataclasses.replace(d.choices[0], style="bass_swap", mashup=False)
    plain = AutoMixPlanner(opts).plan(lib, directives=d)
    assert plain.transitions[0].stem_mode != "vocal_mashup_a"

    # Pedido onde não cabe (8 batidas é virada curta para mashup): erro no modo estrito
    short = dataclasses.replace(d.choices[0], beats=8, mashup=True)
    d.choices[0] = short
    with pytest.raises(PlanDirectiveError, match="mashup"):
        AutoMixPlanner(opts).plan(lib, directives=d)


def test_order_must_be_a_permutation_of_the_set() -> None:
    lib = _short3()
    opts = PlanOptions(ddsp_steps=2, dry_run=True)
    with pytest.raises(ValueError, match="exatamente uma vez"):
        AutoMixPlanner(opts).plan(lib, directives=PlanDirectives(order=[lib[0].file, lib[0].file, lib[1].file]))


def test_dry_run_keeps_every_decision_and_skips_the_optimizer() -> None:
    lib = _long4()
    full = AutoMixPlanner(PlanOptions(ddsp_steps=4, energy_arc="keep_order")).plan(lib)
    dry = AutoMixPlanner(PlanOptions(ddsp_steps=4, energy_arc="keep_order", dry_run=True)).plan(lib)
    assert plan_summary(dry) == plan_summary(full)
    assert all(tr.curves == AutomationCurves.equal_power(33) for tr in dry.transitions)

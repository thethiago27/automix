"""Modelo de estilo embutido (`automix.ml.style_learner`): começa igual à regra e aprende com o usuário."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from automix.domain import TRANSITION_STYLES
from automix.ml.style_learner import (
    N_FEATURES,
    OVERRIDE_PROBABILITY,
    SOURCE_WEIGHTS,
    StyleLearner,
    StylePreference,
    StylePreferenceModel,
    collect_preferences,
    fit_style_model,
    transition_features,
    vote_pairs,
    window_measures,
)
from automix.ml.trainer import infer_acoustic_style_target, rule_style_for_window
from tests.test_reviewer import _make_synthetic_analysis

_TRAIT_SIZES = (3, 3, 3, 3, 2, 3)


def _z(bins: tuple[int, ...]) -> np.ndarray:
    z = np.zeros(N_FEATURES)
    offset = 0
    for b, n in zip(bins, _TRAIT_SIZES, strict=True):
        z[offset + b] = 1.0
        offset += n
    return z


_X = _z((0, 0, 2, 1, 1, 2))  # a virada votada nos testes abaixo


def _pref(winner: str, loser: str, z: np.ndarray = _X, weight: float = 1.0) -> StylePreference:
    return StylePreference(winner, loser, z, weight, "ab_vote")  # type: ignore[arg-type]


def test_empty_model_always_keeps_the_rule_style() -> None:
    model = StylePreferenceModel.empty()
    for bins in ((0, 0, 0, 0, 0, 0), (2, 2, 2, 2, 1, 2), (1, 0, 2, 1, 1, 0)):
        for rule in TRANSITION_STYLES:
            assert model.decide(_z(bins), rule) == rule
    # Sem preferências o ajuste também devolve o modelo vazio
    assert fit_style_model([]).is_empty


def test_one_vote_flips_that_window_and_very_similar_ones_only() -> None:
    model = fit_style_model([_pref("echo_out", "bass_swap")])
    assert model.win_probability("echo_out", "bass_swap", _X) >= OVERRIDE_PROBABILITY
    assert model.decide(_X, "bass_swap") == "echo_out"
    # Divide 4 dos 6 traços: muito parecida, também troca
    assert model.decide(_z((0, 0, 2, 1, 0, 0)), "bass_swap") == "echo_out"
    # Divide 3 ou menos: continua com a regra
    for bins in ((0, 0, 2, 0, 0, 0), (0, 0, 0, 0, 0, 0), (2, 2, 0, 0, 0, 0)):
        assert int(_z(bins) @ _X) <= 3
        assert model.decide(_z(bins), "bass_swap") == "bass_swap"


def test_a_single_vote_does_not_override_a_style_it_never_compared() -> None:
    model = fit_style_model([_pref("echo_out", "bass_swap")])
    assert model.win_probability("echo_out", "loop_out_blend", _X) < OVERRIDE_PROBABILITY
    assert model.decide(_X, "loop_out_blend") == "loop_out_blend"


def test_contradictory_votes_cancel_out() -> None:
    model = fit_style_model([_pref("echo_out", "bass_swap"), _pref("bass_swap", "echo_out")])
    assert abs(model.win_probability("echo_out", "bass_swap", _X) - 0.5) < 1e-6
    assert model.decide(_X, "bass_swap") == "bass_swap"


def test_neither_plus_chosen_style_beats_both_rejected_and_takes_over() -> None:
    # "Nenhuma" com B. Flame → Sexistential: rejeitou loop_out_blend e riser_drop_swap, usaria filter_sweep
    model = fit_style_model([_pref("filter_sweep", "loop_out_blend"), _pref("filter_sweep", "riser_drop_swap")])
    u = model.strengths(_X)
    idx = {s: i for i, s in enumerate(TRANSITION_STYLES)}
    assert u[idx["filter_sweep"]] > u[idx["loop_out_blend"]] and u[idx["filter_sweep"]] > u[idx["riser_drop_swap"]]
    assert model.decide(_X, "loop_out_blend") == "filter_sweep"
    assert model.decide(_X, "riser_drop_swap") == "filter_sweep"
    # Um estilo que não estava no teste continua: filter_sweep nunca ganhou dele diretamente
    assert model.win_probability("filter_sweep", "bass_swap", _X) >= OVERRIDE_PROBABILITY
    assert model.decide(_X, "bass_swap") == "bass_swap"


def test_strength_by_transitivity_alone_never_replaces_the_rule() -> None:
    # Como nas revisões reais do set2: muitas vezes "Troca de graves ganha de Mistura longa/Filtro"
    contexts = [_z((0, 0, 2, 1, 1, 2)), _z((0, 1, 2, 1, 0, 2)), _z((1, 0, 2, 2, 1, 1)), _z((0, 0, 1, 1, 1, 2))]
    prefs = [_pref("bass_swap", loser, z) for z in contexts for loser in ("eq_blend", "filter_sweep")]
    model = fit_style_model(prefs)
    for z in contexts:
        assert model.win_probability("bass_swap", "drop_swap", z) >= OVERRIDE_PROBABILITY  # forte em geral...
        assert model.decide(z, "drop_swap") == "drop_swap"  # ...mas nunca ganhou de drop_swap: a regra fica
        assert model.decide(z, "eq_blend") == "bass_swap"  # onde ganhou diretamente, troca


def test_fit_is_deterministic_and_survives_a_round_trip() -> None:
    prefs = [_pref("echo_out", "bass_swap"), _pref("filter_sweep", "echo_out", _z((1, 1, 1, 1, 0, 1)), 0.5)]
    m1, m2 = fit_style_model(prefs), fit_style_model(prefs)
    assert np.allclose(m1.bias, m2.bias) and np.allclose(m1.weights, m2.weights)
    m3 = StylePreferenceModel.from_dict(json.loads(json.dumps(m1.to_dict())))
    assert np.allclose(m1.strengths(_X), m3.strengths(_X), atol=1e-5)
    assert m3.n_preferences == 2
    assert m3.observed == m1.observed == {("echo_out", "bass_swap"), ("filter_sweep", "echo_out")}


def test_challenger_samples_ties_and_respects_exclusions() -> None:
    empty = StylePreferenceModel.empty()
    seen = {empty.challenger(_X, "bass_swap", rng=random.Random(seed)) for seed in range(60)}
    assert "bass_swap" not in seen and len(seen) > 3  # sem dados: sorteio entre as outras
    only = empty.challenger(_X, "bass_swap", exclude=[s for s in TRANSITION_STYLES if s != "echo_out"])
    assert only == "echo_out"
    assert empty.challenger(_X, "bass_swap", exclude=TRANSITION_STYLES) is None
    # Com preferência, a alternativa é o estilo mais forte (sem sorteio)
    model = fit_style_model([_pref("filter_sweep", "loop_out_blend"), _pref("filter_sweep", "riser_drop_swap")])
    assert model.challenger(_X, "loop_out_blend", rng=random.Random(1)) == "filter_sweep"


def test_window_measures_are_the_measures_the_rule_uses() -> None:
    a = _make_synthetic_analysis("/lib/wm_a.wav", bpm=124.0, key_str="8A", vocal_level=0.6, energy=0.5)
    b = _make_synthetic_analysis("/lib/wm_b.wav", bpm=126.0, key_str="9A", vocal_level=0.5, energy=0.9)
    for cue_out, cue_in, beats in ((60, 0, 16), (48, 8, 8), (64, 16, 32)):
        m = window_measures(a, b, cue_out, cue_in, beats, bpm_a=124.0, bpm_b=126.0, camelot_score=0.9)
        assert infer_acoustic_style_target(
            124.0, 126.0, m.vocal_overlap, m.perc_avg, m.energy_jump, has_loop_out=m.has_loop_out,
        ) == rule_style_for_window(a, b, cue_out, cue_in, beats, bpm_a=124.0, bpm_b=126.0)
        z = m.features()
        assert z.shape == (N_FEATURES,) and z.sum() == 6.0


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _window(fa: str, fb: str, **kw) -> dict:
    return {"file_a": fa, "file_b": fb, "cue_out_a": 60, "cue_in_b": 0, "beats": 16,
            "bpm_a": 124.0, "bpm_b": 126.0, "camelot_score": 0.9, **kw}


def test_collect_preferences_reads_all_three_sources(tmp_path: Path) -> None:
    a = _make_synthetic_analysis("/lib/cp_a.wav", bpm=124.0, key_str="8A", vocal_level=0.6)
    b = _make_synthetic_analysis("/lib/cp_b.wav", bpm=126.0, key_str="9A", vocal_level=0.5)
    td = tmp_path / "training"
    _write_jsonl(td / "listening_tests.jsonl", [
        # v1 (regra × rede): a rede venceu → eq_blend ≻ loop_out_blend
        {"v": 1, **_window(a.file, b.file), "rule_style": "loop_out_blend", "net_style": "eq_blend",
         "a_is": "net", "choice": "a", "winner": "net"},
        {"v": 1, **_window(a.file, b.file), "rule_style": "loop_out_blend", "net_style": "backspin_cut",
         "a_is": "rule", "choice": "same", "winner": "tie"},
        # "Nenhuma" sem estilo escolhido: registrado, não ensina
        {"v": 2, **_window(a.file, b.file), "rule_style": "loop_out_blend", "net_style": "riser_drop_swap",
         "winner": "neither", "rejected_styles": ["loop_out_blend", "riser_drop_swap"], "preferred_style": None},
        # v3 (modelo embutido): "Nenhuma" + filter_sweep, traços já gravados
        {"v": 3, **_window(a.file, b.file), "current_style": "backspin_cut", "alt_style": "bass_swap",
         "winner": "neither", "positive_style": "filter_sweep",
         "rejected_styles": ["backspin_cut", "bass_swap"], "preferred_style": "filter_sweep",
         "features": _X.tolist(), "features_version": 1},
        {"v": 1, "winner": "net"},  # linha inválida (sem estilos)
    ])
    _write_jsonl(td / "style_edits.jsonl", [
        {"v": 1, **_window(a.file, b.file), "from_style": "backspin_cut", "to_style": "echo_out"},
        {"v": 1, **_window(a.file, b.file), "from_style": "echo_out", "to_style": "echo_out"},  # sem troca
    ])
    _write_jsonl(td / "reviewed_transitions.jsonl", [
        # Revisão antiga da mesma janela: a mais recente (logo abaixo) prevalece
        {"v": 2, **_window(a.file, b.file), "score_after": 90.0, "style": "echo_out",
         "original_style": "backspin_cut", "flags_recorded": True},
        {"v": 2, **_window(a.file, b.file), "score_after": 90.0, "style": "bass_swap",
         "original_style": "backspin_cut", "flags_recorded": True},
        {"v": 2, **_window(a.file, b.file, cue_out_a=56), "score_after": 90.0, "style": "bass_swap",
         "original_style": "echo_out", "style_flag": "BASS_CLASH_X", "flags_recorded": True},  # forçada: fora
        {"v": 2, **_window(a.file, b.file, cue_out_a=52), "score_after": 90.0, "style": "bass_swap",
         "original_style": "bass_swap"},  # sem troca: fora
    ])

    prefs, stats = collect_preferences(
        listening_path=td / "listening_tests.jsonl", reviews_path=td / "reviewed_transitions.jsonl",
        edits_path=td / "style_edits.jsonl", analyses=[a, b],
    )
    got = sorted((p.source, p.winner, p.loser, p.weight) for p in prefs)
    assert got == sorted([
        ("ab_vote", "eq_blend", "loop_out_blend", SOURCE_WEIGHTS["ab_vote"]),
        ("ab_vote", "filter_sweep", "backspin_cut", SOURCE_WEIGHTS["ab_vote"]),
        ("ab_vote", "filter_sweep", "bass_swap", SOURCE_WEIGHTS["ab_vote"]),
        ("manual_edit", "echo_out", "backspin_cut", SOURCE_WEIGHTS["manual_edit"]),
        ("ai_review", "bass_swap", "backspin_cut", SOURCE_WEIGHTS["ai_review"]),
    ])
    assert (stats.votes, stats.votes_total, stats.edits, stats.reviews, stats.skipped) == (2, 4, 1, 1, 0)
    # Os traços gravados no v3 são usados como estão; os outros são recalculados das análises
    v3 = next(p for p in prefs if p.loser == "bass_swap" and p.source == "ab_vote")
    assert np.array_equal(v3.features, _X)
    expected = window_measures(a, b, 60, 0, 16, bpm_a=124.0, bpm_b=126.0, camelot_score=0.9).features()
    assert np.array_equal(next(p for p in prefs if p.source == "manual_edit").features, expected)

    # Sem a análise das músicas, a linha é contada como pulada (e não derruba o ajuste)
    _, stats2 = collect_preferences(
        listening_path=td / "listening_tests.jsonl", reviews_path=td / "reviewed_transitions.jsonl",
        edits_path=td / "style_edits.jsonl", analyses=[],
    )
    assert stats2.skipped == 3 and stats2.votes == 1


def test_vote_pairs_reads_every_record_version() -> None:
    assert vote_pairs({"v": 1, "rule_style": "bass_swap", "net_style": "echo_out", "winner": "rule",
                       "file_a": "/a", "file_b": "/b", "cue_out_a": 8, "cue_in_b": 0, "beats": 8}) == [
        ("bass_swap", "echo_out")]
    assert vote_pairs({"v": 3, "positive_style": None, "rejected_styles": ["bass_swap"]}) == []
    assert vote_pairs({"v": 1, "winner": "rule"}) is None


def test_learner_refits_resets_without_deleting_and_reloads(tmp_path: Path) -> None:
    a = _make_synthetic_analysis("/lib/sl_a.wav", bpm=124.0, key_str="8A", vocal_level=0.6)
    b = _make_synthetic_analysis("/lib/sl_b.wav", bpm=126.0, key_str="9A", vocal_level=0.5)
    td = tmp_path / "training"
    vote = {"v": 3, **_window(a.file, b.file), "winner": "alt", "positive_style": "echo_out",
            "rejected_styles": ["bass_swap"]}
    _write_jsonl(td / "listening_tests.jsonl", [vote])

    learner = StyleLearner(td)
    assert learner.model().is_empty
    model = learner.refit([a, b])
    assert not model.is_empty and learner.summary()["votes"] == 1
    assert learner.summary()["recent"][0] == {"winner": "echo_out", "loser": "bass_swap", "source": "ab_vote"}

    # Reabrir o app usa o ajuste salvo enquanto as fontes não mudam
    again = StyleLearner(td)
    assert np.allclose(again.model().strengths(_X), model.strengths(_X), atol=1e-5)

    # Recomeçar do zero: nada é apagado, as linhas antigas só deixam de contar
    learner.reset()
    assert learner.model().is_empty and learner.summary()["votes"] == 0
    assert (td / "listening_tests.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert learner.refit([a, b]).is_empty

    # Um voto novo depois do recomeço volta a ensinar
    _write_jsonl(td / "listening_tests.jsonl", [vote])
    assert learner.refit([a, b]).n_preferences == 1
    assert StyleLearner(td).summary()["votes"] == 1

    # Troca à mão confirmada na exportação entra como fonte própria (inclui crossfade)
    learner.record_edit({**_window(a.file, b.file), "from_style": "bass_swap", "to_style": "crossfade"})
    assert learner.refit([a, b]).n_preferences == 2 and learner.summary()["edits"] == 1

    # Cache salvo com lista antiga de estilos (ex.: 10 estilos antes de `crossfade`) refaz o ajuste ao abrir
    state_path = td / StyleLearner.STATE_FILE
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    saved["model"]["styles"] = [s for s in TRANSITION_STYLES if s != "crossfade"]
    state_path.write_text(json.dumps(saved), encoding="utf-8")
    migrated = StyleLearner(td)
    assert migrated.model().is_empty  # cache desatualizado é descartado
    refitted = migrated.ensure_fitted([a, b])
    assert refitted.n_preferences == 2
    assert ("crossfade", "bass_swap") in refitted.observed


# --- Planner: começa igual à regra e usa o que foi aprendido ---


def _planner_library():
    from tests.test_ml_and_planner import _make_track

    return [
        _make_track("/lib/pl_a.wav", 122.0, "8A", 0.45, vocal_in_outro=0.6),
        _make_track("/lib/pl_b.wav", 125.0, "9A", 0.70, vocal_in_intro=0.5),
        _make_track("/lib/pl_c.wav", 128.0, "10A", 0.85),
    ]


def _plan_summary(plan) -> list[tuple]:
    return [(t.file, t.cue_in, t.cue_out) for t in plan.tracks] + [(tr.style, tr.beats) for tr in plan.transitions]


def test_planner_with_an_empty_learner_is_exactly_the_rule() -> None:
    from automix.planner import AutoMixPlanner, PlanOptions

    lib = _planner_library()
    rule_plan = AutoMixPlanner(PlanOptions(ddsp_steps=10)).plan(lib)
    empty_plan = AutoMixPlanner(PlanOptions(ddsp_steps=10, style_model=StylePreferenceModel.empty())).plan(lib)
    assert _plan_summary(empty_plan) == _plan_summary(rule_plan)
    assert all(tr.metrics.get("style_from_model") == 0.0 for tr in empty_plan.transitions)


def test_planner_applies_a_learned_preference_in_that_window() -> None:
    from automix.planner import AutoMixPlanner, PlanOptions

    lib = _planner_library()
    by_file = {a.file: a for a in lib}
    rule_plan = AutoMixPlanner(PlanOptions(ddsp_steps=10)).plan(lib)
    tr = rule_plan.transitions[0]
    ta, tb = rule_plan.tracks[0], rule_plan.tracks[1]
    a, b = by_file[ta.file], by_file[tb.file]
    # Os traços gravados num voto/exportação saem do plano final, pelo mesmo caminho do servidor
    z, _ = transition_features(
        a, b, ta.cue_out, tb.cue_in, tr.beats, bpm_a=ta.bpm, bpm_b=tb.bpm,
        shift_a=ta.pitch_shift_semitones, shift_b=tb.pitch_shift_semitones,
    )
    wanted = "echo_out" if tr.style != "echo_out" else "filter_sweep"
    model = fit_style_model([_pref(wanted, tr.style, z)])

    learned_plan = AutoMixPlanner(PlanOptions(ddsp_steps=10, style_model=model)).plan(lib)
    assert learned_plan.transitions[0].style == wanted
    assert learned_plan.transitions[0].metrics["style_from_model"] == 1.0
    assert any("Modelo embutido" in n for n in learned_plan.notes)

"""A revisão por IA alimenta o treino da TransitionPolicyNet: dataset, extração, perda por exemplo e treino."""

from __future__ import annotations

import dataclasses
import itertools
import json
import random
from pathlib import Path

import torch

from automix.domain import TRANSITION_STYLES, MusicalKey, TrackAnalysis, harmonic_compatibility
from automix.io import save_analysis
from automix.ml import (
    DifferentiableDJMixer,
    PsychoacousticMixLoss,
    ReviewedTransition,
    TransitionPolicyNet,
    append_reviewed_transitions,
    build_transition_context,
    decode_mixer_params,
    load_reviewed_transitions,
    pair_with_analyses,
    rule_style_for_window,
    style_weight_table,
    train_policy_net,
    weights_for_style,
)
from automix.ml.losses import WEIGHT_FIELDS
from automix.ml.trainer import (
    MIN_REVIEWED_FOR_VALIDATION,
    MIN_REVIEWED_PAIRS_FOR_VALIDATION,
    _collate_contexts,
    _Sample,
    _split_by_pair,
)
from automix.planner import AutoMixPlanner, PlanOptions
from automix.reviewer import ReviewOptions, review_mix_plan, reviewed_transitions_from_result
from tests.test_reviewer import (
    _assistant_tool_msg,
    _make_flawed_plan,
    _make_scripted_model,
    _make_synthetic_analysis,
)


def _example(file_a: str, file_b: str, *, style: str = "bass_swap", cue_out_a: int = 56, cue_in_b: int = 0,
             beats: int = 16, original_style: str | None = "eq_blend", **kw) -> ReviewedTransition:
    return ReviewedTransition(
        file_a=file_a, file_b=file_b, cue_out_a=cue_out_a, cue_in_b=cue_in_b, beats=beats,
        bpm_a=124.0, bpm_b=124.0, camelot_score=0.9, style=style,  # type: ignore[arg-type]
        original_style=original_style, score_after=88.0, **kw,
    )


def _library() -> list[TrackAnalysis]:
    return [
        _make_synthetic_analysis("/lib/a.wav", bpm=122.0, key_str="8A", vocal_level=0.7),
        _make_synthetic_analysis("/lib/b.wav", bpm=140.0, key_str="2A", vocal_level=0.6),
        _make_synthetic_analysis("/lib/c.wav", bpm=124.0, key_str="9A", vocal_level=0.05, energy=0.95),
        _make_synthetic_analysis("/lib/d.wav", bpm=100.0, key_str="4B", vocal_level=0.2, energy=0.4),
    ]


# --- Perda por exemplo ---


def test_style_weight_table_and_per_sample_loss_match_scalar_loss() -> None:
    table = style_weight_table()
    assert table.shape == (len(TRANSITION_STYLES), len(WEIGHT_FIELDS))
    for i, style in enumerate(TRANSITION_STYLES):
        w = weights_for_style(style)
        assert torch.allclose(table[i], torch.tensor([float(getattr(w, f)) for f in WEIGHT_FIELDS]))

    a, b = _library()[0], _library()[2]
    ctx = _collate_contexts(
        [build_transition_context(a.profile, b.profile, 60 - k, k, 16, 122.0, 124.0, 0.8) for k in range(3)],
        torch.device("cpu"),
    )
    torch.manual_seed(1)
    curves = decode_mixer_params(torch.randn(3, 33, 12), allow_filter=True)
    mix = DifferentiableDJMixer()(ctx, curves)

    idx = TRANSITION_STYLES.index("echo_out")
    loss_fn = PsychoacousticMixLoss(weights_for_style("echo_out"))
    total, _ = loss_fn(ctx, curves, mix)
    per = loss_fn.per_sample_terms(ctx, curves, mix)
    assert all(v.shape == (3,) for v in per.values())
    per_total = loss_fn.weighted_per_sample(per, table[torch.full((3,), idx)])
    assert torch.allclose(per_total.mean(), total, rtol=1e-5)


# --- Regra fixa usada como comparação ---


def test_rule_style_reproduces_planner_choice_without_model() -> None:
    """A "regra fixa" do relatório de treino é exatamente o que o planner escolhe sem modelo."""
    library = _library()
    plan = AutoMixPlanner(PlanOptions(ddsp_steps=5, energy_arc="keep_order")).plan(library)
    by_file = {a.file: a for a in library}
    entries = {e.id: e for e in plan.tracks}
    seen: set[str] = set()
    for tr in plan.transitions:
        ea, eb = entries[tr.from_id], entries[tr.to_id]
        hm = harmonic_compatibility(
            MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones),
            MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones),
            allow_pitch_shift=False,
        )
        rule = rule_style_for_window(
            by_file[ea.file], by_file[eb.file], ea.cue_out, eb.cue_in, tr.beats,
            bpm_a=ea.bpm, bpm_b=eb.bpm, camelot_score=hm.score,
        )
        assert rule == tr.style
        seen.add(tr.style)
    assert len(seen) >= 2, "a biblioteca de teste devia exercitar mais de um estilo"


# --- Arquivo de transições revisadas ---


def test_dataset_roundtrip_keeps_latest_review_and_skips_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "training" / "reviewed.jsonl"
    assert load_reviewed_transitions(path) == []

    first = _example("/lib/a.wav", "/lib/c.wav", style="eq_blend", original_style="eq_blend")
    other = _example("/lib/c.wav", "/lib/d.wav", style="echo_out", original_style="bass_swap")
    assert append_reviewed_transitions(path, [first, other]) == 2
    with path.open("a", encoding="utf-8") as fh:
        fh.write("isto não é json\n")
        fh.write(json.dumps({"file_a": "x"}) + "\n")  # faltam campos
        fh.write(_example("/lib/a.wav", "/lib/b.wav", style="moonwalk").to_json() + "\n")  # estilo inválido
        fh.write("\n")
    # Mesma janela revisada de novo: a revisão mais recente prevalece
    again = dataclasses.replace(first, style="bass_swap", model_id="novo")
    append_reviewed_transitions(path, [again])

    loaded = load_reviewed_transitions(path)
    assert [ex.key for ex in loaded] == [other.key, first.key]
    assert loaded[1].style == "bass_swap" and loaded[1].model_id == "novo"
    assert loaded[1].style_changed and loaded[0].style_changed
    assert not first.style_changed
    assert not _example("/a", "/b", original_style=None).style_changed  # par novo (reordenação)


def test_pair_with_analyses_matches_by_path_and_loads_missing_json(tmp_path: Path) -> None:
    library = _library()
    extra = _make_synthetic_analysis(str(tmp_path / "e.wav"), bpm=124.0, key_str="9A")
    extra_json = save_analysis(extra, tmp_path / "e.analysis.json")

    examples = [
        _example("/lib/a.wav", "/lib/c.wav"),
        _example("/lib/c.wav", str(tmp_path / "e.wav"), analysis_b=str(extra_json)),  # B só existe no JSON
        _example("/lib/a.wav", "/lib/nao_existe.wav"),  # sem análise
        _example("/lib/a.wav", "/lib/c.wav", cue_out_a=8, beats=16),  # janela começa antes da faixa
        _example("/lib/a.wav", "/lib/c.wav", cue_in_b=60, beats=16),  # janela passa do fim de B
    ]
    pairs, skipped = pair_with_analyses(examples, library)
    assert skipped == 3
    assert [ex.file_b for ex, _, _ in pairs] == ["/lib/c.wav", str(tmp_path / "e.wav")]
    assert pairs[0][1] is library[0] and pairs[0][2] is library[2]
    assert pairs[1][2].file == extra.file

    _, skipped_no_load = pair_with_analyses(examples[:2], library, load_missing=False)
    assert skipped_no_load == 1


# --- Extração a partir de uma revisão real (LLM simulado) ---


def _scripted_review():
    plan, analyses = _make_flawed_plan()
    model, _ = _make_scripted_model([
        _assistant_tool_msg([
            ("update_track_settings", {
                "track_id": "t1", "cue_out": 56, "clear_solo_fx": True, "reason": "alinhar ao compasso",
            }),
            ("update_track_settings", {
                "track_id": "t2", "cue_in": 0, "pitch_shift_semitones": 0, "reason": "alinhar e tirar pitch",
            }),
        ]),
        _assistant_tool_msg([
            ("update_transition", {
                "transition_index": 0, "style": "echo_out", "beats": 8, "tempo_ramp": "linear",
                "use_stems": True, "stem_mode": "vocal_duck_a", "reason": "choque vocal e harmônico",
            }),
            ("update_transition", {
                "transition_index": 1, "style": "bass_swap", "beats": 16, "tempo_ramp": "s_curve",
                "reason": "graves limpos",
            }),
        ]),
        _assistant_tool_msg([("finalize_review", {"verdict": "improved", "summary": "Mix corrigido."})]),
    ])
    res = review_mix_plan(
        plan, analyses, options=ReviewOptions(ddsp_steps=40, max_turns=6, allow_audio_audit=False), model=model,
    )
    return res, analyses


def test_examples_come_from_final_plan_state_of_an_improving_review() -> None:
    res, analyses = _scripted_review()
    assert res.initial_plan is not None and res.score_after > res.score_before

    examples = reviewed_transitions_from_result(res)
    assert [(ex.original_style, ex.style) for ex in examples] == [("eq_blend", "echo_out"), ("echo_out", "bass_swap")]
    first = examples[0]
    # Contexto com os cues, duração e pitch FINAIS (cue_out 57 -> 56, cue_in 2 -> 0, 16 -> 8 batidas, pitch +2 -> 0)
    assert (first.cue_out_a, first.cue_in_b, first.beats) == (56, 0, 8)
    assert first.use_stems and first.stem_mode == "vocal_duck_a"
    expected = harmonic_compatibility(MusicalKey.parse("8A"), MusicalKey.parse("2A"), allow_pitch_shift=False).score
    assert abs(first.camelot_score - expected) < 1e-3
    assert first.file_a == str(Path(analyses["t1"].file).resolve())
    assert all(ex.score_after >= (ex.score_before or 0.0) for ex in examples)
    assert all(ex.review_score_after == res.score_after for ex in examples)

    # Nota mínima por transição
    assert len(reviewed_transitions_from_result(res, min_transition_score=80.0)) == 1
    # Revisão que piorou o mix não gera exemplos
    worse = dataclasses.replace(res, score_after=res.score_before - 0.5)
    assert reviewed_transitions_from_result(worse) == []
    # Resultado antigo, sem plano inicial
    assert reviewed_transitions_from_result(dataclasses.replace(res, initial_plan=None)) == []


# --- Treino com transições revisadas ---


def _reviewed_against_rule(library: list[TrackAnalysis], n: int) -> list[ReviewedTransition]:
    """`n` janelas reais (distintas) em que a "revisão" escolheu um estilo diferente do da regra fixa."""
    a, c = library[0], library[2]
    windows = list(itertools.product((48, 52, 56, 60), (0, 4, 8, 12, 16), (8, 16)))
    assert n <= len(windows)
    out: list[ReviewedTransition] = []
    for cue_out, cue_in, beats in windows[:n]:
        rule = rule_style_for_window(a, c, cue_out, cue_in, beats, bpm_a=a.bpm, bpm_b=c.bpm, camelot_score=0.9)
        label = "drop_swap" if rule != "drop_swap" else "eq_blend"
        out.append(ReviewedTransition(
            file_a=a.file, file_b=c.file, cue_out_a=cue_out, cue_in_b=cue_in, beats=beats,
            bpm_a=a.bpm, bpm_b=c.bpm, camelot_score=0.9, style=label, original_style=rule, score_after=90.0,
        ))
    return out


def _reviewed_by_harmony(library: list[TrackAnalysis]) -> list[ReviewedTransition]:
    """Janelas de todos os pares ordenados; o estilo "revisado" depende da compatibilidade harmônica.

    A compatibilidade é um canal que a rede enxerga em qualquer par, então um par que ela nunca viu
    continua previsível. Dois estilos balanceados: acertar exige distinguir, não chutar sempre o mesmo.
    """
    out: list[ReviewedTransition] = []
    for x, y in itertools.permutations(library, 2):
        for k, (cue_out, cue_in, beats) in enumerate([(48, 0, 16), (52, 4, 8), (56, 8, 16), (60, 0, 8)]):
            camelot = 0.95 if k % 2 == 0 else 0.30
            style = "eq_blend" if camelot > 0.5 else "echo_out"
            rule = rule_style_for_window(x, y, cue_out, cue_in, beats, bpm_a=x.bpm, bpm_b=y.bpm, camelot_score=camelot)
            out.append(ReviewedTransition(
                file_a=x.file, file_b=y.file, cue_out_a=cue_out, cue_in_b=cue_in, beats=beats,
                bpm_a=x.bpm, bpm_b=y.bpm, camelot_score=camelot, style=style, original_style=rule, score_after=90.0,
            ))
    return out


def test_training_learns_from_reviewed_transitions_on_unseen_song_pairs(tmp_path: Path) -> None:
    library = _library()
    reviewed = _reviewed_by_harmony(library)
    assert len(reviewed) == 48 and {ex.style for ex in reviewed} == {"eq_blend", "echo_out"}
    ckpt = tmp_path / "policy.pt"
    _, report = train_policy_net(
        library, output_path=ckpt, epochs=30, n_pairs=32, batch_size=16, device="cpu",
        reviewed_examples=reviewed, reviewed_weight=6.0,
    )
    assert report.reviewed_examples == 48
    assert report.reviewed_style_changed == sum(ex.style_changed for ex in reviewed)
    assert report.reviewed_skipped == 0
    # Validação = pares de músicas inteiros (A→B e B→A), nunca vistos no treino
    assert report.reviewed_val_pairs == 2 and report.reviewed_val_examples == 16
    assert report.val_style_accuracy is not None and report.val_loss is not None
    assert report.reviewed_val_net_agreement is not None and report.reviewed_val_rule_agreement is not None
    assert report.reviewed_val_net_agreement >= 0.75
    assert report.reviewed_val_net_agreement > report.reviewed_val_rule_agreement
    assert report.final_loss < report.initial_loss

    meta = torch.load(ckpt, weights_only=True)["metadata"]
    assert meta["reviewed_examples"] == 48
    assert meta["reviewed_val_pairs"] == 2
    assert meta["reviewed_val_net_agreement"] == report.reviewed_val_net_agreement
    TransitionPolicyNet.load_checkpoint(ckpt)


def test_few_reviewed_transitions_all_go_to_training_without_comparison() -> None:
    library = _library()
    few = _reviewed_against_rule(library, MIN_REVIEWED_FOR_VALIDATION - 1)
    _, report = train_policy_net(
        library, epochs=2, n_pairs=16, batch_size=8, device="cpu", reviewed_examples=few,
    )
    assert report.reviewed_examples == len(few)
    assert report.reviewed_val_examples == 0
    assert report.reviewed_val_net_agreement is None and report.reviewed_val_rule_agreement is None
    assert report.notes and str(MIN_REVIEWED_FOR_VALIDATION) in report.notes[0]

    _, plain = train_policy_net(library, epochs=2, n_pairs=16, batch_size=8, device="cpu")
    assert plain.reviewed_examples == 0 and not plain.notes


def test_validation_split_never_shares_a_song_pair_with_training() -> None:
    a, _, c, _ = _library()
    ctx = build_transition_context(a.profile, c.profile, 56, 0, 16)

    def samples(n_pairs: int, per_pair: int) -> list[_Sample]:
        return [
            _Sample(ctx=ctx, label=0, rule_label=0, group=f"par{g}") for g in range(n_pairs) for _ in range(per_pair)
        ]

    for n_pairs, per_pair in [(5, 5), (6, 8), (12, 3), (9, 4)]:
        train, val = _split_by_pair(samples(n_pairs, per_pair), 0.2, random.Random(3))
        val_groups, train_groups = {s.group for s in val}, {s.group for s in train}
        assert val and not (val_groups & train_groups)
        assert len(val_groups) >= 2 and len(train_groups) >= n_pairs // 2
        assert len(train) + len(val) == n_pairs * per_pair

    # Poucos pares (mesmo com muitas transições) ou poucas transições: tudo fica no treino
    few_pairs = samples(MIN_REVIEWED_PAIRS_FOR_VALIDATION - 1, 10)
    assert _split_by_pair(few_pairs, 0.2, random.Random(3)) == (few_pairs, [])
    few_examples = samples(MIN_REVIEWED_PAIRS_FOR_VALIDATION, 2)
    assert _split_by_pair(few_examples, 0.2, random.Random(3)) == (few_examples, [])
    # A→B e B→A são o mesmo par
    assert _example("/x/a.wav", "/x/b.wav").pair_key == _example("/x/b.wav", "/x/a.wav").pair_key


def test_model_choices_approved_unchanged_do_not_train_the_model_again() -> None:
    res, _ = _scripted_review()
    assert res.initial_plan is not None
    t0, t1 = res.initial_plan.transitions
    from_model = {"style_from_model": 1.0}
    # t1→t2: a rede escolheu eq_blend e a IA trocou por echo_out -> fica (correção da rede)
    # t2→t3: a rede já tinha escolhido bass_swap e a IA manteve -> sai (a rede aprendendo com ela mesma)
    initial = dataclasses.replace(res.initial_plan, transitions=[
        dataclasses.replace(t0, metrics={**t0.metrics, **from_model}),
        dataclasses.replace(t1, style="bass_swap", metrics={**t1.metrics, **from_model}),
    ])
    examples = reviewed_transitions_from_result(dataclasses.replace(res, initial_plan=initial))
    assert [(ex.original_style, ex.style, ex.original_from_model) for ex in examples] == [
        ("eq_blend", "echo_out", True),
    ]
    # Mesma situação com o estilo de t2→t3 vindo da regra fixa: a aprovação conta
    by_rule = dataclasses.replace(initial, transitions=[
        initial.transitions[0],
        dataclasses.replace(initial.transitions[1], metrics={"style_from_model": 0.0}),
    ])
    kept = reviewed_transitions_from_result(dataclasses.replace(res, initial_plan=by_rule))
    assert [(ex.original_style, ex.style, ex.original_from_model) for ex in kept] == [
        ("eq_blend", "echo_out", True),
        ("bass_swap", "bass_swap", False),
    ]


def test_planner_marks_whether_style_came_from_the_model(tmp_path: Path) -> None:
    library = _library()
    rule_plan = AutoMixPlanner(PlanOptions(ddsp_steps=5, energy_arc="keep_order")).plan(library)
    assert all(tr.metrics["style_from_model"] == 0.0 for tr in rule_plan.transitions)

    ckpt = tmp_path / "p.pt"
    train_policy_net(library, output_path=ckpt, epochs=2, n_pairs=16, batch_size=8, device="cpu")
    model_plan = AutoMixPlanner(PlanOptions(ddsp_steps=5, energy_arc="keep_order", model_path=ckpt)).plan(library)
    assert all(tr.metrics["style_from_model"] == 1.0 for tr in model_plan.transitions)

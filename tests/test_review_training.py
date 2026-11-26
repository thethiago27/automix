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
    ListeningFeedback,
    PsychoacousticMixLoss,
    ReviewedTransition,
    TransitionPolicyNet,
    append_reviewed_transitions,
    build_transition_context,
    decode_mixer_params,
    drop_style_mask,
    load_listening_feedback,
    load_reviewed_transitions,
    pair_feedback_with_analyses,
    pair_group_key,
    pair_with_analyses,
    rule_style_for_window,
    style_weight_table,
    train_policy_net,
    weights_for_style,
)
from automix.ml.losses import WEIGHT_FIELDS
from automix.ml.trainer import (
    MAX_CV_FOLDS,
    MIN_REVIEWED_FOR_VALIDATION,
    MIN_REVIEWED_PAIRS_FOR_VALIDATION,
    STRETCH_COST_CUT,
    STRETCH_COST_SHORT,
    _collate_contexts,
    _fold_train_set,
    _forward_batch,
    _reviewed_folds,
    _Sample,
    _split_by_group,
    _split_by_pair,
    balanced_class_weights,
    clopper_pearson,
    infer_acoustic_style_target,
    stretch_discomfort,
    transition_stretch_cost,
)
from automix.planner import AutoMixPlanner, PlanOptions
from automix.reviewer import ReviewOptions, review_mix_plan, reviewed_transitions_from_result, style_flag_for
from tests.test_reviewer import (
    _assistant_tool_msg,
    _make_flawed_plan,
    _make_scripted_factory,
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
        rule = rule_style_for_window(
            by_file[ea.file], by_file[eb.file], ea.cue_out, eb.cue_in, tr.beats, bpm_a=ea.bpm, bpm_b=eb.bpm,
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
    factory = _make_scripted_factory([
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
        plan, analyses, options=ReviewOptions(ddsp_steps=40, max_turns=6, allow_audio_audit=False),
        agent_factory=factory,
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
        rule = rule_style_for_window(a, c, cue_out, cue_in, beats, bpm_a=a.bpm, bpm_b=c.bpm)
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
            rule = rule_style_for_window(x, y, cue_out, cue_in, beats, bpm_a=x.bpm, bpm_b=y.bpm)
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
    assert report.reviewed_val_scheme == "holdout" and report.reviewed_val_folds == 1
    assert report.reviewed_val_net_agreement >= 0.75
    assert report.reviewed_val_net_agreement > report.reviewed_val_rule_agreement
    assert report.epoch_selection == "reviewed" and report.best_epoch is not None
    assert report.epochs == report.best_epoch <= report.max_epochs == 30

    meta = torch.load(ckpt, weights_only=True)["metadata"]
    assert meta["reviewed_examples"] == 48
    assert meta["reviewed_val_pairs"] == 2
    assert meta["reviewed_val_net_agreement"] == report.reviewed_val_net_agreement
    assert meta["best_epoch"] == report.best_epoch and meta["reviewed_val_scheme"] == "holdout"
    TransitionPolicyNet.load_checkpoint(ckpt)


def test_reviewed_transitions_of_a_single_pair_have_no_comparison() -> None:
    library = _library()
    few = _reviewed_against_rule(library, MIN_REVIEWED_FOR_VALIDATION - 1)  # todas do par (a, c)
    _, report = train_policy_net(
        library, epochs=2, n_pairs=16, batch_size=8, device="cpu", reviewed_examples=few,
    )
    assert report.reviewed_examples == len(few)
    assert report.reviewed_val_examples == 0 and report.reviewed_val_scheme is None
    assert report.reviewed_val_net_agreement is None and report.reviewed_val_rule_agreement is None
    assert report.notes and "2 pares" in report.notes[0]

    _, plain = train_policy_net(library, epochs=2, n_pairs=16, batch_size=8, device="cpu")
    assert plain.reviewed_examples == 0 and not plain.notes


def test_few_reviewed_transitions_are_measured_leaving_one_pair_out() -> None:
    """Abaixo do mínimo para um conjunto de teste separado, cada par fica fora do treino da sua dobra."""
    library = _library()
    a, b, c, _ = library
    windows = [(52, 0, 8), (56, 4, 8), (60, 8, 8)]
    reviewed = [
        ReviewedTransition(
            file_a=x.file, file_b=y.file, cue_out_a=co, cue_in_b=ci, beats=bt, bpm_a=x.bpm, bpm_b=y.bpm,
            camelot_score=0.9, style="echo_out", original_style="bass_swap", score_after=90.0,
            flags_recorded=True,
        )
        for x, y in ((a, c), (c, b), (b, a))
        for co, ci, bt in windows
    ]
    assert len(reviewed) < MIN_REVIEWED_FOR_VALIDATION
    _, report = train_policy_net(
        library, epochs=4, n_pairs=24, batch_size=8, device="cpu", reviewed_examples=reviewed,
    )
    assert report.reviewed_val_scheme == "leave_one_pair_out"
    assert report.reviewed_val_folds == 3 and report.reviewed_val_pairs == 3
    assert report.reviewed_val_examples == len(reviewed)
    assert report.reviewed_val_net_agreement is not None and report.reviewed_val_rule_agreement is not None
    # Acordo pareado nas mesmas transições + intervalo exato
    assert (
        report.reviewed_val_both + report.reviewed_val_net_only + report.reviewed_val_rule_only
        + report.reviewed_val_neither
    ) == len(reviewed)
    lo, hi = report.reviewed_val_net_ci
    assert 0.0 <= lo <= report.reviewed_val_net_agreement <= hi <= 1.0
    # Rodadas escolhidas pela menor perda média nas dobras; o modelo salvo treina por esse número
    assert report.epoch_selection == "reviewed"
    assert 1 <= report.best_epoch <= 4 and report.epochs == report.best_epoch
    assert len(report.selection_curve) == 4
    assert report.best_epoch == 1 + min(range(4), key=lambda i: report.selection_curve[i])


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


# --- Regra fixa: custo de estiramento, sem tonalidade, bass_swap como padrão ---


def test_stretch_discomfort_follows_ishizaki_and_cost_models_the_ramp() -> None:
    assert abs(stretch_discomfort(1.10) - 0.765 * 0.10) < 1e-9  # acelerar 10%
    assert abs(stretch_discomfort(1 / 1.10) - 0.10) < 1e-9  # desacelerar 10%
    assert stretch_discomfort(1.0) == 0.0
    # A rampa leva A até o BPM de B e B começa no BPM de A: uma das duas sempre desacelera pela razão inteira
    assert abs(transition_stretch_cost(120.0, 132.0) - 0.10) < 1e-9
    assert transition_stretch_cost(132.0, 120.0) == transition_stretch_cost(120.0, 132.0)
    # Limites provisórios: os antigos 9% / 16% relidos como estiramento por faixa
    assert abs(STRETCH_COST_SHORT - 0.09) < 1e-9 and abs(STRETCH_COST_CUT - 0.16) < 1e-9


def test_rule_defaults_to_bass_swap_and_ignores_key() -> None:
    calm = {"vocal_overlap": 0.0, "perc_avg": 0.10, "energy_jump": 0.0}
    # Faixas pouco percussivas: antes eq_blend/filter_sweep pela tonalidade, agora o padrão é bass_swap
    assert infer_acoustic_style_target(124.0, 124.0, **calm) == "bass_swap"
    assert infer_acoustic_style_target(124.0, 124.0 * 1.085, **calm) == "bass_swap"
    # Estiramento acima do limite curto: nada de blend longo
    assert infer_acoustic_style_target(124.0, 124.0 * 1.10, **calm) == "filter_sweep"
    assert infer_acoustic_style_target(124.0, 124.0 * 1.10, 0.4, 0.1, 0.0) == "echo_out"
    # Acima do limite de corte
    assert infer_acoustic_style_target(124.0, 124.0 * 1.17, **calm) == "echo_out"
    assert infer_acoustic_style_target(124.0, 124.0 * 1.17, 0.0, 0.1, 0.3) == "backspin_cut"
    # B mais lento que A conta como o estiramento real (antes, 124 → 110 era 11,3% e virava blend curto
    # igual; agora a desaceleração é 12,7%)
    assert transition_stretch_cost(124.0, 110.0) > (124.0 - 110.0) / 124.0
    # A regra não recebe mais a compatibilidade harmônica
    import inspect

    assert "camelot_score" not in inspect.signature(infer_acoustic_style_target).parameters
    assert "camelot_score" not in inspect.signature(rule_style_for_window).parameters


# --- Pesos por classe, intervalo de confiança e separações por par ---


def test_balanced_class_weights_use_sample_weights_and_have_mean_one() -> None:
    labels = [0, 0, 0, 0, 1, 2, 2]
    weights = [1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0]
    w = balanced_class_weights(labels, weights, 5)
    assert w.shape == (5,)
    # Temperado (power=0.5): classe 0 soma 4, classe 1 soma 4, classe 2 soma 2 -> razão sqrt(2)
    assert torch.isclose(w[0], w[1]) and torch.isclose(w[2], (2.0 ** 0.5) * w[0], rtol=1e-5)
    # Classes ausentes ficam com 1,0 e não entram na média
    assert w[3].item() == 1.0 and w[4].item() == 1.0
    mean = sum(sw * float(w[y]) for y, sw in zip(labels, weights, strict=True)) / sum(weights)
    assert abs(mean - 1.0) < 1e-6
    assert torch.equal(balanced_class_weights([], [], 3), torch.ones(3))

    # Modo clássico (power=1.0, sem teto) continua disponível
    w_raw = balanced_class_weights(labels, weights, 5, power=1.0, max_weight=None)
    assert torch.isclose(w_raw[0], w_raw[1]) and torch.isclose(w_raw[2], 2.0 * w_raw[0], rtol=1e-5)

    # Classe rara (1 exemplo em 100): teto de 3.0 impede explosão 12x-24x mantendo média ponderada 1.0
    rare_labels = [0] * 100 + [1] + [-1, -1]  # rótulos -1 ("neither") são ignorados
    rare_weights = [1.0] * 100 + [1.0] + [3.5, 3.5]
    w_capped = balanced_class_weights(rare_labels, rare_weights, 4)
    assert float(w_capped[1]) <= 3.0 + 1e-6
    pos_mean = (100.0 * float(w_capped[0]) + 1.0 * float(w_capped[1])) / 101.0
    assert abs(pos_mean - 1.0) < 1e-5


def test_clopper_pearson_matches_exact_values() -> None:
    lo, hi = clopper_pearson(3, 5)
    assert abs(lo - 0.147) < 1e-3 and abs(hi - 0.947) < 1e-3
    lo, hi = clopper_pearson(9, 15)
    assert abs(lo - 0.323) < 1e-3 and abs(hi - 0.837) < 1e-3
    assert clopper_pearson(0, 4)[0] == 0.0 and clopper_pearson(4, 4)[1] == 1.0


def _grouped(groups: dict[str, int]) -> list[_Sample]:
    a, _, c, _ = _library()
    ctx = build_transition_context(a.profile, c.profile, 56, 0, 16)
    return [_Sample(ctx=ctx, label=0, rule_label=0, group=g) for g, n in groups.items() for _ in range(n)]


def test_rule_examples_are_split_by_song_pair() -> None:
    samples = _grouped({f"p{i}": 3 + i for i in range(8)})
    train, val = _split_by_group(samples, 0.2, random.Random(5))
    assert val and train and not ({s.group for s in val} & {s.group for s in train})
    assert len(train) + len(val) == len(samples)
    one_pair = _grouped({"so": 10})
    assert _split_by_group(one_pair, 0.2, random.Random(5)) == (one_pair, [])
    # Os pares da regra usam a mesma chave sem ordem das revisadas
    assert _example("/x/a.wav", "/x/b.wav").pair_key == pair_group_key("/x/b.wav", "/x/a.wav")


def test_reviewed_folds_never_train_on_the_held_out_pair() -> None:
    reviewed = _grouped({"p1": 3, "p2": 2, "p3": 4})
    rule = _grouped({"p1": 5, "p2": 5, "outro": 5})
    scheme, folds = _reviewed_folds(reviewed, 0.2, random.Random(1))
    assert scheme == "leave_one_pair_out" and len(folds) == 3
    assert sorted(len(f.val) for f in folds) == [2, 3, 4]
    for fold in folds:
        train = _fold_train_set(rule, reviewed, fold)
        assert not ({s.group for s in train} & fold.held)
        assert {s.group for s in fold.val} == set(fold.held)

    many = _grouped({f"p{i}": 1 + i % 2 for i in range(MAX_CV_FOLDS + 4)})  # 21 transições, 14 pares
    scheme, folds = _reviewed_folds(many, 0.2, random.Random(1))
    assert scheme == "group_kfold" and len(folds) == MAX_CV_FOLDS
    held = [g for f in folds for g in f.held]
    assert len(held) == len(set(held)) == MAX_CV_FOLDS + 4  # cada par em exatamente uma dobra

    assert _reviewed_folds(_grouped({"so": 6}), 0.2, random.Random(1)) == (None, [])
    assert _reviewed_folds(reviewed, 0.0, random.Random(1)) == (None, [])


# --- Trocas de estilo forçadas por bandeira da auditoria ---


def test_label_origin_and_roundtrip_of_flag_fields(tmp_path: Path) -> None:
    forced = _example("/a", "/b", style="bass_swap", original_style="eq_blend", flags_recorded=True,
                      audit_flags=("BASS_CLASH_HIGH", "TEMPO_RAMP_MISMATCH"), style_flag="BASS_CLASH_HIGH")
    free = _example("/a", "/c", style="echo_out", original_style="bass_swap", flags_recorded=True)
    old = _example("/a", "/d", style="echo_out", original_style="bass_swap")  # linha v1, sem bandeiras
    kept = _example("/a", "/e", style="bass_swap", original_style="bass_swap", flags_recorded=True)
    assert [ex.label_origin for ex in (forced, free, old, kept)] == ["forced", "free", "unknown", "unchanged"]

    path = tmp_path / "r.jsonl"
    append_reviewed_transitions(path, [forced, free, old])
    loaded = {ex.file_b: ex for ex in load_reviewed_transitions(path)}
    assert loaded["/b"] == forced and loaded["/b"].audit_flags == ("BASS_CLASH_HIGH", "TEMPO_RAMP_MISMATCH")
    assert loaded["/d"].label_origin == "unknown"


def test_flag_forced_swaps_stay_out_of_training_unless_asked() -> None:
    library = _library()
    a, b, c, _ = library
    reviewed = [
        ReviewedTransition(
            file_a=x.file, file_b=y.file, cue_out_a=56, cue_in_b=0, beats=8, bpm_a=x.bpm, bpm_b=y.bpm,
            camelot_score=0.9, style="bass_swap", original_style="eq_blend", score_after=90.0,
            flags_recorded=True, audit_flags=flags, style_flag=style_flag_for("bass_swap", flags),
        )
        for x, y, flags in ((a, c, ("BASS_CLASH_HIGH",)), (c, b, ()), (b, a, ("HARMONIC_CLASH",)))
    ]
    assert [ex.label_origin for ex in reviewed] == ["forced", "free", "free"]
    _, report = train_policy_net(library, epochs=2, n_pairs=16, batch_size=8, device="cpu",
                                 reviewed_examples=reviewed)
    assert report.reviewed_forced == 1 and report.reviewed_forced_excluded == 1
    assert report.reviewed_examples == 2 and report.reviewed_free == 2
    assert any("forçada" in n for n in report.notes)

    _, with_forced = train_policy_net(library, epochs=2, n_pairs=16, batch_size=8, device="cpu",
                                      reviewed_examples=reviewed, include_flag_forced=True)
    assert with_forced.reviewed_examples == 3 and with_forced.reviewed_forced_excluded == 0


def test_review_records_which_audit_flag_motivated_each_style_swap() -> None:
    res, _ = _scripted_review()
    style_changes = [ch for ch in res.changes if ch.tool == "update_transition"]
    assert style_changes and all(ch.pair is not None and ch.style_before and ch.style_after for ch in style_changes)

    examples = reviewed_transitions_from_result(res)
    assert examples and all(ex.flags_recorded for ex in examples)
    for ex in examples:
        change = next(ch for ch in reversed(style_changes) if ch.style_after == ex.style)
        assert ex.audit_flags == tuple(change.issue_codes)
        # A bandeira é a que o protocolo do prompt manda exatamente para o estilo escolhido
        assert ex.style_flag == style_flag_for(ex.style, ex.audit_flags)
    # O eq_blend → echo_out da transição com choque harmônico segue o protocolo de HARMONIC_CLASH
    first = examples[0]
    assert "HARMONIC_CLASH" in first.audit_flags and first.style_flag == "HARMONIC_CLASH"
    assert first.label_origin == "forced"


def test_rule_val_excludes_reviewed_pairs_and_single_pair_skips_selection() -> None:
    library = _library()
    a, b, _, _ = library
    all_groups = list(itertools.combinations_with_replacement(library, 2))
    assert len(all_groups) == 10
    # Todos os grupos (incluindo autopares) nas revisadas -> nenhum grupo elegível fora para rule_val
    all_reviewed = [
        _example(x.file, y.file, style="bass_swap", original_style="eq_blend", flags_recorded=True)
        for x, y in all_groups
    ]
    _, report = train_policy_net(
        library, epochs=2, n_pairs=36, batch_size=8, device="cpu", reviewed_examples=all_reviewed,
    )
    assert report.rule_val_examples == 0 and report.rule_val_pairs == 0 and report.val_loss is None

    # `_split_by_group` mantém `exclude_groups` só no treino (nunca em `val`), ou devolve val=[] sem elegíveis
    all_pairs = list(itertools.combinations(library, 2))
    samples = _grouped({pair_group_key(x.file, y.file): 3 for x, y in all_pairs})
    excl = frozenset(pair_group_key(x.file, y.file) for x, y in all_pairs[:3])
    tr, va = _split_by_group(samples, 0.25, random.Random(1), exclude_groups=excl)
    assert tr and va and not (excl & {s.group for s in va}) and excl <= {s.group for s in tr}
    assert _split_by_group(samples, 0.25, random.Random(1), exclude_groups=frozenset(s.group for s in samples)) == (
        samples, [],
    )

    # Com apenas 1 par revisado não há CV nem escolha de época na validação das revisadas
    one_pair = [
        _example(a.file, b.file, cue_out_a=56, style="bass_swap", original_style="eq_blend", flags_recorded=True),
        _example(b.file, a.file, cue_out_a=52, style="echo_out", original_style="eq_blend", flags_recorded=True),
    ]
    _, one_rep = train_policy_net(
        library, epochs=3, n_pairs=24, batch_size=8, device="cpu", reviewed_examples=one_pair,
    )
    assert one_rep.reviewed_examples == 2 and one_rep.reviewed_val_pairs == 0
    assert one_rep.epoch_selection == "none" and one_rep.best_epoch is None and one_rep.selection_curve == []


def test_rule_val_populates_selection_curve_and_early_stopping_patience() -> None:
    library = _library()
    _, report = train_policy_net(
        library, epochs=8, n_pairs=36, batch_size=8, lr=0.0, device="cpu", patience=2,
    )
    assert report.epoch_selection == "rule_val"
    assert report.max_epochs == 8 and report.best_epoch == 1 and report.epochs == 1
    assert len(report.selection_curve) == 3  # época 1 melhor; épocas 2 e 3 sem melhora disparam patience=2


def test_revert_by_second_swap_clears_flag_and_reorder_pair_tracks_original_style() -> None:
    from automix.domain import AutomationCurves, MasterConfig, MixPlan, TrackEntry, TransitionSpec
    from automix.reviewer import ReviewResult, ReviewSession

    specs = [("t1", 124.0, "8A"), ("t2", 124.0, "9A"), ("t3", 124.0, "8A")]
    analyses = {
        tid: _make_synthetic_analysis(f"/clean/{tid}.wav", bpm=bpm, key_str=key, vocal_level=0.05)
        for tid, bpm, key in specs
    }
    entries = [
        TrackEntry(id=tid, file=analyses[tid].file, bpm=bpm, key=key, lufs=-14.0, cue_in=0, cue_out=56)
        for tid, bpm, key in specs
    ]
    plan = MixPlan(
        tracks=entries,
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="bass_swap", beats=16, tempo_ramp="s_curve",
                curves=AutomationCurves.bass_swap_template(33),
            ),
            TransitionSpec(
                from_id="t2", to_id="t3", style="bass_swap", beats=16, tempo_ramp="s_curve",
                curves=AutomationCurves.bass_swap_template(33),
            ),
        ],
        master=MasterConfig(),
    )

    s1 = ReviewSession(plan, analyses, ddsp_steps=10)
    assert s1.update_transition(0, reason="troca temporária", style="echo_out", reoptimize_ddsp=False)["ok"]
    assert s1.update_transition(0, reason="desfaz sem revert", style="bass_swap", reoptimize_ddsp=False)["ok"]
    res1 = ReviewResult(
        plan=s1.plan, model_id="fake", verdict="approved", summary="ok", highlights=[],
        remaining_recommendations=[], score_before=s1.initial_audit.overall_score,
        score_after=s1.current_audit.overall_score, audit_before=s1.initial_audit,
        audit_after=s1.current_audit, changes=list(s1.changes), turns_used=1, usage={},
        notes_added=[], initial_plan=s1.initial_plan,
    )
    exs1 = reviewed_transitions_from_result(res1)
    assert exs1[0].style == "bass_swap" and exs1[0].original_style == "bass_swap"
    assert exs1[0].style_changed is False and exs1[0].label_origin == "unchanged"
    assert exs1[0].style_flag is None and exs1[0].audit_flags == ()
    assert (
        _example(
            "/a", "/b", style="bass_swap", original_style="bass_swap",
            flags_recorded=True, audit_flags=("BASS_CLASH_HIGH",), style_flag="BASS_CLASH_HIGH",
        ).label_origin == "unchanged"
    )

    s2 = ReviewSession(plan, analyses, ddsp_steps=10)
    assert s2.reorder_setlist(["t1", "t3", "t2"], reason="reordena")["ok"]
    style_after_reorder = s2.plan.transitions[0].style
    free_target = "filter_sweep" if style_after_reorder != "filter_sweep" else "echo_out"
    assert s2.update_transition(0, reason="ajuste no par novo", style=free_target, reoptimize_ddsp=False)["ok"]
    res2 = ReviewResult(
        plan=s2.plan, model_id="fake", verdict="improved", summary="ok", highlights=[],
        remaining_recommendations=[], score_before=s2.initial_audit.overall_score,
        score_after=s2.current_audit.overall_score, audit_before=s2.initial_audit,
        audit_after=s2.current_audit, changes=list(s2.changes), turns_used=1, usage={},
        notes_added=[], initial_plan=s2.initial_plan,
    )
    exs2 = reviewed_transitions_from_result(res2)
    pair_02 = next(ex for ex in exs2 if ex.file_b.endswith("t3.wav"))
    assert pair_02.original_style == style_after_reorder and pair_02.style == free_target
    assert pair_02.style_changed is True and pair_02.label_origin == "free"


def test_transition_stretch_cost_split_exercises_both_ishizaki_slopes() -> None:
    full = transition_stretch_cost(120.0, 132.0, split=False)
    split_cost = transition_stretch_cost(120.0, 132.0, split=True)
    assert abs(full - 0.10) < 1e-9
    assert 0.0 < split_cost < full
    assert abs(split_cost - transition_stretch_cost(132.0, 120.0, split=True)) < 1e-9
    assert abs(split_cost - 0.042325) < 1e-4


# --- Feedback de escuta A/B (incluindo "neither" / "Nenhuma") e convergência ---


def test_listening_feedback_load_v1_compat_and_window_aggregation(tmp_path: Path) -> None:
    library = _library()
    a, b, c, _ = library
    path = tmp_path / "listening_tests.jsonl"
    assert load_listening_feedback(path) == []

    lines = [
        # Linha v1 legada sem bpm_a/analysis_a/rejected_styles (voto positivo)
        json.dumps({
            "v": 1, "test_id": "t1", "file_a": a.file, "file_b": c.file,
            "cue_out_a": 56, "cue_in_b": 0, "beats": 8,
            "rule_style": "loop_out_blend", "net_style": "eq_blend",
            "a_is": "net", "choice": "a", "winner": "net",
        }),
        # Dois votos "neither" na mesma janela: devem unir os 4 estilos rejeitados
        json.dumps({
            "v": 1, "test_id": "t2", "file_a": c.file, "file_b": b.file,
            "cue_out_a": 56, "cue_in_b": 0, "beats": 8,
            "rule_style": "bass_swap", "net_style": "backspin_cut",
            "a_is": "rule", "choice": "neither", "winner": "neither",
            "rejected_styles": ["bass_swap", "backspin_cut"],
        }),
        json.dumps({
            "v": 1, "test_id": "t3", "file_a": c.file, "file_b": b.file,
            "cue_out_a": 56, "cue_in_b": 0, "beats": 8,
            "rule_style": "filter_sweep", "net_style": "echo_out",
            "a_is": "rule", "choice": "neither", "winner": "neither",
            "rejected_styles": ["filter_sweep", "echo_out"],
        }),
        # Janela apenas com empate ("tie"): sem sinal direcional, ignorada na agregação
        json.dumps({
            "v": 1, "test_id": "t4", "file_a": a.file, "file_b": b.file,
            "cue_out_a": 56, "cue_in_b": 0, "beats": 8,
            "rule_style": "bass_swap", "net_style": "echo_out",
            "a_is": "rule", "choice": "same", "winner": "tie",
        }),
        "linha corrompida",
        json.dumps({"winner": "invalido"}),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_listening_feedback(path)
    assert len(loaded) == 4
    assert loaded[0].positive_style == "eq_blend" and loaded[0].rejected_styles == ("loop_out_blend",)
    assert loaded[1].positive_style is None and set(loaded[1].rejected_styles) == {"bass_swap", "backspin_cut"}

    paired, skipped = pair_feedback_with_analyses(loaded, library)
    assert skipped == 0 and len(paired) == 2  # t4 (tie) não gera amostra; t2+t3 agregam em 1 janela
    by_pair = {fb.pair_key: fb for fb, _, _ in paired}
    pos_fb = by_pair[pair_group_key(a.file, c.file)]
    neg_fb = by_pair[pair_group_key(c.file, b.file)]

    assert pos_fb.positive_style == "eq_blend"
    assert pos_fb.bpm_a == a.bpm and pos_fb.bpm_b == c.bpm and pos_fb.camelot_score is not None
    assert neg_fb.positive_style is None
    assert neg_fb.winner == "neither"
    assert set(neg_fb.rejected_styles) == {"bass_swap", "backspin_cut", "filter_sweep", "echo_out"}

    # Voto posterior "neither" rejeitando um estilo antes aprovado limpa o positivo antigo
    later_reject = loaded + [
        ListeningFeedback(
            file_a=a.file, file_b=c.file, cue_out_a=56, cue_in_b=0, beats=8,
            rule_style="eq_blend", net_style="drop_swap", winner="neither",
            rejected_styles=("eq_blend", "drop_swap"),
        ),
    ]
    paired2, _ = pair_feedback_with_analyses(later_reject, library)
    ac_fb = {fb.pair_key: fb for fb, _, _ in paired2}[pair_group_key(a.file, c.file)]
    assert ac_fb.positive_style is None and ac_fb.winner == "neither"
    assert "eq_blend" in ac_fb.rejected_styles and "drop_swap" in ac_fb.rejected_styles


def test_neither_complementary_nll_reduces_rejected_probs_without_exploding_logits() -> None:
    library = _library()
    a, _, c, _ = library
    ctx = build_transition_context(a.profile, c.profile, 56, 0, 16)
    dev = torch.device("cpu")
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss()
    wt = style_weight_table()
    dm = drop_style_mask()

    torch.manual_seed(7)
    model = TransitionPolicyNet(in_features=48, hidden_dim=32)
    # Força confiança inicial alta em dois estilos que serão rejeitados (0=bass_swap, 8=backspin_cut)
    with torch.no_grad():
        model.style_head[-1].bias.zero_()
        model.style_head[-1].bias[0] = 2.5
        model.style_head[-1].bias[8] = 2.5

    rejected = (0, 8)
    sample_neither = _Sample(
        ctx=ctx, label=-1, rule_label=0, weight=3.5, group="g1", rejected=rejected, supervise_curves=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    with torch.no_grad():
        logits0, _ = model(ctx.seq_features)
        probs0 = torch.softmax(logits0[0], dim=-1)
        rej_prob_before = float(probs0[0] + probs0[8])

    for _ in range(40):
        opt.zero_grad()
        per_loss, cls_loss, _, _, _ = _forward_batch(
            model, mixer, loss_fn, wt, [sample_neither], dev, drop_mask=dm,
        )
        # "neither" puro zera mix_loss -> per_loss == _CLS_WEIGHT * cls_loss
        assert torch.allclose(per_loss, 2.0 * cls_loss, atol=1e-5)
        assert float(cls_loss.item()) >= 0.0
        per_loss.mean().backward()
        opt.step()

    with torch.no_grad():
        logits1, _ = model(ctx.seq_features)
        probs1 = torch.softmax(logits1[0], dim=-1)
        rej_prob_after = float(probs1[0] + probs1[8])
        assert rej_prob_after < 0.05 < rej_prob_before
        assert int(logits1.argmax(dim=-1).item()) not in rejected
        # Logits permanecem finitos e controlados (sem explosão de -CE)
        assert torch.isfinite(logits1).all()
        assert float(logits1.abs().max().item()) < 15.0

    # Caso degenerado: todos os estilos rejeitados não gera NaN/Inf
    all_rej = _Sample(
        ctx=ctx, label=-1, rule_label=0, weight=3.5, group="g2",
        rejected=tuple(range(len(TRANSITION_STYLES))), supervise_curves=False,
    )
    per_deg, cls_deg, _, _, _ = _forward_batch(model, mixer, loss_fn, wt, [all_rej], dev, drop_mask=dm)
    assert torch.isfinite(per_deg).all() and float(cls_deg.item()) == 0.0


def test_training_with_ab_feedback_neither_and_win_avoids_rejected_and_converges(tmp_path: Path) -> None:
    library = _library()
    a, b, c, d = library

    # Mistura voto positivo A/B, voto "neither" puro e "neither" com preferred_style
    feedback = [
        ListeningFeedback(
            file_a=a.file, file_b=c.file, cue_out_a=56, cue_in_b=0, beats=16,
            rule_style="bass_swap", net_style="backspin_cut", winner="neither",
            rejected_styles=("bass_swap", "backspin_cut"),
        ),
        ListeningFeedback(
            file_a=c.file, file_b=d.file, cue_out_a=56, cue_in_b=0, beats=16,
            rule_style="bass_swap", net_style="echo_out", winner="net",
            rejected_styles=("bass_swap",),
        ),
        ListeningFeedback(
            file_a=b.file, file_b=a.file, cue_out_a=56, cue_in_b=0, beats=8,
            rule_style="filter_sweep", net_style="vinyl_brake_cut", winner="neither",
            rejected_styles=("filter_sweep", "vinyl_brake_cut"),
            preferred_style="eq_blend",
        ),
    ]
    ckpt = tmp_path / "ab_calibrated.pt"
    model, report = train_policy_net(
        library, output_path=ckpt, epochs=24, n_pairs=64, batch_size=16, lr=3e-3,
        device="cpu", listening_feedback=feedback,
    )
    assert report.ab_feedback_count == 3
    assert report.ab_neither_count == 2
    assert report.ab_avoid_rejected_rate is not None and report.ab_avoid_rejected_rate >= 0.66
    # Pesos por classe nunca explodem acima de 3.0 e o modelo aprende de fato (sem colapso a 4%)
    assert all(w <= 3.0 + 1e-4 for w in report.class_weights.values())
    assert report.style_accuracy >= 0.55

    # Sem votos A/B com rejeição, `ab_avoid_rejected_rate` permanece None (distinguível de 0.0)
    _, plain_rep = train_policy_net(library, epochs=2, n_pairs=16, batch_size=8, device="cpu")
    assert plain_rep.ab_avoid_rejected_rate is None

    # Na janela do voto "neither" puro (a -> c), o modelo deve evitar bass_swap e backspin_cut
    ctx_ac = build_transition_context(a.profile, c.profile, 56, 0, 16, bpm_a=a.bpm, bpm_b=c.bpm)
    pred_style, _, _ = model.predict(ctx_ac)
    assert pred_style not in ("bass_swap", "backspin_cut")

    # Metadados do checkpoint preservam os campos A/B
    meta = torch.load(ckpt, weights_only=True)["metadata"]
    assert meta["ab_feedback_count"] == 3
    assert meta["ab_neither_count"] == 2
    assert meta["ab_avoid_rejected_rate"] == report.ab_avoid_rejected_rate
    TransitionPolicyNet.load_checkpoint(ckpt)


def test_build_transition_context_preserves_full_track_energy_in_seq_features() -> None:
    a = _make_synthetic_analysis("/lib/e_a.wav", bpm=124.0, key_str="8A", energy=0.9)
    b = _make_synthetic_analysis("/lib/e_b.wav", bpm=124.0, key_str="8A", energy=0.9)
    # Outro calmo em A (últimas 16 batidas = 20% do pico da faixa) vs drop alto em B
    rms_a = a.profile.rms.copy()
    rms_a[-16:] = rms_a[0] * 0.2
    prof_a = dataclasses.replace(a.profile, rms=rms_a)
    ctx = build_transition_context(prof_a, b.profile, cue_out_a=len(prof_a), cue_in_b=0, n_beats=16)
    # Canal 0 = e_norm de A, canal 21 = e_norm de B: contraste da faixa inteira preservado com 48 canais
    assert ctx.seq_features.shape == (1, 33, 48)
    assert float(ctx.seq_features[0, :, 0].mean()) < 0.35
    assert float(ctx.seq_features[0, :, 21].mean()) > 0.75

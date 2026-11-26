"""Testes da camada de ML (DDSP Mixer, PsychoacousticLoss, Otimizador, PolicyNet, Trainer) e Sequenciador."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from automix.analysis import find_highlights, find_loop_candidates
from automix.domain import BeatGrid, BeatSpectralProfile, MusicalKey, Section, TrackAnalysis
from automix.ml import (
    DifferentiableDJMixer,
    PsychoacousticMixLoss,
    TransitionPolicyNet,
    build_transition_context,
    decode_mixer_params,
    optimize_transition_ddsp,
    train_policy_net,
)
from automix.planner import (
    AutoMixPlanner,
    CuePairDecision,
    PlanOptions,
    choose_transition_length,
    find_best_loop_in,
    find_best_loop_out,
    select_cue_pair,
    select_internal_cuts,
    sequence_tracks,
    transition_edge_score,
)
from automix.planner.sequencer import target_energy_curve


def _make_track(
    file: str,
    bpm: float,
    camelot: str,
    energy: float,
    vocal_in_outro: float = 0.1,
    vocal_in_intro: float = 0.1,
    n_beats: int = 64,
) -> TrackAnalysis:
    grid = BeatGrid.regular(bpm=bpm, count=n_beats)
    rms = np.full(n_beats, energy, dtype=np.float32)
    low_db = np.full(n_beats, -10.0, dtype=np.float32)
    mid_db = np.full(n_beats, -14.0, dtype=np.float32)
    high_db = np.full(n_beats, -18.0, dtype=np.float32)
    peak = np.full(n_beats, 1.0, dtype=np.float32)
    cent = np.full(n_beats, 1800.0, dtype=np.float32)
    flat = np.full(n_beats, 0.12, dtype=np.float32)
    perc = np.full(n_beats, 0.55, dtype=np.float32)

    voc = np.full(n_beats, 0.08, dtype=np.float32)
    voc[:16] = vocal_in_intro
    voc[-16:] = vocal_in_outro

    key = MusicalKey.parse(camelot)
    chroma = np.full((12, n_beats), 0.05, dtype=np.float32)
    chroma[key.tonic, :] = 1.0
    chroma[(key.tonic + 7) % 12, :] = 0.8
    chroma[(key.tonic + (4 if key.mode == "major" else 3)) % 12, :] = 0.7

    mfcc = np.zeros((13, n_beats), dtype=np.float32)
    mfcc[0, :] = energy * 5.0

    prof = BeatSpectralProfile(
        rms=rms, low_db=low_db, mid_db=mid_db, high_db=high_db,
        peak=peak, centroid=cent, flatness=flat, percussive_ratio=perc,
        vocal_activity=voc, chroma=chroma, mfcc=mfcc,
    )
    emb = tuple(float(x) for x in np.linspace(energy, energy + 0.1, 28))
    return TrackAnalysis(
        file=file, grid=grid, duration=n_beats * 60.0 / bpm,
        key=key, key_confidence=0.85, lufs=-10.0, true_peak_db=-0.5,
        profile=prof, cue_in_candidates=(0, 8), cue_out_candidates=(n_beats - 4, n_beats - 8),
        embedding=emb,
    )


def test_ddsp_boundary_conditions_and_gradients() -> None:
    a = _make_track("a.wav", 124.0, "8A", 0.5)
    b = _make_track("b.wav", 125.0, "9A", 0.55)
    ctx = build_transition_context(a.profile, b.profile, cue_out_a=60, cue_in_b=0, n_beats=16, n_points=33)

    raw = torch.nn.Parameter(torch.zeros((1, 33, 12)))
    dec = decode_mixer_params(raw)
    # Contornos analíticos exatos
    assert abs(float(dec.gain_a[0, 0].detach()) - 1.0) < 1e-6
    assert abs(float(dec.gain_a[0, -1].detach()) - 0.0) < 1e-6
    assert abs(float(dec.gain_b[0, 0].detach()) - 0.0) < 1e-6
    assert abs(float(dec.gain_b[0, -1].detach()) - 1.0) < 1e-6
    assert abs(float(dec.eq_a_low[0, 0].detach()) - 1.0) < 1e-6
    assert abs(float(dec.eq_b_low[0, -1].detach()) - 1.0) < 1e-6

    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss()
    mix = mixer(ctx, dec)
    loss, _ = loss_fn(ctx, dec, mix)
    loss.backward()
    assert raw.grad is not None
    assert float(torch.linalg.norm(raw.grad)) > 1e-5


def test_ddsp_optimizer_beats_equal_power_baseline() -> None:
    """Otimizador DDSP deve melhorar substancialmente o bass clash e a perda total vs equal-power."""
    a = _make_track("a.wav", 124.0, "8A", 0.55, vocal_in_outro=0.65)
    b = _make_track("b.wav", 125.0, "9A", 0.55, vocal_in_intro=0.60)

    curves, metrics = optimize_transition_ddsp(
        a.profile, b.profile, cue_out_a=60, cue_in_b=0, n_beats=16,
        style="bass_swap", steps=80,
    )
    assert metrics["improvement_pct"] > 20.0, f"melhoria DDSP muito baixa: {metrics}"
    # Confirma separação real dos graves (bass swap aprendido!)
    low_overlap = np.mean(np.asarray(curves.eq_a_low) * np.asarray(curves.eq_b_low))
    assert low_overlap < 0.25


def test_policy_net_training_and_checkpoint(tmp_path) -> None:
    tracks = [
        _make_track("t1.wav", 120.0, "8A", 0.40),
        _make_track("t2.wav", 124.0, "9A", 0.65, vocal_in_outro=0.5),
        _make_track("t3.wav", 128.0, "10A", 0.85, vocal_in_intro=0.5),
    ]
    ckpt = tmp_path / "policy.pt"
    model, report = train_policy_net(
        tracks, output_path=ckpt, epochs=8, n_pairs=32, batch_size=16, device="cpu",
    )
    assert ckpt.exists()
    assert report.final_loss < report.initial_loss

    reloaded = TransitionPolicyNet.load_checkpoint(ckpt, device="cpu")
    ctx = build_transition_context(tracks[0].profile, tracks[1].profile, 60, 0, 16)
    style, probs, curves = reloaded.predict(ctx)
    assert style in probs
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert abs(curves.gain_a[0] - 1.0) < 1e-5
    assert abs(curves.gain_b[-1] - 1.0) < 1e-5


def test_sequencer_finds_optimal_harmonic_bpm_chain() -> None:
    # Embaralha uma cadeia perfeita: 118(7A) -> 122(8A) -> 126(9A) -> 130(10A)
    t1 = _make_track("1.wav", 118.0, "7A", 0.30)
    t2 = _make_track("2.wav", 122.0, "8A", 0.50)
    t3 = _make_track("3.wav", 126.0, "9A", 0.70)
    t4 = _make_track("4.wav", 130.0, "10A", 0.90)

    shuffled = [t3, t1, t4, t2]
    ordered = sequence_tracks(shuffled, arc="ascending")
    assert [t.file for t in ordered] == ["1.wav", "2.wav", "3.wav", "4.wav"]


def test_auto_planner_builds_valid_mixplan() -> None:
    tracks = [
        _make_track("a.wav", 122.0, "8A", 0.45),
        _make_track("b.wav", 125.0, "9A", 0.70),
        _make_track("c.wav", 128.0, "10A", 0.85),
    ]
    plan = AutoMixPlanner(PlanOptions(ddsp_steps=40)).plan(tracks)
    plan.validate()
    assert len(plan.tracks) == 3
    assert len(plan.transitions) == 2
    assert all(tr.curves is not None for tr in plan.transitions)


def test_smart_dj_planner_modes_loops_cuts_and_new_styles(tmp_path) -> None:
    """Valida find_loop_candidates, find_highlights, cortes internos, mix_modes e 10 estilos DDSP/PolicyNet."""
    # Constrói 3 faixas longas (160 batidas) com intro, drop, breakdown parado no meio e outro instrumental
    def _long_track(file: str, bpm: float, key: str, base_e: float) -> TrackAnalysis:
        tr = _make_track(file, bpm, key, base_e, n_beats=160)
        rms = tr.profile.rms.copy()
        voc = tr.profile.vocal_activity.copy()
        perc = tr.profile.percussive_ratio.copy()
        rms[:24] = base_e * 0.45          # intro
        rms[24:40] = np.linspace(base_e * 0.5, base_e * 0.95, 16)  # buildup
        rms[40:76] = base_e * 1.15        # drop 1
        rms[76:112] = base_e * 0.25       # breakdown longo e parado (36 batidas!)
        rms[112:140] = base_e * 1.05      # drop 2
        rms[140:] = base_e * 0.50         # outro instrumental
        voc[:] = 0.08
        voc[48:64] = 0.72
        perc[76:112] = 0.12
        perc[140:] = 0.78

        prof = BeatSpectralProfile(
            rms=rms, low_db=tr.profile.low_db, mid_db=tr.profile.mid_db, high_db=tr.profile.high_db,
            peak=tr.profile.peak, centroid=tr.profile.centroid, flatness=tr.profile.flatness,
            percussive_ratio=perc, vocal_activity=voc, chroma=tr.profile.chroma, mfcc=tr.profile.mfcc,
        )
        secs = (
            Section(0, 24, "intro", float(np.mean(rms[:24]))),
            Section(24, 40, "buildup", float(np.mean(rms[24:40]))),
            Section(40, 76, "drop", float(np.mean(rms[40:76]))),
            Section(76, 112, "breakdown", float(np.mean(rms[76:112]))),
            Section(112, 140, "drop", float(np.mean(rms[112:140]))),
            Section(140, 160, "outro", float(np.mean(rms[140:]))),
        )
        loops = find_loop_candidates(prof, secs, tr.grid)
        hls = find_highlights(prof, secs, tr.grid, drop_beat=40)
        assert len(loops) > 0
        assert len(hls) > 0
        return TrackAnalysis(
            file=file, grid=tr.grid, duration=tr.duration,
            key=tr.key, key_confidence=0.9, lufs=-10.0, true_peak_db=-0.5,
            profile=prof, sections=secs, drop=40, risers=((24, 40),),
            cue_in_candidates=(0, 8, 16, 24), cue_out_candidates=(140, 148, 156),
            loop_candidates=loops, highlights=hls, embedding=tr.embedding,
        )

    t1 = _long_track("long1.wav", 124.0, "8A", 0.55)
    t2 = _long_track("long2.wav", 126.0, "9A", 0.65)
    t3 = _long_track("long3.wav", 128.0, "10A", 0.75)

    # Cortes internos devem detectar o breakdown parado [76..112] no modo club
    cuts = select_internal_cuts(t1, solo_start=8, solo_end=148, mix_mode="club")
    assert len(cuts) >= 1
    assert cuts[0].start_beat >= 76 and cuts[0].end_beat <= 112

    # Compara modo full vs quick_mix vs festival
    plan_full = AutoMixPlanner(
        PlanOptions(mix_mode="full", creativity="subtle", ddsp_steps=20, allow_cuts=False, allow_loops=False)
    ).plan([t1, t2, t3])
    plan_quick = AutoMixPlanner(
        PlanOptions(mix_mode="quick_mix", creativity="club", ddsp_steps=20)
    ).plan([t1, t2, t3])
    plan_fest = AutoMixPlanner(
        PlanOptions(mix_mode="festival", creativity="festival", ddsp_steps=20)
    ).plan([t1, t2, t3])

    for p in (plan_full, plan_quick, plan_fest):
        p.validate()

    # Quick mix deve ser significativamente mais enxuto que Full
    beats_full = sum(e.effective_beats for e in plan_full.tracks)
    beats_quick = sum(e.effective_beats for e in plan_quick.tracks)
    assert beats_quick < beats_full

    # Otimizador DDSP aceita os 3 novos estilos
    for new_style in ("loop_out_blend", "backspin_cut", "riser_drop_swap"):
        curves, metrics = optimize_transition_ddsp(
            t1.profile, t2.profile, cue_out_a=148, cue_in_b=16, n_beats=16,
            style=new_style, steps=30,  # type: ignore[arg-type]
        )
        assert abs(curves.gain_a[0] - 1.0) < 1e-5
        assert abs(curves.gain_b[-1] - 1.0) < 1e-5
        assert np.isfinite(metrics["total"])
        assert np.isfinite(metrics["improvement_pct"])

    # Retrocompatibilidade de checkpoint legado com 7 estilos
    legacy_net = TransitionPolicyNet(n_styles=7)
    legacy_path = tmp_path / "legacy_7.pt"
    legacy_net.save_checkpoint(legacy_path)
    loaded_legacy = TransitionPolicyNet.load_checkpoint(legacy_path, device="cpu")
    assert loaded_legacy.n_styles == 7
    ctx = build_transition_context(t1.profile, t2.profile, 148, 16, 16)
    st_leg, probs_leg, _ = loaded_legacy.predict(ctx)
    assert st_leg in probs_leg
    assert len(probs_leg) == 7


def _make_structured_long_track(
    file: str,
    bpm: float,
    camelot: str,
    energy: float,
    *,
    n_beats: int = 224,
    drop_at: int = 64,
    second_drop: int = 144,
    intro_energy: float = 0.25,
    intro_perc: float = 0.22,
    vocal_in_mid: float = 0.05,
) -> TrackAnalysis:
    tr = _make_track(file, bpm, camelot, energy, n_beats=n_beats)
    rms = np.full(n_beats, energy * 0.45, dtype=np.float32)
    low_db = np.full(n_beats, -16.0, dtype=np.float32)
    perc = np.full(n_beats, 0.45, dtype=np.float32)
    voc = np.full(n_beats, 0.04, dtype=np.float32)

    # Intro -> Buildup -> Drop 1 -> Breakdown -> Drop 2 -> Outro
    rms[: drop_at - 16] = energy * intro_energy
    perc[: drop_at - 16] = intro_perc
    rms[drop_at - 16 : drop_at] = np.linspace(energy * 0.45, energy * 0.90, 16)
    low_db[drop_at - 16 : drop_at] = -18.0
    rms[drop_at : drop_at + 40] = energy * 1.15
    low_db[drop_at : drop_at + 40] = -4.0
    perc[drop_at : drop_at + 40] = 0.65

    rms[drop_at + 40 : second_drop - 16] = energy * 0.30
    perc[drop_at + 40 : second_drop - 16] = 0.20
    voc[drop_at + 12 : drop_at + 28] = vocal_in_mid

    rms[second_drop - 16 : second_drop] = np.linspace(energy * 0.40, energy * 0.90, 16)
    rms[second_drop : second_drop + 40] = energy * 1.10
    low_db[second_drop : second_drop + 40] = -4.5
    perc[second_drop : second_drop + 40] = 0.62

    rms[second_drop + 40 :] = energy * 0.45
    perc[second_drop + 40 :] = 0.72

    prof = BeatSpectralProfile(
        rms=rms,
        low_db=low_db,
        mid_db=tr.profile.mid_db,
        high_db=tr.profile.high_db,
        peak=tr.profile.peak,
        centroid=tr.profile.centroid,
        flatness=tr.profile.flatness,
        percussive_ratio=perc,
        vocal_activity=voc,
        chroma=tr.profile.chroma,
        mfcc=tr.profile.mfcc,
    )
    secs = (
        Section(0, drop_at - 16, "intro", float(np.mean(rms[: drop_at - 16]))),
        Section(drop_at - 16, drop_at, "buildup", float(np.mean(rms[drop_at - 16 : drop_at]))),
        Section(drop_at, drop_at + 40, "drop", float(np.mean(rms[drop_at : drop_at + 40]))),
        Section(drop_at + 40, second_drop - 16, "breakdown", float(np.mean(rms[drop_at + 40 : second_drop - 16]))),
        Section(second_drop - 16, second_drop, "buildup", float(np.mean(rms[second_drop - 16 : second_drop]))),
        Section(second_drop, second_drop + 40, "drop", float(np.mean(rms[second_drop : second_drop + 40]))),
        Section(second_drop + 40, n_beats, "outro", float(np.mean(rms[second_drop + 40 :]))),
    )
    loops = find_loop_candidates(prof, secs, tr.grid)
    hls = find_highlights(prof, secs, tr.grid, drop_beat=drop_at)
    return TrackAnalysis(
        file=file,
        grid=tr.grid,
        duration=tr.duration,
        key=tr.key,
        key_confidence=0.92,
        lufs=-10.0,
        true_peak_db=-0.5,
        profile=prof,
        sections=secs,
        drop=drop_at,
        risers=((drop_at - 16, drop_at), (second_drop - 16, second_drop)),
        cue_in_candidates=(0, 16, drop_at - 16),
        cue_out_candidates=(drop_at + 40, second_drop + 40, n_beats - 16),
        loop_candidates=loops,
        highlights=hls,
        embedding=tr.embedding,
    )


def test_transition_lengths_archetypes_drop_sustain_and_sequencer_wave() -> None:
    a = _make_structured_long_track("long_a.wav", 124.0, "8A", 0.55, n_beats=224)
    b = _make_structured_long_track("long_b.wav", 124.5, "8A", 0.65, n_beats=224)
    c_fast = _make_structured_long_track("fast_c.wav", 150.0, "3B", 0.80, n_beats=224)

    # 1. Desbloqueia 32/64 batidas em club/full e 4/8 batidas para drop_x_drop / cortes extremos
    assert choose_transition_length(a, b, camelot_score=1.0, mix_mode="club") in (32, 64)
    assert choose_transition_length(a, b, camelot_score=1.0, mix_mode="full") == 64
    assert choose_transition_length(a, c_fast, camelot_score=0.35, mix_mode="club", creativity="festival") == 4
    assert choose_transition_length(
        a, b, camelot_score=0.50, mix_mode="club", creativity="festival", archetype="drop_x_drop",
    ) == 4

    # 2. CuePairDecision mantém retrocompatibilidade e avalia arquétipos + entrega exata de drop + Turrell sustain
    legacy_dec = CuePairDecision(100, 16, 16, 0.0, 0.1, 0.1, 0.9)
    assert legacy_dec.archetype == "outro_intro"

    dec_ab = select_cue_pair(a, b, camelot_score=1.0, mix_mode="club", creativity="festival")
    assert dec_ab.archetype in ("drop_outro_x_buildup_drop", "drop_x_drop", "drop_x_intro_buildup", "outro_x_intro")
    if dec_ab.archetype in ("drop_outro_x_buildup_drop", "drop_x_drop"):
        # Entrega do drop de B no ponto de troca: o meio da virada
        assert min(abs((dec_ab.cue_in_b + dec_ab.transition_beats // 2) - d) for d in (64, 144)) <= 2
    # Turrell (2025): se A tiver drop em 64, não pode sair antes de 64 + 32 = 96
    dec_sustain = select_cue_pair(
        a, b, camelot_score=0.95, min_cue_in_a=48, requested_beats=16,
        mix_mode="festival", creativity="festival", min_drop_sustain_until=96,
    )
    assert dec_sustain.cue_out_a >= 96

    # 3. Sequenciador não penaliza energia ascendente e target_energy_curve produz ondas macro
    low_t = _make_track("lo.wav", 124.0, "8A", 0.35)
    high_t = _make_track("hi.wav", 124.0, "8A", 0.70)
    assert transition_edge_score(low_t, high_t) >= transition_edge_score(high_t, low_t)
    wave = target_energy_curve(8, "club_peak")
    assert float(np.ptp(wave)) > 0.18


def test_drop_of_b_lands_on_the_swap_point_of_drop_transitions() -> None:
    from automix.planner import DROP_ARCHETYPES, drop_delivery_beat
    from automix.planner.cue_selector import _classify_archetype, _track_drops

    tracks = [
        _make_structured_long_track("w1.wav", 124.0, "8A", 0.55, n_beats=224),
        _make_structured_long_track("w2.wav", 124.5, "8A", 0.62, n_beats=224, drop_at=72, second_drop=152),
        _make_structured_long_track("w3.wav", 125.0, "9A", 0.70, n_beats=224, drop_at=56, second_drop=136),
        _make_structured_long_track("w4.wav", 125.5, "9A", 0.78, n_beats=224),
    ]
    by_file = {t.file: t for t in tracks}
    n_drop_tr = 0
    for mode, creativity in (("club", "club"), ("club", "festival"), ("festival", "festival")):
        plan = AutoMixPlanner(PlanOptions(
            energy_arc="keep_order", mix_mode=mode, creativity=creativity, ddsp_steps=2,  # type: ignore[arg-type]
        )).plan(tracks)
        for i, tr in enumerate(plan.transitions):
            ea, eb = plan.tracks[i], plan.tracks[i + 1]
            a, b = by_file[ea.file], by_file[eb.file]
            arch, _, _ = _classify_archetype(a, b, ea.cue_out, eb.cue_in, tr.beats, _track_drops(a), _track_drops(b))
            if arch not in DROP_ARCHETYPES:
                continue
            n_drop_tr += 1
            mid = drop_delivery_beat(eb.cue_in, tr.beats)
            assert min(abs(mid - d) for d in _track_drops(b)) <= 2, (mode, creativity, eb.cue_in, tr.beats)
            assert tr.loop_b is None  # o teaser atrasaria B e tiraria o drop do ponto de troca
            half = float(tr.beats // 2)
            if tr.style == "riser_drop_swap":
                assert tr.fx_out is not None and abs(tr.fx_out.at_beat + tr.fx_out.duration_beats - half) < 1e-6
                if tr.fx_in is not None:
                    assert tr.fx_in.kind == "sub_drop" and abs(tr.fx_in.at_beat - half) < 1e-6
            if tr.style in ("drop_swap", "riser_drop_swap") and tr.curves is not None:
                c = tr.curves
                b_low = np.asarray(c.gain_b) * np.asarray(c.eq_b_low)
                a_low = np.asarray(c.gain_a) * np.asarray(c.eq_a_low)
                swap_u = float(np.asarray(c.u)[int(np.argmax(b_low >= a_low))])
                assert 0.45 <= swap_u <= 0.55, (tr.style, swap_u)
    assert n_drop_tr >= 2, "os sets de teste deviam ter viradas que entregam drop"


def test_track_drops_never_returns_near_duplicates() -> None:
    from automix.planner.cue_selector import _track_drops

    a = _make_structured_long_track("dd.wav", 124.0, "8A", 0.55, n_beats=224)
    # `drop` da análise antiga a 2 batidas de um drop detectado: não vira um segundo drop
    near = _track_drops(dataclasses.replace(a, drop=66))
    assert near == [64, 144]
    assert all(b - x >= 32 for x, b in zip(near, near[1:]))
    # Longe dos outros (análise editada à mão), entra
    assert _track_drops(dataclasses.replace(a, drop=104)) == [64, 104, 144]


def test_loop_modes_loop_in_dual_loop_creativity_diversity_and_drum_swap(tmp_path) -> None:
    # Faixas com intro real mais suave (e_win ~ 0.12, perc_win ~ 0.22) e contraste tonal
    a = _make_structured_long_track("s1.wav", 124.0, "8A", 0.55, n_beats=192, intro_energy=0.28, intro_perc=0.22)
    b = _make_structured_long_track("s2.wav", 124.5, "3B", 0.65, n_beats=192, intro_energy=0.28, intro_perc=0.22)
    c = _make_structured_long_track("s3.wav", 125.0, "8A", 0.70, n_beats=192, intro_energy=0.30, intro_perc=0.24)
    d = _make_structured_long_track("s4.wav", 125.5, "9A", 0.75, n_beats=192, intro_energy=0.30, intro_perc=0.24)
    e = _make_structured_long_track("s5.wav", 126.0, "10A", 0.80, n_beats=192, intro_energy=0.30, intro_perc=0.24)

    # Relaxamento do Loop-In Tease (e_win >= 0.10, perc_win >= 0.18) e seleção musical de modos
    lp_in = find_best_loop_in(b, cue_in=0, transition_beats=16, creativity="club")
    assert lp_in is not None
    assert lp_in.role == "loop_in"

    lp_out_fest = find_best_loop_out(a, cue_out=len(a.profile), transition_beats=16, creativity="festival")
    assert lp_out_fest is not None
    assert lp_out_fest.mode in ("roll_halving", "ramp_hpf", "echo_fade")

    # Política neural degenerada prevendo sempre "bass_swap": variedade deve atuar fora de subtle
    const_net = TransitionPolicyNet()
    with torch.no_grad():
        for p in const_net.style_head.parameters():
            p.zero_()
        const_net.style_head[-1].bias[0] = 10.0  # índice 0 = "bass_swap"
    ckpt = tmp_path / "const_bass.pt"
    const_net.save_checkpoint(ckpt)

    plan_div = AutoMixPlanner(PlanOptions(
        mix_mode="club",
        creativity="festival",
        use_stems=True,
        ddsp_steps=15,
        model_path=ckpt,
    )).plan([a, b, c, d, e])
    plan_div.validate()
    styles = [tr.style for tr in plan_div.transitions]
    for k in range(len(styles) - 2):
        assert not (styles[k] == styles[k + 1] == styles[k + 2]), f"3 idênticos seguidos: {styles}"

    # Verifica ativação de drum_swap em contraste harmônico (8A -> 3B)
    assert any(tr.stem_mode == "drum_swap" and tr.use_stems for tr in plan_div.transitions)

    # Loop-In Tease (e Dual-Loop) só quando a virada não entrega um drop de B: aqui todas entregam
    def _without_drops(t: TrackAnalysis) -> TrackAnalysis:
        n = len(t.profile)
        flat = dataclasses.replace(
            t.profile,
            rms=np.full(n, float(np.median(t.profile.rms)), dtype=np.float32),
            low_db=np.full(n, -8.0, dtype=np.float32),
        )
        return dataclasses.replace(t, profile=flat, drop=None)

    assert all(tr.loop_b is None for tr in plan_div.transitions)
    plan_tease = AutoMixPlanner(PlanOptions(
        mix_mode="club", creativity="festival", use_stems=True, ddsp_steps=2, model_path=ckpt,
        energy_arc="keep_order",
    )).plan([a, _without_drops(b), c])
    assert plan_tease.transitions[0].loop_b is not None
    assert plan_tease.transitions[0].loop_a is not None

    # Política prevendo sempre "stem_vocal_bridge" com vocal_overlap=0 não deve gerar use_stems=False
    stem_net = TransitionPolicyNet()
    with torch.no_grad():
        for p in stem_net.style_head.parameters():
            p.zero_()
        stem_net.style_head[-1].bias[4] = 10.0  # índice 4 = "stem_vocal_bridge"
    stem_ckpt = tmp_path / "const_stem.pt"
    stem_net.save_checkpoint(stem_ckpt)
    plan_stem = AutoMixPlanner(PlanOptions(
        mix_mode="club", creativity="subtle", use_stems=False, ddsp_steps=15, model_path=stem_ckpt,
    )).plan([a, c])
    assert plan_stem.transitions[0].style == "stem_vocal_bridge"
    assert plan_stem.transitions[0].use_stems is True

    # Verifica que style == "filter_sweep" usa as curvas DDSP de filtro sem duplicar fx_out="filter_sweep"
    flt_net = TransitionPolicyNet()
    with torch.no_grad():
        for p in flt_net.style_head.parameters():
            p.zero_()
        flt_net.style_head[-1].bias[2] = 10.0  # índice 2 = "filter_sweep"
    flt_ckpt = tmp_path / "const_flt.pt"
    flt_net.save_checkpoint(flt_ckpt)
    plan_flt = AutoMixPlanner(PlanOptions(
        mix_mode="club", creativity="subtle", ddsp_steps=15, model_path=flt_ckpt,
    )).plan([a, c])
    assert plan_flt.transitions[0].style == "filter_sweep"
    assert plan_flt.transitions[0].fx_out is None
    assert plan_flt.transitions[0].curves is not None
    fa = np.asarray(plan_flt.transitions[0].curves.filter_a_knob)
    fb = np.asarray(plan_flt.transitions[0].curves.filter_b_knob)
    assert float(np.min(fa)) >= -1e-6 and float(np.min(np.diff(fa))) >= -1e-6
    assert float(np.max(fb)) <= 1e-6 and float(np.min(np.diff(fb))) >= -1e-6
    assert max(float(np.max(np.abs(fa))), float(np.max(np.abs(fb)))) > 0.02


def test_schedule_solo_fx_vocal_protection_and_secondary_drop() -> None:
    """_schedule_solo_fx_and_loops protege vocais ativos contra stutter/roll e alcança o 2º drop na zona solo."""
    from automix.planner.auto import _schedule_solo_fx_and_loops

    base = _make_structured_long_track("solo_smart.wav", 124.0, "8A", 0.65, n_beats=224, drop_at=64, second_drop=144)
    # 1. Zona solo [80..200] não contém drop_at=64, mas contém second_drop=144!
    fx_sec, _ = _schedule_solo_fx_and_loops(
        base, solo_start=80, solo_end=200, track_index=1, creativity="festival", add_fx=True, allow_loops=True,
    )
    assert any(f.kind == "sub_drop" and abs(f.at_beat - 144.0) < 1e-6 for f in fx_sec)

    # 2. Com vocal forte na subida [60..64], faixas de índice 0 e 2 evitam beat_repeat / slip_roll
    voc_heavy = base.profile.vocal_activity.copy()
    voc_heavy[56:64] = 0.82
    trk_voc = dataclasses.replace(base, profile=dataclasses.replace(base.profile, vocal_activity=voc_heavy))
    for t_idx in (0, 2):
        fx_v, _ = _schedule_solo_fx_and_loops(
            trk_voc, solo_start=16, solo_end=112, track_index=t_idx, creativity="club", add_fx=True, allow_loops=False,
        )
        assert all(f.kind not in ("beat_repeat", "slip_roll") for f in fx_v)
        assert any(f.kind in ("noise_riser", "filter_sweep") for f in fx_v)

"""Testes da camada de ML (DDSP Mixer, PsychoacousticLoss, Otimizador, PolicyNet, Trainer) e Sequenciador."""

from __future__ import annotations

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
from automix.planner import AutoMixPlanner, PlanOptions, select_internal_cuts, sequence_tracks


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

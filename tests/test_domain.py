"""Testes matemáticos da camada de domínio puro (`BeatGrid`, `TempoRamp`, `MusicalKey`, `MixPlan`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from automix.domain import (
    AutomationCurves,
    BeatCut,
    BeatGrid,
    BeatSpectralProfile,
    EffectSpec,
    LoopSpec,
    MasterConfig,
    MixPlan,
    MusicalKey,
    TempoRamp,
    TrackEntry,
    TransitionSpec,
    chroma_to_tonnetz,
    erb_roughness_proxy,
    harmonic_compatibility,
    tiv_beatwise_similarity,
    tonnetz_distance,
)
from automix.io import load_mixplan, save_mixplan


def test_beatgrid_bijection_and_snapping() -> None:
    grid = BeatGrid.regular(bpm=125.0, count=64, offset=0.25, beats_per_bar=4, first_downbeat=1)
    assert math.isclose(grid.bpm, 125.0, rel_tol=1e-9)
    assert grid.downbeat_phase == 1

    for b in (-2.5, 0.0, 3.25, 17.8, 63.0, 70.4):
        t = grid.time(b)
        assert math.isclose(grid.beat(t), b, abs_tol=1e-9)

    assert grid.snap_to_bar(5.1) == 5
    assert grid.snap_to_bar(6.9) == 5
    assert grid.snap_to_bar(7.1) == 9
    assert grid.snap_to_phrase(15.0, phrase_bars=4) == 17


@pytest.mark.parametrize("curve", ["constant", "linear", "s_curve"])
@pytest.mark.parametrize("b0,b1", [(120.0, 128.0), (132.0, 118.0), (124.0, 124.0)])
def test_tempo_ramp_exact_calculus_and_inverse(curve: str, b0: float, b1: float) -> None:
    ramp = TempoRamp(bpm_start=b0, bpm_end=b1, beats=32.0, curve=curve)  # type: ignore[arg-type]

    # 1. Confirma integral analítica contra quadratura numérica exata (scipy.integrate.quad)
    for phi in (0.0, 4.5, 16.0, 27.3, 32.0):
        t_ana = float(ramp.time(phi))
        t_num, _ = integrate.quad(lambda p: 60.0 / float(ramp.bpm_at_beat(p)), 0.0, phi)
        assert math.isclose(t_ana, t_num, rel_tol=1e-8, abs_tol=1e-9)

        # 2. Confirma inversibilidade exata phi(t(phi)) == phi
        phi_back = float(ramp.beat(t_ana))
        assert math.isclose(phi_back, phi, abs_tol=1e-8)

    # 3. Teorema da média geométrica para S-curve: T = 60*N / sqrt(B0 * B1)
    if curve == "s_curve":
        expected = 60.0 * 32.0 / math.sqrt(b0 * b1)
        assert math.isclose(ramp.duration, expected, rel_tol=1e-10)


def test_camelot_roundtrip_and_harmony() -> None:
    # Testa todas as 24 chaves Camelot (1A..12A e 1B..12B)
    seen: set[tuple[int, str]] = set()
    for num in range(1, 13):
        for letter in ("A", "B"):
            code = f"{num}{letter}"
            k = MusicalKey.parse(code)
            assert k.camelot == code
            assert MusicalKey.parse(k.name) == k
            assert MusicalKey.parse(k.short_name) == k
            seen.add((k.tonic, k.mode))
    assert len(seen) == 24

    am = MusicalKey.parse("8A")
    cmaj = MusicalKey.parse("8B")
    em = MusicalKey.parse("9A")
    bm = MusicalKey.parse("10A")
    bbm = MusicalKey.parse("3A")  # +1 semitom de Am

    assert harmonic_compatibility(am, am).score == 1.0
    assert harmonic_compatibility(am, cmaj).relation == "relative"
    assert harmonic_compatibility(am, em).relation == "adjacent_fifth"
    assert harmonic_compatibility(am, bm).relation == "energy_boost"

    # ±1 semitom: Am (8A) -> Bbm (3A) pode ser transposto -1 semitom para virar exato!
    shift_match = harmonic_compatibility(am, bbm, allow_pitch_shift=True)
    assert shift_match.pitch_shift == -1
    assert shift_match.score > 0.90


def test_tonnetz_distance_bounds() -> None:
    # Tríade de Dó Maior vs Dó Maior = distância 0
    c_maj = np.zeros((12, 4), dtype=np.float64)
    c_maj[[0, 4, 7], :] = 1.0
    f_sharp_maj = np.zeros((12, 4), dtype=np.float64)
    f_sharp_maj[[6, 10, 1], :] = 1.0  # trítono (máxima distância harmônica)

    assert chroma_to_tonnetz(c_maj).shape == (6, 4)
    assert np.allclose(tonnetz_distance(c_maj, c_maj), 0.0, atol=1e-9)
    d_tritone = tonnetz_distance(c_maj, f_sharp_maj)
    assert np.all(d_tritone > 0.45)


def test_mixplan_yaml_roundtrip(tmp_path) -> None:
    plan = MixPlan(
        master=MasterConfig(sample_rate=44100, target_lufs=-14.0),
        tracks=[
            TrackEntry(
                id="t1", file="a.wav", bpm=122.0, key="8A", lufs=-10.0, cue_in=0, cue_out=64,
                fx=(
                    EffectSpec(kind="beat_repeat", at_beat=32.0, duration_beats=4.0, params={"divisions": [0.5, 0.25]}),
                ),
            ),
            TrackEntry(id="t2", file="b.wav", bpm=125.0, key="9A", lufs=-9.5, cue_in=0, cue_out=64),
        ],
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="bass_swap", beats=16, tempo_ramp="s_curve",
                curves=AutomationCurves.bass_swap_template(17),
                metrics={"ddsp_improvement_pct": 42.5},
            ),
        ],
        notes=["teste ok"],
    )
    out = save_mixplan(plan, tmp_path / "mix.yaml")
    loaded = load_mixplan(out)
    assert len(loaded.tracks) == 2
    assert len(loaded.transitions) == 1
    assert loaded.transitions[0].style == "bass_swap"
    assert loaded.tracks[0].fx[0].kind == "beat_repeat"
    assert loaded.transitions[0].curves is not None
    assert len(loaded.transitions[0].curves.u) == 17


def test_mixplan_smart_dj_fields_roundtrip_and_validation(tmp_path) -> None:
    """Testa serialização YAML e validação de mix_mode, creativity, cuts, loops, loop_a e loop_b."""
    plan = MixPlan(
        master=MasterConfig(
            sample_rate=44100, target_lufs=-14.0, mix_mode="quick_mix", creativity="festival",
        ),
        tracks=[
            TrackEntry(
                id="t1", file="a.wav", bpm=124.0, key="8A", lufs=-10.0, cue_in=8, cue_out=128,
                loops=(
                    LoopSpec(at_beat=32.0, length_beats=4.0, repeats=2, mode="ramp_hpf", role="solo_hook"),
                ),
                cuts=(BeatCut(start_beat=48, end_beat=64, reason="breakdown longo"),),
            ),
            TrackEntry(id="t2", file="b.wav", bpm=126.0, key="9A", lufs=-9.5, cue_in=16, cue_out=112),
        ],
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="loop_out_blend", beats=16, tempo_ramp="s_curve",
                loop_a=LoopSpec(at_beat=112.0, length_beats=4.0, repeats=4, mode="ramp_hpf", role="loop_out"),
                loop_b=LoopSpec(at_beat=16.0, length_beats=4.0, repeats=2, mode="repeat", role="loop_in"),
                fx_out=EffectSpec(kind="noise_riser", at_beat=0.0, duration_beats=8.0, params={"mode": "up"}),
                curves=AutomationCurves.bass_swap_template(17),
            ),
        ],
    )
    plan.validate()
    # (128 - 8) - 16 (corte) + 4 (1 repetição extra do loop de 4b × 2) = 108.0
    assert plan.tracks[0].effective_beats == 108.0

    out = save_mixplan(plan, tmp_path / "smart_mix.yaml")
    loaded = load_mixplan(out)
    loaded.validate()
    assert loaded.master.mix_mode == "quick_mix"
    assert loaded.master.creativity == "festival"
    assert len(loaded.tracks[0].loops) == 1
    assert loaded.tracks[0].loops[0].mode == "ramp_hpf"
    assert len(loaded.tracks[0].cuts) == 1
    assert loaded.tracks[0].cuts[0].start_beat == 48
    assert loaded.tracks[0].cuts[0].end_beat == 64
    assert loaded.transitions[0].style == "loop_out_blend"
    assert loaded.transitions[0].loop_a is not None
    assert loaded.transitions[0].loop_a.length_beats == 4.0
    assert loaded.transitions[0].loop_b is not None
    assert loaded.transitions[0].fx_out is not None
    assert loaded.transitions[0].fx_out.kind == "noise_riser"

    # Corte que invade a zona de transição deve falhar em validate()
    bad_plan = MixPlan(
        tracks=[
            TrackEntry(
                id="t1", file="a.wav", bpm=124.0, key="8A", lufs=-10.0, cue_in=0, cue_out=64,
                cuts=(BeatCut(start_beat=44, end_beat=56),),  # invade [48, 64] da transição de 16b
            ),
            TrackEntry(id="t2", file="b.wav", bpm=124.0, key="8A", lufs=-10.0, cue_in=0, cue_out=64),
        ],
        transitions=[TransitionSpec(from_id="t1", to_id="t2", style="bass_swap", beats=16)],
    )
    with pytest.raises(ValueError, match="corte"):
        bad_plan.validate()


def test_beatgrid_regularized_removes_tracker_jitter_and_outliers() -> None:
    """Grade de tracker por quadros (hop 512 => ~11.6 ms) + erros pontuais vira grade suave e precisa."""
    sr, hop, bpm = 44100, 512, 128.0
    truth = 0.37 + np.arange(160) * (60.0 / bpm)
    quantized = np.round(truth * sr / hop) * hop / sr
    noisy = quantized.copy()
    noisy[[20, 21, 75, 130]] += np.array([0.025, -0.03, 0.04, -0.035])  # outliers de 25-40 ms

    raw = BeatGrid(times=tuple(noisy))
    reg = raw.regularized()
    err = np.abs(np.asarray(reg.times) - truth)
    assert np.max(np.abs(noisy - truth)) > 0.03
    assert np.max(err) < 0.0025, f"erro máximo após regularização: {np.max(err) * 1000:.2f} ms"
    # Andamento local estável: nada de degraus de ±2.7% batida a batida
    local = np.array([reg.local_bpm(i) for i in range(len(truth) - 1)])
    assert np.all(np.abs(local - bpm) < 0.35)
    # Grade perfeita permanece (praticamente) intacta; vetorização inversa é exata
    exact = BeatGrid.regular(bpm=bpm, count=64, offset=0.1)
    assert np.allclose(exact.regularized().times, exact.times, atol=1e-9)
    t = np.array([0.05, 0.6, 3.3, 40.0])
    assert np.allclose(exact.times_array(exact.beats_array(t)), t, atol=1e-9)
    assert exact.shifted(0.02).time(5) == pytest.approx(exact.time(5) + 0.02)


def test_tiv_beatwise_similarity_and_erb_roughness() -> None:
    c_maj = np.zeros((12, 6), dtype=np.float64)
    c_maj[[0, 4, 7], :] = 1.0
    a_min = np.zeros((12, 6), dtype=np.float64)
    a_min[[9, 0, 4], :] = 1.0
    c_sharp_maj = np.zeros((12, 6), dtype=np.float64)
    c_sharp_maj[[1, 5, 8], :] = 1.0
    f_sharp_maj = np.zeros((12, 6), dtype=np.float64)
    f_sharp_maj[[6, 10, 1], :] = 1.0

    sim_same = tiv_beatwise_similarity(c_maj, 2.5 * c_maj)
    sim_rel = tiv_beatwise_similarity(c_maj, a_min)
    sim_tritone = tiv_beatwise_similarity(c_maj, f_sharp_maj)
    assert sim_same.shape == (6,)
    assert np.allclose(sim_same, 1.0, atol=1e-9)
    assert np.all((sim_rel > sim_tritone) & (sim_rel <= 1.0) & (sim_tritone >= 0.0))

    # ERB roughness (Gebhardt et al. DAFx-15): uníssono=0, meio-tom alto, tríade igual << choque cromático
    c_note = np.zeros((12, 4), dtype=np.float64)
    c_note[0, :] = 1.0
    cs_note = np.zeros((12, 4), dtype=np.float64)
    cs_note[1, :] = 1.0
    assert np.allclose(erb_roughness_proxy(c_note, c_note), 0.0, atol=1e-9)
    r_semi = erb_roughness_proxy(c_note, cs_note)
    assert np.all((r_semi > 0.85) & (r_semi <= 1.0))

    r_cons = erb_roughness_proxy(c_maj, c_maj)
    r_clash = erb_roughness_proxy(c_maj, c_sharp_maj)
    assert np.all(r_cons < 0.05)
    assert np.all(r_clash > 5.0 * r_cons)

    # Silêncio tratado sem NaN
    zeros = np.zeros((12, 4), dtype=np.float64)
    assert np.allclose(erb_roughness_proxy(zeros, c_note), 0.0)
    assert np.allclose(tiv_beatwise_similarity(zeros, zeros), 1.0)


def test_beat_profile_integrated_power_ref_and_roundtrip() -> None:
    n = 32
    low_db = np.full(n, -24.0, dtype=np.float32)
    low_db[:16] = -6.0
    prof = BeatSpectralProfile(
        rms=np.full(n, 0.3, dtype=np.float32),
        low_db=low_db,
        mid_db=np.full(n, -14.0, dtype=np.float32),
        high_db=np.full(n, -18.0, dtype=np.float32),
        peak=np.ones(n, dtype=np.float32),
        centroid=np.full(n, 1600.0, dtype=np.float32),
        flatness=np.full(n, 0.1, dtype=np.float32),
        percussive_ratio=np.full(n, 0.5, dtype=np.float32),
        vocal_activity=np.zeros(n, dtype=np.float32),
        chroma=np.ones((12, n), dtype=np.float32),
        mfcc=np.zeros((13, n), dtype=np.float32),
    )
    lp, mp, hp = prof.band_linear_power()
    assert lp.shape == (n,) and mp.shape == (n,) and hp.shape == (n,)
    assert lp[0] > 10.0 * lp[-1]
    ref = prof.integrated_power_ref()
    outro_pow = float(np.mean((lp + mp + hp)[16:]))
    assert ref > 2.0 * outro_pow
    # to_dict / from_dict retrocompatível
    rebuilt = BeatSpectralProfile.from_dict(prof.to_dict())
    assert math.isclose(rebuilt.integrated_power_ref(), ref, rel_tol=1e-3)

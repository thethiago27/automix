"""Testes do motor de render: emendas sem perda de conteúdo, sem buracos e com o pulso contínuo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from automix.domain import BeatCut, EffectSpec, LoopSpec, MasterConfig, MixPlan, TrackEntry, TransitionSpec
from automix.render import TimelinePart, assemble_timeline, build_tracklist_and_cue, render_mix


def test_assemble_timeline_is_lossless_for_identical_overlaps() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 10_000)).astype(np.float32)
    parts = [
        TimelinePart(audio=x[:, : 4000 + 300], tail=300),       # sobrepõe o início do próximo
        TimelinePart(audio=x[:, 4000:7000]),
        TimelinePart(audio=x[:, 7000 - 200 :], lead=200),       # sobrepõe o fim do anterior
    ]
    out, spans = assemble_timeline(parts, sr=44100)
    assert spans == [(0, 4000), (4000, 7000), (7000, 10_000)]
    assert out.shape == x.shape
    assert np.max(np.abs(out - x)) < 1e-5, "a emenda pulou, repetiu ou alterou o áudio"


def _track(path: Path, bpm: float, pad_hz: float, sr: int = 44100, seconds: float = 32.0) -> Path:
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = 0.1 * np.sin(2 * np.pi * pad_hz * t)
    kt = np.arange(int(0.12 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-kt * 40)) * kt) * np.exp(-kt * 25)
    for b in np.arange(0.0, seconds - 0.2, 60.0 / bpm):
        i = int(round(b * sr))
        y[i : i + len(kick)] += kick[: max(0, min(len(kick), n - i))]
    sf.write(str(path), np.stack([y, y], axis=1).astype(np.float32), sr, subtype="FLOAT")
    return path


def test_render_mix_transition_is_gapless_and_keeps_the_pulse(tmp_path: Path) -> None:
    """Regressão do "engasgo": buraco de ~90 ms + repetição no fim de cada virada e kicks derivando."""
    sr = 44100
    a = _track(tmp_path / "a.wav", 122.0, pad_hz=600.0)
    b = _track(tmp_path / "b.wav", 128.0, pad_hz=760.0)
    tracks = [
        TrackEntry(id="a", file=str(a), bpm=122.0, key="8A", lufs=-14.0, cue_in=4, cue_out=48),
        TrackEntry(id="b", file=str(b), bpm=128.0, key="8A", lufs=-14.0, cue_in=8, cue_out=56),
    ]
    plan = MixPlan(
        tracks=tracks,
        transitions=[TransitionSpec(from_id="a", to_id="b", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res = render_mix(plan, stem_cache_dir=None)
    rtr = res.transitions[0]
    assert abs(rtr.ramp.bpm_start - 122.0) < 0.05 and abs(rtr.ramp.bpm_end - 128.0) < 0.05
    assert rtr.a_seam_coherence > 0.95 and rtr.b_seam_coherence > 0.8

    # 1) Nenhum buraco: a banda dos pads (500-1000 Hz) é contínua de uma faixa para a outra
    sos = signal.butter(4, [500 / (sr / 2), 1000 / (sr / 2)], btype="band", output="sos")
    pad_band = signal.sosfiltfilt(sos, res.audio.mean(axis=0))
    w = int(0.005 * sr)
    rms = np.sqrt(np.convolve(pad_band**2, np.ones(w) / w, mode="same"))
    s0, s1 = res.transition_offsets[0]
    for seam in (s0, s1, s1 + rtr.tail_samples):
        local = rms[seam - int(0.15 * sr) : seam + int(0.15 * sr)]
        ref = float(np.median(rms[seam - sr : seam + sr]))
        assert 20 * np.log10(local.min() / ref) > -6.0, "queda de nível/buraco na emenda"

    # 2) Pulso contínuo: nenhum kick pula ou repete (só a variação suave da rampa de BPM)
    m = res.audio.mean(axis=0)
    low = np.abs(signal.sosfiltfilt(signal.butter(4, 150 / (sr / 2), output="sos"), m))
    env = signal.sosfiltfilt(signal.butter(2, 200 / (sr / 2), output="sos"), low)
    above = env > 0.3 * env.max()
    starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    onsets: list[int] = []
    for s in starts:
        if not onsets or s - onsets[-1] > 0.15 * sr:
            onsets.append(int(s))
    ioi_ms = np.diff(np.asarray(onsets) / sr) * 1000.0
    assert len(ioi_ms) > 40
    assert np.all((ioi_ms > 465.0) & (ioi_ms < 495.0)), "intervalo entre kicks fora de 122-128 BPM"
    assert np.max(np.abs(np.diff(ioi_ms))) < 8.0, "salto de pulso (engasgo) entre batidas consecutivas"


def test_render_mix_with_cuts_solo_loops_and_transition_loops(tmp_path: Path) -> None:
    """Renderiza um set com corte interno (BeatCut), loop solo e loop_out/loop_in na transição."""
    sr = 44100
    a = _track(tmp_path / "loop_a.wav", 124.0, pad_hz=520.0, seconds=36.0)
    b = _track(tmp_path / "loop_b.wav", 124.0, pad_hz=680.0, seconds=36.0)

    base_plan = MixPlan(
        tracks=[
            TrackEntry(id="a", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56),
            TrackEntry(id="b", file=str(b), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="bass_swap", beats=8)],
        master=MasterConfig(),
    )
    smart_plan = MixPlan(
        tracks=[
            TrackEntry(
                id="a", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56,
                cuts=(BeatCut(start_beat=16, end_beat=32, reason="pular trecho"),),
                loops=(LoopSpec(at_beat=8.0, length_beats=4.0, repeats=2, mode="ramp_hpf", role="solo_hook"),),
            ),
            TrackEntry(
                id="b", file=str(b), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56,
                fx=(EffectSpec(kind="sub_drop", at_beat=24.0, duration_beats=4.0, params={"level": 0.4}),),
            ),
        ],
        transitions=[
            TransitionSpec(
                from_id="a", to_id="b", style="loop_out_blend", beats=8,
                loop_a=LoopSpec(at_beat=48.0, length_beats=4.0, repeats=2, mode="ramp_hpf", role="loop_out"),
                loop_b=LoopSpec(at_beat=0.0, length_beats=4.0, repeats=2, mode="repeat", role="loop_in"),
                fx_out=EffectSpec(kind="noise_riser", at_beat=0.0, duration_beats=4.0, params={"mode": "up"}),
            ),
        ],
        master=MasterConfig(mix_mode="club", creativity="club"),
    )
    smart_plan.validate()

    res_base = render_mix(base_plan, stem_cache_dir=None)
    res_smart = render_mix(smart_plan, stem_cache_dir=None)

    assert np.all(np.isfinite(res_smart.audio))
    assert res_smart.audio.shape[0] == 2
    # Corte removeu 16 batidas, loop solo adicionou 4 batidas extra => líquido ~ -12 batidas (~ -5.8s)
    beat_sec = 60.0 / 124.0
    delta_sec = (res_smart.audio.shape[1] - res_base.audio.shape[1]) / sr
    assert abs(delta_sec - (-12.0 * beat_sec)) < 1.2, f"variação de duração inesperada: {delta_sec:.2f}s"


def test_render_mix_half_time_and_double_time_no_extreme_stretch(tmp_path: Path) -> None:
    """Pares 140<->70 BPM casam em metade/dobro sem esticar áudio por 2x/0.5x."""
    a_140 = _track(tmp_path / "a140.wav", 140.0, pad_hz=550.0, seconds=34.0)
    b_70 = _track(tmp_path / "b70.wav", 70.0, pad_hz=740.0, seconds=34.0)

    # 140 BPM -> 70 BPM (B em half-time: b_scale = 2.0 => bpm_b_eff ≈ 140)
    plan_down = MixPlan(
        tracks=[
            TrackEntry(id="a", file=str(a_140), bpm=140.0, key="8A", lufs=-14.0, cue_in=0, cue_out=60),
            TrackEntry(id="b", file=str(b_70), bpm=70.0, key="8A", lufs=-14.0, cue_in=4, cue_out=32),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res_down = render_mix(plan_down, stem_cache_dir=None)
    rtr_down = res_down.transitions[0]
    assert abs(rtr_down.ramp.bpm_start - 140.0) < 1.0
    assert abs(rtr_down.ramp.bpm_end - 140.0) < 1.0
    assert rtr_down.a_seam_coherence > 0.90
    assert rtr_down.b_seam_coherence > 0.75
    assert np.all(np.isfinite(res_down.audio))

    # 70 BPM -> 140 BPM (B em double-time: b_scale = 0.5 => bpm_b_eff ≈ 70)
    plan_up = MixPlan(
        tracks=[
            TrackEntry(id="b", file=str(b_70), bpm=70.0, key="8A", lufs=-14.0, cue_in=0, cue_out=32),
            TrackEntry(id="a", file=str(a_140), bpm=140.0, key="8A", lufs=-14.0, cue_in=4, cue_out=60),
        ],
        transitions=[TransitionSpec(from_id="b", to_id="a", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res_up = render_mix(plan_up, stem_cache_dir=None)
    rtr_up = res_up.transitions[0]
    assert abs(rtr_up.ramp.bpm_start - 70.0) < 1.0
    assert abs(rtr_up.ramp.bpm_end - 70.0) < 1.0
    assert rtr_up.a_seam_coherence > 0.90
    assert rtr_up.b_seam_coherence > 0.75
    assert np.all(np.isfinite(res_up.audio))


def test_build_tracklist_and_cue_offsets(tmp_path: Path) -> None:
    """RenderResult registra track_offsets e build_tracklist_and_cue gera CUE sheet padrão."""
    a = _track(tmp_path / "01_First_Tune.wav", 124.0, pad_hz=550.0, seconds=26.0)
    b = _track(tmp_path / "02_Second_Tune.wav", 124.0, pad_hz=720.0, seconds=26.0)
    plan = MixPlan(
        tracks=[
            TrackEntry(id="t1", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=40),
            TrackEntry(id="t2", file=str(b), bpm=124.0, key="9A", lufs=-14.0, cue_in=4, cue_out=44),
        ],
        transitions=[TransitionSpec(from_id="t1", to_id="t2", style="bass_swap", beats=8)],
        master=MasterConfig(),
    )
    res = render_mix(plan, stem_cache_dir=None)
    assert len(res.track_offsets) == 2
    assert res.track_offsets[0] == 0
    assert res.track_offsets[1] == res.transition_offsets[0][0]

    tracklist, cue_text = build_tracklist_and_cue(plan, res, "my_set.wav", title="Club Night")
    assert len(tracklist) == 2
    assert tracklist[0]["timestamp"] == "00:00"
    assert tracklist[1]["start_sec"] > 0.0
    assert 'TITLE "Club Night"' in cue_text
    assert 'FILE "my_set.wav" WAVE' in cue_text
    assert "TRACK 01 AUDIO" in cue_text
    assert "INDEX 01 00:00:00" in cue_text
    assert "TRACK 02 AUDIO" in cue_text
    assert "REM BPM 124.00" in cue_text
    assert "REM KEY 9A" in cue_text

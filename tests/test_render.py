"""Testes do motor de render: emendas sem perda de conteúdo, sem buracos e com o pulso contínuo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from automix.domain import MasterConfig, MixPlan, TrackEntry, TransitionSpec
from automix.render import TimelinePart, assemble_timeline, render_mix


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

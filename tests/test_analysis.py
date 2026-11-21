"""Testes da camada de análise espectral, SSM/Foote, estimativa de tonalidade e stems DSP."""

from __future__ import annotations

import numpy as np

from automix.analysis import (
    detect_events,
    estimate_key_from_chroma,
    find_cue_candidates,
    foote_novelty,
    segment_structure,
    self_similarity_matrix,
    separate_stems_dsp,
)
from automix.domain import BeatGrid, BeatSpectralProfile, MusicalKey


def _synthetic_profile(n: int = 64) -> BeatSpectralProfile:
    # Intro calma [0..16), Build-up [16..24), Drop forte [24..48), Outro limpo [48..64)
    rms = np.full(n, 0.25, dtype=np.float32)
    rms[:16] = 0.14
    rms[16:24] = np.linspace(0.16, 0.28, 8)
    rms[24:48] = 0.55
    rms[48:] = 0.15

    low_db = np.where(rms > 0.4, -8.0, -24.0).astype(np.float32)
    mid_db = np.full(n, -16.0, dtype=np.float32)
    high_db = np.full(n, -22.0, dtype=np.float32)

    peak = np.full(n, 1.0, dtype=np.float32)
    peak[24] = 2.6  # impacto forte no drop!

    cent = np.full(n, 1600.0, dtype=np.float32)
    cent[20:24] = 2600.0  # brilho sobe antes do drop (riser!)

    flat = np.full(n, 0.12, dtype=np.float32)
    perc = np.full(n, 0.55, dtype=np.float32)
    voc = np.zeros(n, dtype=np.float32)
    voc[28:46] = 0.80  # vocal apenas no miolo do drop/verso

    # Croma em Lá menor (A, C, E = 9, 0, 4)
    chroma = np.full((12, n), 0.05, dtype=np.float32)
    chroma[[9, 0, 4], :] = 0.9

    mfcc = np.zeros((13, n), dtype=np.float32)
    mfcc[0, :24] = -2.0
    mfcc[0, 24:48] = 3.0
    mfcc[0, 48:] = -2.2

    return BeatSpectralProfile(
        rms=rms, low_db=low_db, mid_db=mid_db, high_db=high_db,
        peak=peak, centroid=cent, flatness=flat, percussive_ratio=perc,
        vocal_activity=voc, chroma=chroma, mfcc=mfcc,
    )


def test_foote_novelty_detects_exact_boundary() -> None:
    # Bloco A em [0..32) e Bloco B ortogonal em [32..64)
    feat = np.zeros((64, 8), dtype=np.float64)
    feat[:32, :4] = 1.0
    feat[32:, 4:] = 1.0
    ssm = self_similarity_matrix(feat)
    nov = foote_novelty(ssm, half_width=8)
    peak_idx = int(np.argmax(nov))
    assert abs(peak_idx - 32) <= 1


def test_events_structure_and_cues() -> None:
    grid = BeatGrid.regular(bpm=124.0, count=64)
    prof = _synthetic_profile(64)

    hits, risers, drop = detect_events(prof)
    assert 24 in hits
    assert (20, 24) in risers
    assert drop is not None and abs(drop - 24) <= 2

    sections = segment_structure(prof, grid, drop_beat=drop)
    labels = [s.label for s in sections]
    assert "intro" in labels
    assert "drop" in labels
    assert "outro" in labels

    cue_in, cue_out = find_cue_candidates(prof, sections, grid, transition_beats=8)
    # Melhores cues evitam a região vocal [28..46)
    assert cue_in[0] <= 16
    assert cue_out[0] >= 48


def test_key_estimation_from_chroma() -> None:
    # Dó Maior (C, D, E, F, G, A, B) com tônica/quinta/terça enfatizadas
    c_maj = np.zeros((12, 16), dtype=np.float32)
    for pc, w in ((0, 1.0), (4, 0.75), (7, 0.85), (2, 0.4), (5, 0.5), (9, 0.45), (11, 0.35)):
        c_maj[pc, :] = w
    k_maj, conf_maj = estimate_key_from_chroma(c_maj)
    assert k_maj == MusicalKey.parse("8B")  # C major
    assert conf_maj > 0.45

    # Lá Menor (A, B, C, D, E, F, G)
    a_min = np.zeros((12, 16), dtype=np.float32)
    for pc, w in ((9, 1.0), (0, 0.80), (4, 0.85), (11, 0.35), (2, 0.45), (5, 0.45), (7, 0.50)):
        a_min[pc, :] = w
    k_min, conf_min = estimate_key_from_chroma(a_min)
    assert k_min == MusicalKey.parse("8A")  # A minor
    assert conf_min > 0.45


def test_dsp_stems_exact_additive_reconstruction() -> None:
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    audio = np.stack([
        0.4 * np.sin(2 * np.pi * 65 * t) + 0.3 * np.sin(2 * np.pi * 600 * t) + 0.1 * np.sin(2 * np.pi * 5000 * t),
        0.4 * np.sin(2 * np.pi * 65 * t) + 0.3 * np.sin(2 * np.pi * 600 * t) - 0.1 * np.sin(2 * np.pi * 5000 * t),
    ], axis=0).astype(np.float32)

    stems = separate_stems_dsp(audio, sr=sr)
    rebuilt = stems.mix(1.0, 1.0, 1.0, 1.0)
    assert np.max(np.abs(rebuilt - audio)) < 1e-5


def test_refine_beat_grid_anchors_phase_on_real_kicks() -> None:
    """Tracker atrasado 25 ms e quantizado: a grade refinada volta para cima dos ataques do kick."""
    from automix.analysis import refine_beat_grid

    sr, bpm = 44100, 124.0
    period = 60.0 / bpm
    n = int(sr * 30.0)
    y = 0.05 * np.sin(2 * np.pi * 220.0 * np.arange(n) / sr)
    kt = np.arange(int(0.12 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-kt * 40)) * kt) * np.exp(-kt * 25)
    truth = 0.4 + np.arange(int((30.0 - 0.6) / period)) * period
    for t in truth:
        i = int(round(t * sr))
        y[i : i + len(kick)] += kick[: max(0, min(len(kick), n - i))]

    tracker = np.round((truth + 0.025) * sr / 512) * 512 / sr
    refined = refine_beat_grid(y.astype(np.float32), sr, BeatGrid(times=tuple(tracker)))
    err_ms = (np.asarray(refined.times) - truth) * 1000.0
    assert abs(float(np.median(err_ms))) < 4.0, f"fase residual {np.median(err_ms):.2f} ms"
    assert float(np.max(np.abs(err_ms - np.median(err_ms)))) < 2.0

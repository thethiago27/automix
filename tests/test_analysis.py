"""Testes da camada de análise espectral, SSM/Foote, estimativa de tonalidade e stems DSP."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from automix.analysis import (
    detect_all_drops,
    detect_events,
    estimate_key_from_chroma,
    find_cue_candidates,
    find_loop_candidates,
    foote_novelty,
    segment_structure,
    self_similarity_matrix,
    separate_stems_dsp,
    strong_weak_beat_alignment_score,
    vocal_boundary_cleanliness,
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

    # Filtro fase-zero extrai o tom central de 600 Hz sem deslocamento de fase / sangramento em `other`
    mid_in = 0.5 * (audio[0] + audio[1])
    other_mid = 0.5 * (stems.other[0] + stems.other[1])
    win = slice(2048, -2048)
    basis_600 = np.exp(-2j * np.pi * 600 * t[win])
    amp_in = float(np.abs(np.mean(mid_in[win] * basis_600)))
    amp_voc = float(np.abs(np.mean(stems.vocals[0, win] * basis_600)))
    amp_other = float(np.abs(np.mean(other_mid[win] * basis_600)))
    assert amp_voc > 0.85 * amp_in
    assert amp_other < 0.15 * amp_in


def test_separate_stems_cache_separates_effective_backends(tmp_path: Path, monkeypatch) -> None:
    import automix.analysis.stems as stems_mod

    sr = 22050
    t = np.arange(sr // 2, dtype=np.float32) / sr
    audio = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=0).astype(np.float32)

    # Força modo sem backends neurais instalados -> cache grava com prefixo stems_dsp_
    monkeypatch.setattr(stems_mod, "_try_demucs_mlx", lambda a, s: None)
    monkeypatch.setattr(stems_mod, "_try_demucs_torch", lambda a, s: None)
    monkeypatch.setattr(stems_mod, "_resolve_backend", lambda b: "dsp")

    s1 = stems_mod.separate_stems(audio, sr=sr, backend="auto", cache_dir=tmp_path)
    dsp_files = list(tmp_path.glob("stems_dsp_*.npz"))
    assert len(dsp_files) == 1

    # Segunda chamada com DSP lê do cache sem recalcular
    monkeypatch.setattr(
        stems_mod, "separate_stems_dsp",
        lambda a, s: (_ for _ in ()).throw(AssertionError("deveria ler do cache DSP")),
    )
    s2 = stems_mod.separate_stems(audio, sr=sr, backend="auto", cache_dir=tmp_path)
    assert np.allclose(s1.vocals, s2.vocals)

    # Se um backend neural passar a estar disponível depois, não reutiliza o arquivo do fallback DSP
    sentinel = stems_mod.Stems(
        drums=np.ones_like(audio) * 0.11,
        bass=np.zeros_like(audio),
        vocals=np.zeros_like(audio),
        other=np.zeros_like(audio),
    )
    monkeypatch.setattr(stems_mod, "_resolve_backend", lambda b: "demucs-mlx")
    monkeypatch.setattr(stems_mod, "_try_demucs_mlx", lambda a, s: sentinel)
    s3 = stems_mod.separate_stems(audio, sr=sr, backend="auto", cache_dir=tmp_path)
    assert np.allclose(s3.drums, 0.11)
    assert len(list(tmp_path.glob("stems_demucs-mlx_*.npz"))) == 1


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


def _write_kick_hat(path: Path, bpm: float, seconds: float = 24.0, sr: int = 44100) -> Path:
    """Kick em todas as batidas e hi-hat no contratempo, andamento exato."""
    import soundfile as sf

    n = int(sr * seconds)
    y = np.zeros(n, dtype=np.float64)
    period = 60.0 / bpm
    kt = np.arange(int(0.14 * sr)) / sr
    kick = 0.6 * np.sin(2 * np.pi * np.cumsum(50.0 + 100.0 * np.exp(-kt * 40.0)) / sr) * np.exp(-kt * 22.0)
    ht = np.arange(int(0.04 * sr)) / sr
    hat = 0.08 * np.random.default_rng(3).standard_normal(len(ht)) * np.exp(-ht * 70.0)
    t = 0.25
    while t < seconds - 0.3:
        for snd, at in ((kick, t), (hat, t + period / 2.0)):
            i = int(round(at * sr))
            m = max(0, min(len(snd), n - i))
            y[i : i + m] += snd[:m]
        t += period
    sf.write(str(path), np.stack([y, y], axis=1).astype(np.float32), sr)
    return path


def test_librosa_bpm_comes_from_the_regularized_grid(tmp_path: Path) -> None:
    """A mediana dos intervalos crus anda em degraus de quadro (122 e 124 BPM saíam 123,05)."""
    from automix.analysis import analyze_track, detect_beats_and_downbeats, load_audio

    for bpm in (122.0, 124.0):
        wav = _write_kick_hat(tmp_path / f"kh_{bpm:.0f}.wav", bpm)
        ana = analyze_track(wav, prefer_neural_beats=False, analysis_backend="librosa")
        audio, sr = load_audio(wav)
        raw = detect_beats_and_downbeats(audio.mean(axis=0), sr, prefer_neural=False)
        assert abs(ana.bpm - bpm) <= 0.1, f"{bpm}: {ana.bpm:.3f} (crua: {raw.bpm:.3f})"
        assert len(ana.grid) == len(raw)
        assert ana.grid.downbeats == raw.downbeats


def test_full_track_drops_and_gestalt_risers() -> None:
    n = 128
    rms = np.full(n, 0.16, dtype=np.float32)
    low_db = np.full(n, -24.0, dtype=np.float32)
    mid_db = np.full(n, -16.0, dtype=np.float32)
    high_db = np.full(n, -20.0, dtype=np.float32)
    peak = np.ones(n, dtype=np.float32)
    cent = np.full(n, 1500.0, dtype=np.float32)
    flat = np.full(n, 0.10, dtype=np.float32)

    # Drop 1 em 32 (25%) e Drop 2 em 96 (75% > 55%!) com riser Gestalt de 12 batidas [84..96)
    rms[32:56] = 0.56
    low_db[32:56] = -7.0
    peak[32] = 2.4

    rms[84:96] = np.linspace(0.18, 0.30, 12)
    cent[84:96] = np.linspace(1800.0, 3400.0, 12)
    flat[84:96] = np.linspace(0.15, 0.45, 12)
    peak[84:96] = np.linspace(1.15, 1.80, 12)
    low_db[84:96] = -28.0  # thinning de grave pré-impacto

    rms[96:120] = 0.60
    low_db[96:120] = -6.0
    peak[96] = 2.8

    chroma = np.full((12, n), 0.1, dtype=np.float32)
    chroma[[9, 0, 4], :] = 0.9
    mfcc = np.zeros((13, n), dtype=np.float32)
    mfcc[0, 32:56] = 2.5
    mfcc[0, 96:120] = 3.0

    prof = BeatSpectralProfile(
        rms=rms, low_db=low_db, mid_db=mid_db, high_db=high_db,
        peak=peak, centroid=cent, flatness=flat,
        percussive_ratio=np.full(n, 0.55, dtype=np.float32),
        vocal_activity=np.zeros(n, dtype=np.float32),
        chroma=chroma, mfcc=mfcc,
    )
    grid = BeatGrid.regular(bpm=128.0, count=n)
    drops = detect_all_drops(prof, grid)
    assert any(abs(d - 32) <= 2 for d in drops)
    assert any(abs(d - 96) <= 2 for d in drops)

    # Mesmo quando o ÚNICO drop fica após 55% da faixa, `detect_events` encontra!
    rms_late = np.full(n, 0.15, dtype=np.float32)
    low_late = np.full(n, -24.0, dtype=np.float32)
    rms_late[96:120] = 0.62
    low_late[96:120] = -6.0
    prof_late = BeatSpectralProfile(
        rms=rms_late, low_db=low_late, mid_db=mid_db, high_db=high_db,
        peak=peak, centroid=cent, flatness=flat,
        percussive_ratio=prof.percussive_ratio, vocal_activity=prof.vocal_activity,
        chroma=chroma, mfcc=mfcc,
    )
    _, risers_late, main_drop = detect_events(prof_late)
    assert main_drop is not None and main_drop >= int(n * 0.55) and abs(main_drop - 96) <= 2
    assert any(r[1] == 96 and 8 <= (r[1] - r[0]) <= 16 for r in risers_late)


def _drop_profile(rms: np.ndarray, low_db: np.ndarray) -> BeatSpectralProfile:
    """Perfil neutro em tudo menos RMS e grave, as duas medidas que decidem um drop."""
    n = len(rms)
    return BeatSpectralProfile(
        rms=np.asarray(rms, dtype=np.float32), low_db=np.asarray(low_db, dtype=np.float32),
        mid_db=np.full(n, -16.0, dtype=np.float32), high_db=np.full(n, -20.0, dtype=np.float32),
        peak=np.ones(n, dtype=np.float32), centroid=np.full(n, 1500.0, dtype=np.float32),
        flatness=np.full(n, 0.10, dtype=np.float32), percussive_ratio=np.full(n, 0.55, dtype=np.float32),
        vocal_activity=np.zeros(n, dtype=np.float32), chroma=np.full((12, n), 0.5, dtype=np.float32),
        mfcc=np.zeros((13, n), dtype=np.float32),
    )


def test_steady_groove_with_small_swings_has_no_drop() -> None:
    # Blocos de 8 batidas alternando RMS 0,50/0,57 (+14%) e grave -10/-7 dB, com o grave sempre presente.
    # O detector antigo aceitava cada subida (a cada 16 batidas): nenhuma é um drop.
    n = 256
    high = (np.arange(n) // 8) % 2 == 1
    rms = np.where(high, 0.57, 0.50)
    low_db = np.where(high, -7.0, -10.0)
    grid = BeatGrid.regular(bpm=124.0, count=n)
    assert detect_all_drops(_drop_profile(rms, low_db), grid) == ()


def test_edm_structure_gives_exactly_its_two_drops() -> None:
    # intro | buildup sem grave | drop 1 | breakdown | buildup sem grave | drop 2 | outro
    n = 256
    rms = np.empty(n)
    low_db = np.empty(n)
    rms[:32], low_db[:32] = 0.20, -16.0
    rms[32:48], low_db[32:48] = np.linspace(0.25, 0.45, 16), -30.0
    rms[48:112], low_db[48:112] = 0.62, -6.0
    rms[112:144], low_db[112:144] = 0.22, -24.0
    rms[144:160], low_db[144:160] = np.linspace(0.30, 0.50, 16), -30.0
    rms[160:224], low_db[160:224] = 0.64, -6.0
    rms[224:], low_db[224:] = 0.30, -12.0
    prof = _drop_profile(rms, low_db)
    grid = BeatGrid.regular(bpm=126.0, count=n)

    drops = detect_all_drops(prof, grid)
    assert len(drops) == 2, drops
    assert abs(drops[0] - 48) <= 4 and abs(drops[1] - 160) <= 4
    _, _, main = detect_events(prof, grid=grid)
    assert main in drops


def test_two_jumps_sixteen_beats_apart_keep_only_the_stronger() -> None:
    n = 200
    rms = np.full(n, 0.20)
    low_db = np.full(n, -24.0)
    rms[64:72], low_db[64:72] = 0.60, -6.0  # subida curta
    rms[80:140], low_db[80:140] = 0.66, -4.0  # subida mais forte, 16 batidas depois
    drops = detect_all_drops(_drop_profile(rms, low_db), BeatGrid.regular(bpm=124.0, count=n))
    assert len(drops) == 1 and abs(drops[0] - 80) <= 2, drops


def test_drops_are_always_far_apart_and_include_the_main_drop() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(120, 480))
        # Passeio aleatório em blocos de 4 batidas: subidas e descidas de todos os tamanhos
        steps = np.repeat(rng.normal(0.0, 0.35, n // 4 + 1), 4)[:n]
        level = np.clip(np.cumsum(steps) * 0.1 + 0.4, 0.05, 1.0)
        rms = level * rng.uniform(0.9, 1.1, n)
        low_db = np.clip(-30.0 + 26.0 * level + rng.normal(0.0, 2.0, n), -60.0, -2.0)
        prof = _drop_profile(rms, low_db)
        grid = BeatGrid.regular(bpm=float(rng.uniform(100.0, 140.0)), count=n)
        drops = detect_all_drops(prof, grid)
        assert all(b - a >= 32 for a, b in zip(drops, drops[1:])), drops
        _, _, main = detect_events(prof, grid=grid)
        assert (main is None) == (not drops)
        assert main is None or main in drops


def test_geometric_ssm_segmentation_phrase_snapping_and_loop_candidates() -> None:
    n = 128
    grid = BeatGrid.regular(bpm=124.0, count=n)
    rms = np.full(n, 0.25, dtype=np.float32)
    rms[:32] = 0.14
    rms[32:48] = np.linspace(0.24, 0.44, 16)
    rms[48:96] = 0.62
    rms[96:] = 0.22

    low_db = np.where(rms > 0.45, -7.0, -22.0).astype(np.float32)
    mfcc = np.zeros((13, n), dtype=np.float32)
    mfcc[0, :32] = -3.0
    mfcc[1, :32] = 2.0
    mfcc[0, 32:48] = 0.5
    mfcc[1, 32:48] = -2.0
    mfcc[0, 48:96] = 3.5
    mfcc[1, 48:96] = 1.5
    mfcc[0, 96:] = -2.5
    mfcc[1, 96:] = 2.0

    # Groove repetitivo de 16 batidas, hook vocal em [66..78) com bordas 64 e 79 limpas
    chroma = np.zeros((12, n), dtype=np.float32)
    for b in range(n):
        pc = (b // 4) % 4
        chroma[(pc * 3) % 12, b] = 1.0
        chroma[(pc * 3 + 7) % 12, b] = 0.7

    voc = np.zeros(n, dtype=np.float32)
    voc[50:60] = 0.80
    voc[66:78] = 0.78

    prof = BeatSpectralProfile(
        rms=rms, low_db=low_db, mid_db=np.full(n, -14.0, dtype=np.float32),
        high_db=np.full(n, -18.0, dtype=np.float32),
        peak=np.ones(n, dtype=np.float32), centroid=np.full(n, 1700.0, dtype=np.float32),
        flatness=np.full(n, 0.12, dtype=np.float32),
        percussive_ratio=np.full(n, 0.60, dtype=np.float32),
        vocal_activity=voc, chroma=chroma, mfcc=mfcc,
    )

    secs = segment_structure(prof, grid, drop_beat=48)
    assert any(s.label == "drop" and s.start_beat == 48 for s in secs)
    assert any(s.label == "buildup" for s in secs)
    assert any(s.start_beat in (32, 96) for s in secs)

    loops = find_loop_candidates(prof, secs, grid)
    assert len(loops) > 0
    assert all(lc.length_beats in (4, 8, 16, 32) for lc in loops)
    assert any(lc.length_beats >= 16 for lc in loops)
    kinds = {lc.kind for lc in loops}
    assert {"instrumental_groove", "buildup_groove", "vocal_hook"} <= kinds
    # Guarda de fronteira vocal: nenhum loop corta vocal > 0.35 nas bordas!
    for lc in loops:
        assert float(prof.vocal_activity[lc.start_beat]) <= 0.35
        assert float(prof.vocal_activity[lc.start_beat + lc.length_beats - 1]) <= 0.35


def test_strong_weak_beat_alignment_and_vocal_boundary_cleanliness() -> None:
    n = 32
    low_a = np.array([-6.0 if i % 2 == 0 else -22.0 for i in range(n)], dtype=np.float32)
    low_b = np.array([-6.0 if i % 2 == 0 else -22.0 for i in range(n)], dtype=np.float32)
    mid = np.full(n, -16.0, dtype=np.float32)
    voc = np.zeros(n, dtype=np.float32)
    voc[10:22] = 0.85

    def _p(low: np.ndarray, v: np.ndarray) -> BeatSpectralProfile:
        return BeatSpectralProfile(
            rms=np.full(n, 0.4, dtype=np.float32), low_db=low, mid_db=mid, high_db=mid,
            peak=np.ones(n, dtype=np.float32), centroid=np.full(n, 1600.0, dtype=np.float32),
            flatness=np.full(n, 0.1, dtype=np.float32), percussive_ratio=np.full(n, 0.6, dtype=np.float32),
            vocal_activity=v, chroma=np.ones((12, n), dtype=np.float32), mfcc=np.zeros((13, n), dtype=np.float32),
        )

    pa, pb = _p(low_a, voc), _p(low_b, np.zeros(n, dtype=np.float32))
    aligned = strong_weak_beat_alignment_score(pa, pb, cue_out_a=16, cue_in_b=0, n_beats=16)
    clashing = strong_weak_beat_alignment_score(pa, pb, cue_out_a=16, cue_in_b=1, n_beats=16)
    assert aligned > 0.95
    assert clashing < 0.10

    assert vocal_boundary_cleanliness(pa, start_beat=8, length_beats=16) == 1.0  # bordas 8 e 23 limpas!
    assert vocal_boundary_cleanliness(pa, start_beat=12, length_beats=8) < 0.30  # corta [10..22) no meio!

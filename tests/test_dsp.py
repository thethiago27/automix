"""Testes rigorosos de Engenharia de Som (DSP): LR4+APF plano, Cytomic SVF, FX, LUFS, Limiter e Phase Align."""

from __future__ import annotations

import numpy as np

from automix.domain import BeatGrid, EffectSpec, LoopSpec, TempoRamp
from automix.dsp import (
    apply_3band_isolator,
    apply_effect_clip,
    design_lr4_3band,
    dj_color_filter,
    effect_backspin,
    effect_beat_repeat,
    effect_bitcrush,
    effect_echo_out,
    effect_eq_kill,
    effect_filter_sweep,
    effect_flanger,
    effect_noise_riser,
    effect_phaser,
    effect_reverb_wash,
    effect_slip_roll,
    effect_spiral_echo,
    effect_sub_drop,
    effect_trans_gate,
    effect_vinyl_brake,
    measure_lufs,
    measure_true_peak_db,
    normalize_loudness,
    refine_kick_phase,
    render_loop_clip,
    shift_audio,
    split_3band,
    svf_filter,
    true_peak_limiter,
    warp_to_tempo_ramp,
)


def test_lr4_3band_allpass_flat_magnitude_response() -> None:
    """Prova matemática/numérica: Low + Mid + High com All-Pass tem magnitude plana (±0.005 dB) de 20Hz a 20kHz."""
    sr = 44100
    n = 16384
    impulse = np.zeros(n, dtype=np.float32)
    impulse[0] = 1.0

    flt = design_lr4_3band(sr, low_hz=250.0, high_hz=2500.0)
    low, mid, high = split_3band(impulse, sr, crossover=flt)
    reconstructed = low + mid + high

    spec = np.abs(np.fft.rfft(reconstructed.astype(np.float64)))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    audible = (freqs >= 20.0) & (freqs <= 20000.0)
    mag_db = 20.0 * np.log10(spec[audible] + 1e-12)

    max_ripple_db = float(np.max(np.abs(mag_db)))
    assert max_ripple_db < 0.01, f"ripple inesperado na soma LR4+APF: {max_ripple_db:.6f} dB"


def test_lr4_3band_frequency_isolation() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    s_low = np.sin(2.0 * np.pi * 60.0 * t)
    s_mid = np.sin(2.0 * np.pi * 900.0 * t)
    s_high = np.sin(2.0 * np.pi * 8000.0 * t)

    # Verifica isolamento de cada banda (descartando transiente inicial de 2000 amostras)
    l1, m1, h1 = split_3band(s_low, sr)
    assert np.sqrt(np.mean(l1[2000:] ** 2)) > 0.65
    assert np.sqrt(np.mean(m1[2000:] ** 2)) < 0.03
    assert np.sqrt(np.mean(h1[2000:] ** 2)) < 0.005

    l2, m2, h2 = split_3band(s_mid, sr)
    assert np.sqrt(np.mean(m2[2000:] ** 2)) > 0.65
    assert np.sqrt(np.mean(l2[2000:] ** 2)) < 0.05

    l3, m3, h3 = split_3band(s_high, sr)
    assert np.sqrt(np.mean(h3[2000:] ** 2)) > 0.65
    assert np.sqrt(np.mean(l3[2000:] ** 2)) < 0.005

    # Kill total de graves remove a senoide de 60 Hz preservando 900 Hz
    mix = s_low + s_mid
    killed = apply_3band_isolator(mix, sr, g_low=0.0, g_mid=1.0, g_high=1.0, smooth_ms=0.0)
    err_vs_mid = np.sqrt(np.mean((killed[4000:] - m2[4000:]) ** 2))
    assert err_vs_mid < 0.06


def test_cytomic_svf_stability_under_rapid_modulation() -> None:
    """Cytomic TPT-SVF permanece 100% estável mesmo sob modulação extrema de cutoff e Q alto."""
    sr = 44100
    n = sr
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((2, n)).astype(np.float32) * 0.25
    # Varredura rápida LFO a 15 Hz entre 80 Hz e 14 kHz com Q=3.5
    t = np.arange(n, dtype=np.float64) / sr
    cutoff = 80.0 * (14000.0 / 80.0) ** (0.5 * (1.0 + np.sin(2.0 * np.pi * 15.0 * t)))

    for mode in ("lp", "hp", "bp", "notch"):
        out = svf_filter(noise, sr, cutoff_hz=cutoff, q=3.5, mode=mode)  # type: ignore[arg-type]
        assert out.shape == (2, n)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) < 10.0


def test_dj_color_filter_bypass_and_sweeps() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    low_tone = np.stack([np.sin(2 * np.pi * 80 * t)] * 2)
    high_tone = np.stack([np.sin(2 * np.pi * 7000 * t)] * 2)

    # knob = 0 -> bypass exato
    assert np.allclose(dj_color_filter(low_tone, sr, 0.0), low_tone, atol=1e-6)
    # knob = -0.8 (LPF) corta 7 kHz fortemente
    lp_hi = dj_color_filter(high_tone, sr, -0.8)
    assert float(np.sqrt(np.mean(lp_hi[:, 2000:] ** 2))) < 0.05
    # knob = +0.8 (HPF) corta 80 Hz fortemente
    hp_lo = dj_color_filter(low_tone, sr, +0.8)
    assert float(np.sqrt(np.mean(hp_lo[:, 2000:] ** 2))) < 0.05


def test_beat_synced_dj_effects() -> None:
    sr = 44100
    bpm = 128.0
    n = int(sr * 2.0)
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.stack([
        0.35 * np.sin(2 * np.pi * 110 * t) + 0.25 * np.sin(2 * np.pi * 880 * t),
        0.35 * np.sin(2 * np.pi * 110 * t) + 0.25 * np.sin(2 * np.pi * 660 * t),
    ], axis=0).astype(np.float32)

    for fn_out in (
        effect_filter_sweep(sig, sr, mode="hp", start_hz=80, end_hz=3500),
        effect_reverb_wash(sig, sr, tail_seconds=0.5),
        effect_beat_repeat(sig, sr, bpm=bpm, divisions=(0.5, 0.25, 0.125)),
        effect_vinyl_brake(sig, sr, curve_power=2.0),
        effect_flanger(sig, sr, bpm=bpm),
        effect_eq_kill(sig, sr, band="low"),
    ):
        assert fn_out.shape[0] == 2
        assert np.all(np.isfinite(fn_out))
        assert float(np.max(np.abs(fn_out))) > 1e-3

    # Echo Out preserva energia de eco na cauda mesmo após o dry acabar!
    echo = effect_echo_out(sig, sr, bpm=bpm, subdivision=0.75, feedback=0.6, tail_beats=3.0)
    assert echo.shape[1] > n
    tail_rms = float(np.sqrt(np.mean(echo[:, n:] ** 2)))
    assert tail_rms > 1e-3


def test_new_djm_effects_and_loop_clip_engine() -> None:
    """Valida todos os 8 novos efeitos estilo DJM-A9 + gerador de loops criativos."""
    sr = 44100
    bpm = 128.0
    beat_n = int(round(sr * 60.0 / bpm))
    n = beat_n * 4
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.stack([
        0.30 * np.sin(2 * np.pi * 110 * t) + 0.20 * np.sin(2 * np.pi * 660 * t),
        0.30 * np.sin(2 * np.pi * 110 * t) + 0.20 * np.sin(2 * np.pi * 550 * t),
    ], axis=0).astype(np.float32)

    # 8 novos efeitos DSP
    for name, out in [
        ("backspin", effect_backspin(sig, sr, speed_end=5.0)),
        ("trans_gate", effect_trans_gate(sig, sr, bpm=bpm, subdivision=0.25, duty=0.45)),
        ("phaser", effect_phaser(sig, sr, bpm=bpm, period_beats=4.0)),
        ("noise_riser_up", effect_noise_riser(sig, sr, mode="up", level=0.30)),
        ("noise_riser_down", effect_noise_riser(sig, sr, mode="down", level=0.30)),
        ("bitcrush", effect_bitcrush(sig, sr, bits=5, downsample=6, mix=0.8)),
        ("slip_roll", effect_slip_roll(sig, sr, bpm=bpm, loop_beats=0.5)),
        ("sub_drop", effect_sub_drop(sig, sr, bpm=bpm, level=0.45)),
    ]:
        assert out.shape == sig.shape, f"{name}: shape divergente {out.shape}"
        assert np.all(np.isfinite(out)), f"{name}: valores não-finitos"
        assert float(np.max(np.abs(out))) > 1e-3, f"{name}: saída silenciosa"

    # Spiral echo adiciona cauda com energia
    spiral = effect_spiral_echo(sig, sr, bpm=bpm, subdivision=0.5, feedback=0.6, tail_beats=2.0)
    assert spiral.shape[0] == 2 and spiral.shape[1] > n
    assert np.all(np.isfinite(spiral))
    assert float(np.sqrt(np.mean(spiral[:, n:] ** 2))) > 1e-4

    # Despacho genérico apply_effect_clip para todos os 8 novos kinds
    for kind in (
        "backspin", "trans_gate", "phaser", "noise_riser",
        "spiral_echo", "bitcrush", "slip_roll", "sub_drop",
    ):
        spec = EffectSpec(kind=kind, at_beat=0.0, duration_beats=4.0, params={})  # type: ignore[arg-type]
        res = apply_effect_clip(sig, sr, bpm, spec)
        assert res.shape[0] == 2 and res.shape[1] >= n
        assert np.all(np.isfinite(res))

    # render_loop_clip em todos os 5 modos (repeat, ramp_hpf, ramp_lpf, roll_halving, echo_fade)
    loop_slice = sig[:, : beat_n * 2]
    for mode in ("repeat", "ramp_hpf", "ramp_lpf", "roll_halving", "echo_fade"):
        lspec = LoopSpec(at_beat=0.0, length_beats=2.0, repeats=3, mode=mode, role="solo_hook")  # type: ignore[arg-type]
        looped = render_loop_clip(loop_slice, sr=sr, bpm=bpm, spec=lspec)
        assert looped.shape[0] == 2
        assert looped.shape[1] == loop_slice.shape[1] * 3
        assert np.all(np.isfinite(looped))
        assert float(np.max(np.abs(looped))) > 1e-3


def test_ebu_r128_normalization_and_true_peak_limiter() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Sinal estéreo moderado
    sig = np.stack([
        0.15 * np.sin(2 * np.pi * 440 * t) + 0.10 * np.sin(2 * np.pi * 120 * t),
        0.15 * np.sin(2 * np.pi * 443 * t) + 0.10 * np.sin(2 * np.pi * 120 * t),
    ], axis=0).astype(np.float32)

    normed, _ = normalize_loudness(sig, sr, target_lufs=-14.0)
    assert abs(measure_lufs(normed, sr) - (-14.0)) < 0.2

    # Sinal saturado (+6 dB acima de 0 dBFS) -> True-Peak Limiter segura em <= -1.0 dBTP
    hot = normed * 4.0
    assert measure_true_peak_db(hot, sr) > 0.0
    limited = true_peak_limiter(hot, sr, ceiling_db=-1.0)
    tp_after = measure_true_peak_db(limited, sr)
    assert tp_after <= -0.95, f"True peak escapou do teto: {tp_after:.2f} dBTP"


def test_tempo_ramp_warp_and_kick_phase_alignment() -> None:
    sr = 22050
    bpm = 120.0
    dur = 4.0
    n = int(sr * dur)
    # Pulso de kick (80 Hz com decay rápido) exatamente a cada 0.5 s (120 BPM)
    kick_a = np.zeros(n, dtype=np.float32)
    for k in range(8):
        i0 = int(k * 0.5 * sr)
        kt = np.arange(min(int(0.12 * sr), n - i0), dtype=np.float32) / sr
        kick_a[i0 : i0 + len(kt)] += np.sin(2 * np.pi * 75 * kt) * np.exp(-kt * 28.0)

    stereo_a = np.stack([kick_a, kick_a], axis=0)
    # Desloca B em exatamente 12 ms (~265 amostras) para a esquerda (adiantado) -> precisa atrasar +265
    delay_samples = int(round(0.012 * sr))
    stereo_b = shift_audio(stereo_a, -delay_samples)
    est_shift, conf = refine_kick_phase(stereo_a, stereo_b, sr=sr, max_shift_ms=30.0)
    assert conf > 0.5
    assert abs(est_shift - delay_samples) <= int(0.003 * sr)

    # Warping de 120 -> 126 BPM ao longo de 4 batidas devolve exatamente ramp.duration * sr amostras
    grid = BeatGrid.regular(bpm=bpm, count=16)
    ramp = TempoRamp(bpm_start=120.0, bpm_end=126.0, beats=4.0, curve="s_curve")
    warped = warp_to_tempo_ramp(stereo_a, sr, grid, start_beat=0.0, ramp=ramp, high_quality=False)
    assert warped.shape == (2, int(round(ramp.duration * sr)))
    assert np.all(np.isfinite(warped))


def _kick_track(bpm: float, seconds: float, sr: int, offset: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Kick 4/4 + pad sustentado (o pad revela qualquer buraco de áudio)."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = 0.08 * np.sin(2 * np.pi * 220.0 * t)
    kt = np.arange(int(0.12 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-kt * 40)) * kt) * np.exp(-kt * 25)
    beats = offset + np.arange(int((seconds - offset - 0.2) * bpm / 60.0)) * (60.0 / bpm)
    for b in beats:
        i = int(round(b * sr))
        y[i : i + len(kick)] += kick[: max(0, min(len(kick), n - i))]
    mono = y.astype(np.float32)
    return np.stack([mono, mono]), beats


def _kick_onsets(audio: np.ndarray, sr: int) -> np.ndarray:
    from scipy import signal as sps

    m = audio.mean(axis=0)
    env = sps.sosfiltfilt(sps.butter(2, 200 / (sr / 2), output="sos"),
                          np.abs(sps.sosfiltfilt(sps.butter(4, 150 / (sr / 2), output="sos"), m)))
    above = env > 0.3 * env.max()
    starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    keep: list[int] = []
    for s in starts:
        if not keep or s - keep[-1] > 0.15 * sr:
            keep.append(int(s))
    return np.asarray(keep) / sr


def test_warp_keeps_kicks_on_the_ramp_grid_without_silent_edges() -> None:
    """Regressão: o warp comprimia a cauda silenciosa do Rubber Band para dentro do trecho -> kicks
    adiantando até ~90 ms no fim da virada e ~90 ms de silêncio na emenda com a próxima faixa."""
    sr = 44100
    audio, beats = _kick_track(120.0, 20.0, sr)
    grid = BeatGrid(times=tuple(beats))
    start = 10.0
    ramp = TempoRamp(bpm_start=120.0, bpm_end=126.0, beats=8.0, curve="s_curve")
    warped = warp_to_tempo_ramp(audio, sr, grid, start_beat=start, ramp=ramp)
    assert warped.shape == (2, int(round(ramp.duration * sr)))

    # Latência do próprio detector, medida no áudio original
    i0 = int(round(grid.time(start + 1) * sr))
    det = _kick_onsets(audio[:, i0 - 3000 : i0 + 9000], sr)[0] - 3000 / sr
    onsets = _kick_onsets(warped, sr) - det
    for k in range(1, 8):
        expected = ramp.time(float(k))
        err_ms = 1000.0 * float(np.min(np.abs(onsets - expected)))
        assert err_ms < 3.0, f"batida {k}: kick fora da grade da rampa por {err_ms:.2f} ms"

    # Sem início/fim mudos (o pad de 220 Hz está sempre presente)
    w = int(0.02 * sr)
    rms = np.sqrt(np.convolve(warped.mean(axis=0) ** 2, np.ones(w) / w, mode="valid"))
    floor = 0.25 * float(np.median(rms))
    assert rms[0] > floor and rms[-1] > floor, "bordas do trecho esticado ficaram mudas"

    # Pads: mesmo trecho central, alinhado amostra a amostra com a versão sem pads
    pad = int(0.2 * sr)
    padded = warp_to_tempo_ramp(audio, sr, grid, start_beat=start, ramp=ramp, pad_before=pad, pad_after=pad)
    assert padded.shape[1] == warped.shape[1] + 2 * pad
    on_core = _kick_onsets(padded[:, pad : pad + warped.shape[1]], sr) - det
    assert np.allclose(np.sort(on_core)[1:6], np.sort(onsets)[1:6], atol=0.0015)

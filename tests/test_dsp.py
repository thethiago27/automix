"""Testes rigorosos de Engenharia de Som (DSP): LR4+APF plano, Cytomic SVF, FX, LUFS, Limiter e Phase Align."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from automix.domain import BeatGrid, EffectSpec, LoopSpec, TempoRamp
from automix.dsp import (
    apply_3band_isolator,
    apply_effect_clip,
    apply_isolator_allpass,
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
    measure_momentary_lufs_curve,
    measure_short_term_lufs_curve,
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


def _peak_traced_bytes(fn) -> int:
    """Pico de memória alocada (bytes) durante `fn()`; o tracemalloc enxerga os buffers do numpy."""
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_true_peak_master_memory_does_not_scale_with_oversampled_set() -> None:
    """Regressão: o master fazia oversampling 4× em float64 do set inteiro de uma vez (~18× o áudio)."""
    sr = 44100
    rng = np.random.default_rng(3)
    hot = (0.9 * rng.standard_normal((2, sr * 120))).astype(np.float32)
    true_peak_limiter(hot[:, :sr], sr)  # aquece o kernel numba fora da medição

    limiter_peak = _peak_traced_bytes(lambda: true_peak_limiter(hot, sr, ceiling_db=-1.0))
    meter_peak = _peak_traced_bytes(lambda: measure_true_peak_db(hot, sr))

    # A saída do limiter custa 1× o áudio; todo o resto é trabalho em blocos de tamanho fixo
    assert limiter_peak < 2.0 * hot.nbytes, f"limiter alocou {limiter_peak / hot.nbytes:.1f}x o áudio"
    assert meter_peak < 0.5 * hot.nbytes, f"medidor alocou {meter_peak / hot.nbytes:.1f}x o áudio"


def test_true_peak_master_result_is_independent_of_block_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Processar em blocos não pode mudar o áudio: look-ahead e envelope atravessam as emendas."""
    import automix.dsp.mastering as mastering_mod

    sr = 44100
    rng = np.random.default_rng(11)
    n = sr * 3 + 77
    swell = 0.3 + 1.5 * np.abs(np.sin(2 * np.pi * 0.9 * np.arange(n) / sr))
    hot = (rng.standard_normal((2, n)) * swell).astype(np.float32)

    monkeypatch.setattr(mastering_mod, "_MASTER_BLOCK", 1 << 30)
    whole = true_peak_limiter(hot, sr, ceiling_db=-1.0)
    tp_whole = measure_true_peak_db(hot, sr)

    for block in (1000, 4096):
        monkeypatch.setattr(mastering_mod, "_MASTER_BLOCK", block)
        chunked = true_peak_limiter(hot, sr, ceiling_db=-1.0)
        assert chunked.shape == whole.shape and chunked.dtype == np.float32
        assert float(np.max(np.abs(chunked - whole))) < 1e-6
        assert abs(measure_true_peak_db(hot, sr) - tp_whole) < 1e-6

    assert measure_true_peak_db(whole, sr) <= -0.95


def test_true_peak_limiter_leaves_audio_below_ceiling_untouched() -> None:
    sr = 44100
    rng = np.random.default_rng(5)
    quiet = (0.05 * rng.standard_normal((2, sr * 2))).astype(np.float32)

    out = true_peak_limiter(quiet, sr, ceiling_db=-1.0)

    assert out is not quiet and not np.shares_memory(out, quiet)
    assert np.array_equal(out, quiet)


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


def test_beat_fx_low_band_isolation_and_wet_only_sub_rejection() -> None:
    """P0.2: Beat FX isolam sub-graves (< 200 Hz) secos/mono-coerentes e caudas wet rejeitam < 180 Hz."""
    from scipy import signal as sps

    sr = 44100
    bpm = 128.0
    n = sr * 4
    t = np.arange(n, dtype=np.float32) / sr
    sub = 0.38 * np.sin(2.0 * np.pi * 70.0 * t)
    hi_l = 0.24 * np.sin(2.0 * np.pi * 1100.0 * t)
    hi_r = 0.24 * np.sin(2.0 * np.pi * 1450.0 * t)
    sig = np.stack([sub + hi_l, sub + hi_r], axis=0).astype(np.float32)

    flt_ref = design_lr4_3band(sr, low_hz=220.0, high_hz=2500.0)
    ref_ap = apply_isolator_allpass(sig, flt_ref)
    sos_lo = sps.butter(4, 150.0 / (0.5 * sr), btype="lowpass", output="sos")
    low_ref = sps.sosfiltfilt(sos_lo, ref_ap, axis=1)[:, 4000:-4000]
    low_ref_rms = float(np.sqrt(np.mean(low_ref**2)))

    for name, out in (
        ("flanger", effect_flanger(sig, sr, bpm=bpm, mix=1.0)),
        ("phaser", effect_phaser(sig, sr, bpm=bpm, mix=1.0)),
        ("trans_gate", effect_trans_gate(sig, sr, bpm=bpm, depth=1.0)),
        ("bitcrush", effect_bitcrush(sig, sr, bits=4.0, downsample=8, mix=1.0)),
    ):
        low_out = sps.sosfiltfilt(sos_lo, out, axis=1)[:, 4000:-4000]
        rms_diff_db = 20.0 * np.log10(float(np.sqrt(np.mean(low_out**2))) / (low_ref_rms + 1e-12))
        corr_ref = float(np.corrcoef(low_ref.ravel(), low_out.ravel())[0, 1])
        lr_coh = float(np.corrcoef(low_out[0], low_out[1])[0, 1])
        assert abs(rms_diff_db) < 0.35, f"{name}: variação inesperada no grave ({rms_diff_db:+.2f} dB)"
        assert corr_ref > 0.995, f"{name}: sub-grave não ficou seco ({corr_ref:.4f})"
        assert lr_coh > 0.995, f"{name}: perdeu coerência mono no sub-grave ({lr_coh:.4f})"

    # Bypass plano quando mix=0 / depth=0
    dry_flt = effect_flanger(sig, sr, bpm=bpm, mix=0.0)
    assert float(np.max(np.abs(dry_flt[:, 4000:-4000] - ref_ap[:, 4000:-4000]))) < 1e-4

    # wet_only=True em echo_out, reverb_wash e spiral_echo rejeita LOW < 180 Hz (<= -60 dBFS)
    sos_180 = sps.butter(4, 180.0 / (0.5 * sr), btype="lowpass", output="sos")
    sos_200 = sps.butter(4, 200.0 / (0.5 * sr), btype="highpass", output="sos")
    for name, wet in (
        ("echo_out", effect_echo_out(sig, sr, bpm=bpm, tail_beats=2.0, wet_only=True)),
        ("reverb_wash", effect_reverb_wash(sig, sr, tail_seconds=1.0, wet_only=True)),
        ("spiral_echo", effect_spiral_echo(sig, sr, bpm=bpm, tail_beats=2.0, wet_only=True)),
    ):
        low_tail = sps.sosfiltfilt(sos_180, wet, axis=1)[:, n : n + sr // 2]
        mh_tail = sps.sosfiltfilt(sos_200, wet, axis=1)[:, n : n + sr // 2]
        low_db = 20.0 * np.log10(float(np.sqrt(np.mean(low_tail**2))) + 1e-12)
        mh_db = 20.0 * np.log10(float(np.sqrt(np.mean(mh_tail**2))) + 1e-12)
        assert mh_db > -40.0, f"{name}: cauda wet em MID+HI muito baixa ({mh_db:.1f} dBFS)"
        assert low_db <= -60.0, f"{name}: vazamento sub-grave < 180 Hz na cauda ({low_db:.1f} dBFS)"


def test_tile_power_complementary_seam_invariance() -> None:
    """P0.3: _tile preserva potência invariante (< ±0.5 dB) para seno em fase (r -> 1) e ruído (r ~ 0)."""
    sr = 44100
    bpm = 120.0
    beat_n = int(round(sr * 60.0 / bpm))  # 22050 amostras
    t = np.arange(beat_n, dtype=np.float32) / sr
    spec = LoopSpec(at_beat=0.0, length_beats=1.0, repeats=4, mode="repeat", role="solo_hook")

    # 1) Seno 250 Hz em fase (período de 4 ms cabe exato na costura de 8 ms => r -> +1.0)
    sine = np.stack([np.sin(2.0 * np.pi * 250.0 * t)] * 2, axis=0).astype(np.float32)
    tiled_sine = render_loop_clip(sine, sr=sr, bpm=bpm, spec=spec)
    assert tiled_sine.shape == (2, beat_n * 4)
    ref_sine_db = 20.0 * np.log10(float(np.sqrt(np.mean(sine**2))))
    f_win = int(round(0.008 * sr))
    for k in range(1, 4):
        seam = tiled_sine[:, k * beat_n : k * beat_n + f_win]
        seam_db = 20.0 * np.log10(float(np.sqrt(np.mean(seam**2))) + 1e-12)
        assert abs(seam_db - ref_sine_db) < 0.5, f"desvio na costura {k} (seno): {seam_db - ref_sine_db:+.3f} dB"

    # 2) Ruído branco descorrelacionado (r ~ 0): espera-se crossfade igual potência sem buraco de -3 dB / -inf dB
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((2, beat_n)).astype(np.float32)
    noise_spec = LoopSpec(at_beat=0.0, length_beats=1.0, repeats=8, mode="repeat")
    tiled_noise = render_loop_clip(noise, sr=sr, bpm=bpm, spec=noise_spec)
    ref_noise_rms2 = float(np.mean(noise**2))
    seam_powers = [float(np.mean(tiled_noise[:, k * beat_n : k * beat_n + f_win] ** 2)) for k in range(1, 8)]
    mean_seam_db = 10.0 * np.log10(float(np.mean(seam_powers)) / ref_noise_rms2)
    assert abs(mean_seam_db) < 0.5, f"desvio de potência nas costuras de ruído: {mean_seam_db:+.3f} dB"


def test_roll_halving_strict_powers_of_two_and_hpf() -> None:
    """P0.3: roll_halving usa estágios binários exatos (2^k batidas) e sweep HPF contra rumble."""
    sr = 44100
    bpm = 120.0
    beat_n = int(round(sr * 60.0 / bpm))
    # Cria grão de 2 batidas com assinatura senoidal distinta em cada 1/8 de batida e grave contínuo
    grain_len = beat_n * 2
    t = np.arange(grain_len, dtype=np.float32) / sr
    sig = np.stack([0.25 * np.sin(2.0 * np.pi * 80.0 * t)] * 2, axis=0).astype(np.float32)
    # Pulso curto em 0, 1/4, 1/2, 1 batida para rastrear a taxa de repetição por estágio
    for b_pos in (0.0, 0.25, 0.5, 1.0):
        idx = int(round(b_pos * beat_n))
        kt = np.arange(min(int(0.015 * sr), grain_len - idx), dtype=np.float32) / sr
        pulse = (0.7 * np.sin(2.0 * np.pi * 2400.0 * kt) * np.exp(-kt * 160.0)).astype(np.float32)
        sig[:, idx : idx + len(pulse)] += pulse[None, :]

    spec = LoopSpec(at_beat=0.0, length_beats=2.0, repeats=4, mode="roll_halving", role="buildup_roll")
    out = render_loop_clip(sig, sr=sr, bpm=bpm, spec=spec)
    assert out.shape == (2, beat_n * 8)

    # Verifica periodicidade exata por estágio em 8 batidas: [0..4B]=2B, [4..6B]=1B, [6..7B]=0.5B, [7..8B]=0.25B
    # Medindo energia do pulso em 2 kHz+: a autocorrelação no lag esperado (2B, 1B, 0.5B, 0.25B) deve dominar
    from scipy import signal as sps

    hi = sps.sosfiltfilt(sps.butter(4, 1600.0 / (0.5 * sr), btype="highpass", output="sos"), out[0])
    stages = [
        (0 * beat_n, 4 * beat_n, 2 * beat_n),
        (4 * beat_n, 6 * beat_n, 1 * beat_n),
        (6 * beat_n, 7 * beat_n, beat_n // 2),
        (7 * beat_n, 8 * beat_n, beat_n // 4),
    ]
    for s0, s1, lag in stages:
        seg = hi[s0:s1]
        a, b = seg[:-lag], seg[lag:]
        corr = float(np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12))
        assert corr > 0.75, (
            f"estágio [{s0/beat_n:.1f}..{s1/beat_n:.1f}B] não repetiu em lag={lag/beat_n:.2f}B ({corr:.3f})"
        )

    # Sweep HPF progressivo atenua o grave (80 Hz) no último estágio vs primeiro estágio
    lo = sps.sosfiltfilt(sps.butter(4, 150.0 / (0.5 * sr), btype="lowpass", output="sos"), out[0])
    e_first = float(np.sqrt(np.mean(lo[: 2 * beat_n] ** 2)))
    e_last = float(np.sqrt(np.mean(lo[7 * beat_n :] ** 2)))
    assert e_last < 0.2 * e_first


def test_slip_roll_advances_virtual_playhead_and_snaps_in_phase() -> None:
    """P1.4: effect_slip_roll avança o playhead virtual oculto e retoma na fase exata após soltar."""
    sr = 44100
    bpm = 120.0
    beat_n = int(round(sr * 60.0 / bpm))
    n = beat_n * 6
    t = np.arange(n, dtype=np.float32) / sr
    # Primeiras 4 batidas = 300 Hz; últimas 2 batidas = 900 Hz (para provar retomada em fase)
    tone = np.where(np.arange(n) < 4 * beat_n, np.sin(2.0 * np.pi * 300.0 * t), np.sin(2.0 * np.pi * 900.0 * t))
    sig = np.stack([tone, tone], axis=0).astype(np.float32) * 0.3

    rolled = effect_slip_roll(sig, sr=sr, bpm=bpm, loop_beats=0.5, roll_beats=4.0)
    assert rolled.shape == sig.shape
    post_roll = rolled[:, 4 * beat_n + 1000 :]
    orig_post = sig[:, 4 * beat_n + 1000 :]
    corr = float(np.corrcoef(post_roll.ravel(), orig_post.ravel())[0, 1])
    assert corr > 0.999, f"playhead virtual perdeu fase na soltura do slip roll ({corr:.4f})"


def test_ebu_momentary_and_short_term_lufs_curves() -> None:
    """P3: Momentary (400 ms) captura pausa pré-drop de 0.5 s enquanto Short-Term (3.0 s) permanece estável."""
    sr = 44100
    n = sr * 6
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.stack([0.2 * np.sin(2.0 * np.pi * 1000.0 * t)] * 2, axis=0).astype(np.float32)
    ref_lufs = measure_lufs(sig, sr)

    # Insere respiro pré-drop de 0.5 s em [2.0s, 2.5s]
    sig[:, int(2.0 * sr) : int(2.5 * sr)] = 0.0
    momentary = measure_momentary_lufs_curve(sig, sr, hop_s=0.1)
    short_term = measure_short_term_lufs_curve(sig, sr, hop_s=0.1)

    assert len(momentary) >= 50 and len(short_term) >= 25
    assert np.all(np.isfinite(momentary)) and np.all(np.isfinite(short_term))
    assert float(np.min(momentary)) <= -50.0, f"Momentary falhou em capturar dip de 0.5 s ({np.min(momentary):.1f})"
    assert float(np.min(short_term)) > ref_lufs - 1.5, f"Short-term caiu demais ({np.min(short_term):.1f})"
    assert abs(float(np.max(momentary)) - ref_lufs) < 0.25


def test_beat_repeat_overlap_add_has_no_volume_holes() -> None:
    """Regressão: effect_beat_repeat concatenava grãos com Hann sem overlap-add, criando ~18 buracos mudos."""
    sr = 44100
    bpm = 120.0
    beat_n = int(round((60.0 / bpm) * sr))
    n = 4 * beat_n
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.stack([0.35 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)

    out = effect_beat_repeat(sig, sr=sr, bpm=bpm, divisions=(0.5, 0.25, 0.125), hpf_start_hz=None, hpf_end_hz=None)
    assert out.shape == sig.shape
    assert np.all(np.isfinite(out))

    # Janela curta de 2 ms: nenhum buraco de volume (> 6 dB abaixo da mediana) entre grãos ou estágios
    w = int(round(0.002 * sr))
    env = np.sqrt(np.convolve(out[0] ** 2, np.ones(w) / w, mode="valid"))
    med = float(np.median(env))
    deepest_db = 20.0 * np.log10((float(np.min(env)) + 1e-12) / (med + 1e-12))
    assert deepest_db > -6.0, f"beat_repeat criou buraco de volume ({deepest_db:.1f} dB abaixo da mediana)"


def test_solo_fx_exit_uses_musical_envelope_without_spectral_snap() -> None:
    """Regressão: saída de 10 ms em filter_sweep solo fazia o grave saltar +42 dB em ~20 ms."""
    from scipy import signal as sps
    from automix.dsp import apply_track_effects

    sr = 44100
    bpm = 120.0
    grid = BeatGrid.regular(bpm=bpm, count=24)
    n = int(round(8.0 * sr))
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.stack([
        0.40 * np.sin(2.0 * np.pi * 80.0 * t) + 0.22 * np.sin(2.0 * np.pi * 900.0 * t),
        0.40 * np.sin(2.0 * np.pi * 80.0 * t) + 0.22 * np.sin(2.0 * np.pi * 900.0 * t),
    ], axis=0).astype(np.float32)

    spec = EffectSpec(
        kind="filter_sweep",
        at_beat=4.0,
        duration_beats=4.0,
        params={"mode": "hp", "start_hz": 80.0, "end_hz": 2400.0, "q": 1.45},
    )
    out = apply_track_effects(sig, sr, grid, [spec])
    sos_lo = sps.butter(4, 180.0 / (0.5 * sr), btype="lowpass", output="sos")
    lo = sps.sosfiltfilt(sos_lo, out[0])

    # O corte de grave realmente atuou no miolo do sweep
    mid_idx = int(round(grid.time(7.2) * sr))
    end_idx = int(round(grid.time(8.0) * sr))
    rms_mid = float(np.sqrt(np.mean(lo[mid_idx : mid_idx + int(0.05 * sr)] ** 2)))
    rms_before_exit = float(np.sqrt(np.mean(lo[end_idx - int(0.030 * sr) : end_idx - int(0.010 * sr)] ** 2)))
    rms_after_exit = float(np.sqrt(np.mean(lo[end_idx : end_idx + int(0.020 * sr)] ** 2)))

    assert 20.0 * np.log10((rms_mid + 1e-12) / (rms_after_exit + 1e-12)) < -18.0
    exit_jump_db = 20.0 * np.log10((rms_after_exit + 1e-12) / (rms_before_exit + 1e-12))
    assert abs(exit_jump_db) < 4.0, f"retorno ao seco abrupto na saída do filter_sweep ({exit_jump_db:+.1f} dB)"

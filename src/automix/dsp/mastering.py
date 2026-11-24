"""Normalização de loudness (ITU-R BS.1770-4 / EBU R128), leis de crossfade
e True-Peak Limiter com oversampling 4× e look-ahead.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from .stretch import ensure_stereo

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap

CrossfadeLaw = Literal["equal_power", "linear", "s_curve"]

# True-Peak em blocos: memória de trabalho fixa (~12 MB), independente da duração do set
_MASTER_BLOCK = 1 << 16
# Contexto por lado no oversampling de um bloco; o FIR do `resample_poly` alcança ±10 amostras de entrada
_OS_CONTEXT = 32


def crossfade_gains(n_samples: int, law: CrossfadeLaw = "equal_power") -> tuple[np.ndarray, np.ndarray]:
    """Retorna curvas de ganho `(gain_a, gain_b)` de comprimento `n_samples`."""
    u = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    if law == "equal_power":
        ga = np.cos(0.5 * np.pi * u)
        gb = np.sin(0.5 * np.pi * u)
    elif law == "linear":
        ga = 1.0 - u
        gb = u
    elif law == "s_curve":
        s = 3.0 * u * u - 2.0 * u * u * u
        ga = np.cos(0.5 * np.pi * s)
        gb = np.sin(0.5 * np.pi * s)
    else:
        raise ValueError(f"lei de crossfade desconhecida: {law!r}")
    return ga.astype(np.float32), gb.astype(np.float32)


def _k_weighting_sos(sr: int) -> np.ndarray:
    """Retorna filtro K-weighting ITU-R BS.1770-5 em 2 estágios biquad SOS.

    Em 48 kHz utiliza os coeficientes exatos das Tabelas 1 e 2 da norma ITU-R BS.1770-5;
    para outras taxas de amostragem utiliza a transformação bilinear calibrada (DeMan).
    """
    fs = int(sr)
    if fs == 48000:
        b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
        a1 = [1.0, -1.69065929318241, 0.73248077421585]
        b2 = [1.0, -2.0, 1.0]
        a2 = [1.0, -1.99004745483398, 0.99007225036621]
    else:
        fc1, q1, g1 = 1681.9744509555319, 0.7071752369554193, 3.99984385397
        k1 = math.tan(math.pi * min(fc1, 0.45 * fs) / float(fs))
        vh = 10.0 ** (g1 / 20.0)
        vb = vh ** 0.499666774155
        a0_1 = 1.0 + k1 / q1 + k1 * k1
        b1 = [
            (vh + vb * k1 / q1 + k1 * k1) / a0_1,
            2.0 * (k1 * k1 - vh) / a0_1,
            (vh - vb * k1 / q1 + k1 * k1) / a0_1,
        ]
        a1 = [1.0, 2.0 * (k1 * k1 - 1.0) / a0_1, (1.0 - k1 / q1 + k1 * k1) / a0_1]

        fc2, q2 = 38.13547087613982, 0.5003270373253953
        k2 = math.tan(math.pi * min(fc2, 0.45 * fs) / float(fs))
        a0_2 = 1.0 + k2 / q2 + k2 * k2
        b2 = [1.0, -2.0, 1.0]
        a2 = [1.0, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q2 + k2 * k2) / a0_2]

    return np.array([b1 + a1, b2 + a2], dtype=np.float64)


def _sliding_lufs_curve(audio: np.ndarray, sr: int, window_s: float, hop_s: float = 0.1) -> np.ndarray:
    """Mede curva LUFS K-weighted em janela retangular deslizante não-gateada (EBU Tech 3341)."""
    x = ensure_stereo(audio).astype(np.float64)
    n = x.shape[1]
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    y = signal.sosfilt(_k_weighting_sos(sr), x, axis=1)
    power = y[0] * y[0] + y[1] * y[1]
    win = max(1, int(round(float(window_s) * float(sr))))
    hop = max(1, int(round(max(1e-3, float(hop_s)) * float(sr))))

    if n < win:
        mean_p = float(np.mean(power))
        val = -70.0 if mean_p <= 1e-12 else max(-70.0, -0.691 + 10.0 * math.log10(mean_p))
        return np.array([val], dtype=np.float32)

    csum = np.concatenate(([0.0], np.cumsum(power, dtype=np.float64)))
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    mean_p = (csum[starts + win] - csum[starts]) / float(win)
    out = np.full(len(starts), -70.0, dtype=np.float64)
    pos = mean_p > 1e-12
    if np.any(pos):
        out[pos] = np.maximum(-70.0, -0.691 + 10.0 * np.log10(mean_p[pos]))
    return out.astype(np.float32)


def measure_momentary_lufs_curve(audio: np.ndarray, sr: int, hop_s: float = 0.1) -> np.ndarray:
    """Curva de Momentary Loudness (LUFS, janela retangular de 400 ms não-gateada, EBU Tech 3341)."""
    return _sliding_lufs_curve(audio, sr, window_s=0.4, hop_s=hop_s)


def measure_short_term_lufs_curve(audio: np.ndarray, sr: int, hop_s: float = 0.1) -> np.ndarray:
    """Curva de Short-Term Loudness (LUFS, janela retangular de 3.0 s não-gateada, EBU Tech 3341)."""
    return _sliding_lufs_curve(audio, sr, window_s=3.0, hop_s=hop_s)


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Mede loudness integrado em LUFS segundo ITU-R BS.1770-4 / EBU R128."""
    x = ensure_stereo(audio).T.astype(np.float64)  # pyloudnorm espera (samples, channels)
    min_samples = int(sr * 0.45)
    if x.shape[0] < min_samples:
        rms = float(np.sqrt(np.mean(x * x)))
        return -70.0 if rms <= 1e-7 else float(20.0 * math.log10(rms) - 0.691)
    meter = pyln.Meter(sr)
    loudness = float(meter.integrated_loudness(x))
    if not math.isfinite(loudness) or loudness < -70.0:
        return -70.0
    return loudness


def _true_peak_env(x: np.ndarray, start: int, stop: int, oversample: int) -> np.ndarray:
    """Envelope de True-Peak das amostras `[start, stop)` de `x`: máximo entre canais e sub-amostras.

    Faz o oversampling só do trecho pedido, com `_OS_CONTEXT` amostras de contexto de cada lado para o
    FIR polifásico. O resultado é o mesmo do oversampling do sinal inteiro, sem alocar o set todo em
    4× float64 (que custava dezenas de vezes o tamanho do áudio).
    """
    if oversample <= 1:
        return np.max(np.abs(x[:, start:stop]), axis=0).astype(np.float64)
    lo = max(0, start - _OS_CONTEXT)
    hi = min(x.shape[1], stop + _OS_CONTEXT)
    up = signal.resample_poly(x[:, lo:hi].astype(np.float64), oversample, 1, axis=1)
    up = up[:, (start - lo) * oversample : (stop - lo) * oversample]
    np.abs(up, out=up)
    return np.max(up, axis=0).reshape(-1, oversample).max(axis=1)


def measure_true_peak_db(audio: np.ndarray, sr: int = 44100, oversample: int = 4) -> float:
    """Mede True Peak (dBTP) via oversampling polifásico 4× (captura picos inter-amostra)."""
    del sr  # taxa não altera a razão de oversampling polifásico
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n == 0:
        return -120.0
    if n < 16:
        oversample = 1
    peak = 0.0
    for start in range(0, n, _MASTER_BLOCK):
        env = _true_peak_env(x, start, min(n, start + _MASTER_BLOCK), oversample)
        peak = max(peak, float(np.max(env)))
    if peak <= 1e-9:
        return -120.0
    return float(20.0 * math.log10(peak))


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    max_gain_db: float = 14.0,
) -> tuple[np.ndarray, float]:
    """Normaliza o áudio para `target_lufs` e retorna `(audio_normalizado, ganho_db)`."""
    x = ensure_stereo(audio)
    current = measure_lufs(x, sr)
    if current <= -65.0:
        return x.copy(), 0.0
    gain_db = float(np.clip(target_lufs - current, -max_gain_db, max_gain_db))
    gain_lin = 10.0 ** (gain_db / 20.0)
    return (x * np.float32(gain_lin)).astype(np.float32), gain_db


@njit(cache=True)
def _limiter_envelope_kernel(
    peak_curve: np.ndarray,
    ceiling: float,
    attack_coeff: float,
    release_coeff: float,
    env0: float,
) -> tuple[np.ndarray, float]:
    """Curva de ganho do bloco e o estado final do envelope (`env0` é o estado herdado do bloco anterior)."""
    n = peak_curve.shape[0]
    gain = np.ones(n, dtype=np.float32)
    env = env0
    for i in range(n):
        p = peak_curve[i]
        target = ceiling / p if p > ceiling else 1.0
        if target < env:
            env = attack_coeff * env + (1.0 - attack_coeff) * target
        else:
            env = release_coeff * env + (1.0 - release_coeff) * target
        if p * env > ceiling:
            env = ceiling / p
        gain[i] = np.float32(env)
    return gain, env


def true_peak_limiter(
    audio: np.ndarray,
    sr: int,
    ceiling_db: float = -1.0,
    attack_ms: float = 1.2,
    release_ms: float = 75.0,
    lookahead_ms: float = 2.0,
    oversample: int = 4,
) -> np.ndarray:
    """Limiter True-Peak com oversampling 4× e look-ahead para master transparente sem clipping."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 16:
        return x.copy()

    from scipy.ndimage import maximum_filter1d

    ceiling = float(10.0 ** (ceiling_db / 20.0))
    la_samples = max(1, int(round(sr * lookahead_ms * 1e-3)))
    att_c = math.exp(-1.0 / max(1.0, sr * attack_ms * 1e-3))
    rel_c = math.exp(-1.0 / max(1.0, sr * release_ms * 1e-3))

    # Processa em blocos, carregando o estado do envelope de um bloco para o seguinte: a memória de
    # trabalho não cresce com a duração do set e o resultado é o mesmo do processamento de uma vez só.
    out = np.empty_like(x)
    env = 1.0
    engaged = False
    for start in range(0, n, _MASTER_BLOCK):
        stop = min(n, start + _MASTER_BLOCK)
        # Envelope de True-Peak no domínio 4× oversampled (máximo por amostra original), do bloco mais o look-ahead
        peak_env = _true_peak_env(x, start, min(n, stop + la_samples - 1), oversample)
        if la_samples > 1:
            # Máximo em janela deslizante de look-ahead para antecipar transientes sem distorção
            # (origin negativo olha o futuro)
            peak_env = maximum_filter1d(peak_env, size=la_samples, origin=-(la_samples // 2), mode="nearest")
        peak_env = peak_env[: stop - start]
        if env == 1.0 and float(np.max(peak_env)) <= ceiling:
            out[:, start:stop] = x[:, start:stop]  # nada a limitar neste bloco
            continue
        engaged = True
        gain_curve, env = _limiter_envelope_kernel(peak_env, ceiling, att_c, rel_c, env)
        np.multiply(x[:, start:stop], gain_curve[None, :], out=out[:, start:stop])

    if not engaged:
        return out

    # Garantia final absoluta contra qualquer pico inter-amostra residual pós-suavização
    final_tp = measure_true_peak_db(out, sr, oversample=oversample)
    if final_tp > ceiling_db + 0.05:
        trim = 10.0 ** ((ceiling_db - final_tp) / 20.0)
        out *= np.float32(trim)
    return out

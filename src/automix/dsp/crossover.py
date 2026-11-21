"""Isolador EQ de DJ de 3 bandas Linkwitz-Riley de 4ª ordem (LR4) com compensação All-Pass.

Fundamento matemático (reconstrução plana de 0.000 dB sem comb filtering):
- Um par LR4 (24 dB/oitava) em f_c satisfaz:
      H_LP,LR4(s) + H_HP,LR4(s) = (s^4 + w_c^4) / (s^2 + sqrt(2) w_c s + w_c^2)^2
                                = (s^2 - sqrt(2) w_c s + w_c^2) / (s^2 + sqrt(2) w_c s + w_c^2)
                                = H_AP2,Butterworth(s; f_c)
- Em 3 bandas (f_cl e f_ch):
      Low  = AP2(f_ch) * LP4(f_cl) * x
      Mid  = LP4(f_ch) * HP4(f_cl) * x
      High = HP4(f_ch) * HP4(f_cl) * x
  Logo Low + Mid + High = AP2(f_ch) * AP2(f_cl) * x, cuja magnitude é EXATAMENTE 1 (0 dB)
  em toda frequência de DC até Nyquist, com fase idêntica entre as 3 bandas!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class LR4ThreeBandFilter:
    """Coeficientes SOS (Second-Order Sections) do crossover LR4 de 3 bandas compensado em fase."""

    sr: int
    low_hz: float
    high_hz: float
    sos_lp_low: np.ndarray    # 4ª ordem (2 biquads Butterworth LP em low_hz)
    sos_hp_low: np.ndarray    # 4ª ordem (2 biquads Butterworth HP em low_hz)
    sos_lp_high: np.ndarray   # 4ª ordem (2 biquads Butterworth LP em high_hz)
    sos_hp_high: np.ndarray   # 4ª ordem (2 biquads Butterworth HP em high_hz)
    sos_ap_high: np.ndarray   # 2ª ordem All-Pass Butterworth em high_hz (alinha fase do Low)


def _butter2_allpass_sos(fc: float, sr: float) -> np.ndarray:
    """Biquad All-Pass de 2ª ordem que iguala exatamente a fase de LP4 + HP4 em `fc`."""
    k = math.tan(math.pi * fc / sr)
    k2 = k * k
    rt2_k = math.sqrt(2.0) * k
    a0 = 1.0 + rt2_k + k2
    b0 = (1.0 - rt2_k + k2) / a0
    b1 = 2.0 * (k2 - 1.0) / a0
    b2 = 1.0
    a1 = b1
    a2 = b0
    return np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)


def _lr4_sos(fc: float, sr: float, btype: str) -> np.ndarray:
    """Linkwitz-Riley de 4ª ordem = cascata de dois filtros Butterworth de 2ª ordem idênticos."""
    wn = fc / (0.5 * sr)
    sos_b2 = signal.butter(2, wn, btype=btype, output="sos")
    return np.vstack([sos_b2, sos_b2])


def design_lr4_3band(sr: int, low_hz: float = 250.0, high_hz: float = 2500.0) -> LR4ThreeBandFilter:
    """Projeta um divisor LR4 de 3 bandas com alinhamento exato de fase."""
    if not (10.0 < low_hz < high_hz < 0.48 * sr):
        raise ValueError(f"frequências de crossover inválidas: low={low_hz}, high={high_hz}, sr={sr}")
    return LR4ThreeBandFilter(
        sr=sr,
        low_hz=low_hz,
        high_hz=high_hz,
        sos_lp_low=_lr4_sos(low_hz, sr, "lowpass"),
        sos_hp_low=_lr4_sos(low_hz, sr, "highpass"),
        sos_lp_high=_lr4_sos(high_hz, sr, "lowpass"),
        sos_hp_high=_lr4_sos(high_hz, sr, "highpass"),
        sos_ap_high=_butter2_allpass_sos(high_hz, sr),
    )


def split_3band(
    audio: np.ndarray,
    sr: int,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
    crossover: LR4ThreeBandFilter | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide sinal `(C, N)` ou `(N,)` em três bandas perfeitamente alinhadas em fase `(low, mid, high)`."""
    flt = crossover or design_lr4_3band(sr, low_hz, high_hz)
    x = np.asarray(audio, dtype=np.float64)
    axis = -1

    low_raw = signal.sosfilt(flt.sos_lp_low, x, axis=axis)
    low = signal.sosfilt(flt.sos_ap_high, low_raw, axis=axis)

    mid_high = signal.sosfilt(flt.sos_hp_low, x, axis=axis)
    mid = signal.sosfilt(flt.sos_lp_high, mid_high, axis=axis)
    high = signal.sosfilt(flt.sos_hp_high, mid_high, axis=axis)

    return low.astype(np.float32), mid.astype(np.float32), high.astype(np.float32)


def _as_gain_curve(gain: float | np.ndarray, n: int) -> np.ndarray:
    if np.isscalar(gain):
        return np.full(n, float(gain), dtype=np.float32)
    arr = np.asarray(gain, dtype=np.float32)
    if len(arr) != n:
        arr = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(arr)), arr).astype(np.float32)
    return arr


def _smooth_gain(g: np.ndarray, sr: int, smooth_ms: float = 8.0) -> np.ndarray:
    """Suavização de 1 polo nas curvas de ganho para eliminar qualquer clique em cortes bruscos."""
    if smooth_ms <= 0.0 or len(g) < 4:
        return g
    alpha = 1.0 - math.exp(-1.0 / max(1.0, sr * smooth_ms * 1e-3))
    b = np.array([alpha], dtype=np.float64)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
    zi = signal.lfilter_zi(b, a) * float(g[0])
    out, _ = signal.lfilter(b, a, g.astype(np.float64), zi=zi)
    return out.astype(np.float32)


def apply_isolator_allpass(audio: np.ndarray, crossover: LR4ThreeBandFilter) -> np.ndarray:
    """Resposta exata do isolador com ganhos 1.0: `AP2(f_low) * AP2(f_high) * x` (magnitude plana).

    Trechos que não passam pelo isolador (solos entre transições) usam esta mesma fase para que a
    emenda com a transição (onde o EQ está em 1.0) não cancele parcialmente graves/agudos ao redor
    dos cortes de 250 Hz / 2.5 kHz durante o crossfade.
    """
    sos = np.vstack([
        _butter2_allpass_sos(crossover.low_hz, crossover.sr),
        _butter2_allpass_sos(crossover.high_hz, crossover.sr),
    ])
    x = np.asarray(audio, dtype=np.float64)
    return signal.sosfilt(sos, x, axis=-1).astype(np.float32)


def apply_3band_isolator(
    audio: np.ndarray,
    sr: int,
    g_low: float | np.ndarray = 1.0,
    g_mid: float | np.ndarray = 1.0,
    g_high: float | np.ndarray = 1.0,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
    smooth_ms: float = 6.0,
    crossover: LR4ThreeBandFilter | None = None,
) -> np.ndarray:
    """Aplica EQ Isolator de DJ de 3 bandas com ganhos fixos ou variáveis por amostra."""
    low, mid, high = split_3band(audio, sr, low_hz=low_hz, high_hz=high_hz, crossover=crossover)
    n = audio.shape[-1]

    gl = _smooth_gain(_as_gain_curve(g_low, n), sr, smooth_ms)
    gm = _smooth_gain(_as_gain_curve(g_mid, n), sr, smooth_ms)
    gh = _smooth_gain(_as_gain_curve(g_high, n), sr, smooth_ms)

    if audio.ndim == 2:
        out = low * gl[None, :] + mid * gm[None, :] + high * gh[None, :]
    else:
        out = low * gl + mid * gm + high * gh
    return out.astype(np.float32)

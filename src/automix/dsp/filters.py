"""Filtros ressonantes de DJ com corte variável por amostra (Cytomic TPT-SVF).

Baseado na transformação que preserva topologia (Topology-Preserving Transform / integração
trapezoidal) de Andrew Simper (Cytomic). Permanece incondicionalmente estável sob modulação
rápida de `cutoff_hz` (varreduras de filtro de DJ sem estalos nem explosões numéricas).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap

SVFMode = Literal["lp", "hp", "bp", "notch"]

_MODE_CODE: dict[SVFMode, int] = {"lp": 0, "hp": 1, "bp": 2, "notch": 3}


@njit(cache=True)
def _svf_channel_kernel(
    x: np.ndarray,
    cutoff_hz: np.ndarray,
    q_arr: np.ndarray,
    sr: float,
    mode_code: int,
) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    ic1eq = 0.0
    ic2eq = 0.0
    max_fc = sr * 0.48
    pi_over_sr = math.pi / sr

    for i in range(n):
        fc = cutoff_hz[i]
        if fc < 15.0:
            fc = 15.0
        elif fc > max_fc:
            fc = max_fc

        q = q_arr[i]
        if q < 0.05:
            q = 0.05

        g = math.tan(pi_over_sr * fc)
        k = 1.0 / q
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2

        v0 = float(x[i])
        v3 = v0 - ic2eq
        v1 = a1 * ic1eq + a2 * v3
        v2 = ic2eq + a2 * ic1eq + a3 * v3

        ic1eq = 2.0 * v1 - ic1eq
        ic2eq = 2.0 * v2 - ic2eq

        if mode_code == 0:      # Low-Pass
            y = v2
        elif mode_code == 1:    # High-Pass
            y = v0 - k * v1 - v2
        elif mode_code == 2:    # Band-Pass
            y = v1
        else:                   # Notch
            y = v0 - k * v1
        out[i] = np.float32(y)

    return out


def svf_filter(
    audio: np.ndarray,
    sr: int,
    cutoff_hz: float | np.ndarray,
    q: float | np.ndarray = 0.7071,
    mode: SVFMode = "lp",
) -> np.ndarray:
    """Aplica filtro Cytomic TPT-SVF em áudio mono `(N,)` ou estéreo `(C, N)`."""
    if mode not in _MODE_CODE:
        raise ValueError(f"modo SVF desconhecido: {mode!r}")
    mode_code = _MODE_CODE[mode]
    n = audio.shape[-1]

    fc_arr = (
        np.full(n, float(cutoff_hz), dtype=np.float64)
        if np.isscalar(cutoff_hz)
        else np.asarray(cutoff_hz, dtype=np.float64)
    )
    q_arr = (
        np.full(n, float(q), dtype=np.float64)
        if np.isscalar(q)
        else np.asarray(q, dtype=np.float64)
    )
    if len(fc_arr) != n:
        fc_arr = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(fc_arr)), fc_arr)
    if len(q_arr) != n:
        q_arr = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(q_arr)), q_arr)

    x = np.ascontiguousarray(audio, dtype=np.float32)
    if x.ndim == 1:
        return _svf_channel_kernel(x, fc_arr, q_arr, float(sr), mode_code)

    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        out[ch] = _svf_channel_kernel(x[ch], fc_arr, q_arr, float(sr), mode_code)
    return out


def dj_color_filter(
    audio: np.ndarray,
    sr: int,
    knob: float | np.ndarray,
    resonance: float = 1.25,
) -> np.ndarray:
    """Filtro bipolar estilo Pioneer DJM / Allen & Heath Color FX.

    - `knob == 0.0`: bypass 100% transparente
    - `knob < 0.0` (em [-1, 0)): Low-Pass varrendo logaritmicamente de 20 kHz até 90 Hz
    - `knob > 0.0` (em (0, +1]): High-Pass varrendo logaritmicamente de 20 Hz até 9.5 kHz
    """
    n = audio.shape[-1]
    k_arr = (
        np.full(n, float(knob), dtype=np.float64)
        if np.isscalar(knob)
        else np.asarray(knob, dtype=np.float64)
    )
    if len(k_arr) != n:
        k_arr = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(k_arr)), k_arr)
    k_arr = np.clip(k_arr, -1.0, 1.0)

    # Atalho: se knob fica praticamente em 0 o tempo todo, bypass exato
    if np.max(np.abs(k_arr)) < 1e-3:
        return np.asarray(audio, dtype=np.float32).copy()

    # Curvas logarítmicas psicofísicas (percepção musical em oitavas)
    lp_amt = np.clip(-k_arr, 0.0, 1.0)
    hp_amt = np.clip(k_arr, 0.0, 1.0)

    # Ressonância entra progressivamente (flat em 0.707 perto do centro, sobe com o giro)
    q_lp = 0.7071 + (resonance - 0.7071) * np.sin(np.pi * np.clip(lp_amt, 0.0, 0.95))
    q_hp = 0.7071 + (resonance - 0.7071) * np.sin(np.pi * np.clip(hp_amt, 0.0, 0.95))

    lp_fc = 20000.0 * (90.0 / 20000.0) ** lp_amt
    hp_fc = 20.0 * (9500.0 / 20.0) ** hp_amt

    out = np.asarray(audio, dtype=np.float32).copy()

    if np.any(lp_amt > 1e-3):
        lp_sig = svf_filter(audio, sr, lp_fc, q_lp, mode="lp")
        # Zona morta suave (0..0.04) para transição sem clique ao sair do centro
        wet_lp = np.clip(lp_amt / 0.04, 0.0, 1.0).astype(np.float32)
        if audio.ndim == 2:
            out = out * (1.0 - wet_lp[None, :]) + lp_sig * wet_lp[None, :]
        else:
            out = out * (1.0 - wet_lp) + lp_sig * wet_lp

    if np.any(hp_amt > 1e-3):
        hp_sig = svf_filter(out, sr, hp_fc, q_hp, mode="hp")
        wet_hp = np.clip(hp_amt / 0.04, 0.0, 1.0).astype(np.float32)
        if audio.ndim == 2:
            out = out * (1.0 - wet_hp[None, :]) + hp_sig * wet_hp[None, :]
        else:
            out = out * (1.0 - wet_hp) + hp_sig * wet_hp

    return out.astype(np.float32)

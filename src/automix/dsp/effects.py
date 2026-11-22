"""Biblioteca de efeitos DJ sincronizados ao BPM (Beat-Synced FX Engine estilo Pioneer DJM-A9).

Todos os efeitos operam em estéreo canônico `(2, N)` float32, parametrizados em batidas:
- `filter_sweep`: varredura HPF/LPF/Color FX via Cytomic TPT-SVF
- `echo_out`: delay estéreo ping-pong com feedback filtrado (estilo Pioneer DJM Echo) + cauda
- `reverb_wash`: wash crescente de reverb (Pedalboard) com pré-HPF para não embolar grave
- `beat_repeat`: stutter / roll progressivo (1/2 -> 1/4 -> 1/8 -> 1/16) com micro-crossfades Hann
- `vinyl_brake`: parada de toca-discos com desaceleração exponencial e interpolação cúbica
- `flanger`: modulação LFO em batidas sobre linha de atraso fracionária
- `eq_kill`: corte total de banda (Low/Mid/High) via Isolador LR4 + All-Pass
- `backspin`: spinback reverso acelerado de prato de vinil com whip de agudos
- `trans_gate`: Trance Gate / Chopper rítmico sincronizado ao BPM (com padrão customizável)
- `phaser`: phaser estéreo multi-estágio (all-pass em cascata JIT) sincronizado ao compasso
- `noise_riser`: DJM Sound Color FX Noise Sweep (ruído estéreo filtrado ressonante subindo/descendo)
- `spiral_echo`: DJM Spiral / Pitch Echo com cascata de pitch progressiva no feedback
- `bitcrush`: DJM Crush lo-fi (redução de bits e decimação de taxa de amostragem)
- `slip_roll`: Loop Roll / Slip Roll com retorno exato no compasso e HPF opcional
- `sub_drop`: impacto 808 Sub-Bass Drop de clube sincronizado ao downbeat
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pedalboard
from scipy import interpolate, signal

from ..domain import BeatGrid, EffectSpec, LoopSpec
from .crossover import apply_3band_isolator
from .filters import dj_color_filter, svf_filter
from .stretch import ensure_stereo

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@njit(cache=True)
def _pingpong_delay_kernel(
    x_l: np.ndarray,
    x_r: np.ndarray,
    send_env: np.ndarray,
    delay_samples: int,
    feedback: float,
    lp_alpha: float,
    hp_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Delay ping-pong estéreo com filtro passa-banda analógico no loop de realimentação."""
    n = x_l.shape[0]
    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    buf_l = np.zeros(delay_samples, dtype=np.float64)
    buf_r = np.zeros(delay_samples, dtype=np.float64)

    lp_l = 0.0
    lp_r = 0.0
    hp_l_prev_x = 0.0
    hp_l_prev_y = 0.0
    hp_r_prev_x = 0.0
    hp_r_prev_y = 0.0

    idx = 0
    for i in range(n):
        dl = buf_l[idx]
        dr = buf_r[idx]
        wet_l[i] = np.float32(dl)
        wet_r[i] = np.float32(dr)

        # Filtro 1-polo LP + HP no retorno para eco quente que afina a cada repetição
        lp_l = lp_l + lp_alpha * (dl - lp_l)
        lp_r = lp_r + lp_alpha * (dr - lp_r)

        flt_l = hp_alpha * (hp_l_prev_y + lp_l - hp_l_prev_x)
        hp_l_prev_x = lp_l
        hp_l_prev_y = flt_l

        flt_r = hp_alpha * (hp_r_prev_y + lp_r - hp_r_prev_x)
        hp_r_prev_x = lp_r
        hp_r_prev_y = flt_r

        s = float(send_env[i])
        in_l = float(x_l[i]) * s
        in_r = float(x_r[i]) * s

        # Ping-pong: entrada L alimenta linha L; retorno cruzado L <-> R
        buf_l[idx] = in_l + feedback * flt_r
        buf_r[idx] = in_r + feedback * flt_l

        idx += 1
        if idx >= delay_samples:
            idx = 0

    return wet_l, wet_r


def effect_filter_sweep(
    audio: np.ndarray,
    sr: int,
    mode: str = "hp",
    start_hz: float = 80.0,
    end_hz: float = 4500.0,
    q: float = 1.4,
    knob_start: float | None = None,
    knob_end: float | None = None,
) -> np.ndarray:
    """Varredura logarítmica de filtro ressonante de DJ (HPF, LPF ou Color Knob)."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n == 0:
        return x.copy()

    if mode == "color" or (knob_start is not None and knob_end is not None):
        ks = -0.7 if knob_start is None else float(knob_start)
        ke = 0.7 if knob_end is None else float(knob_end)
        knob = np.linspace(ks, ke, n, dtype=np.float64)
        return dj_color_filter(x, sr, knob, resonance=q)

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    s_hz = max(20.0, float(start_hz))
    e_hz = max(20.0, float(end_hz))
    cutoff = s_hz * (e_hz / s_hz) ** u
    svf_mode = "hp" if mode in ("hp", "hpf", "highpass") else "lp"
    return svf_filter(x, sr, cutoff, q=q, mode=svf_mode)


def effect_echo_out(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    subdivision: float = 0.75,
    feedback: float = 0.55,
    wet_mix: float = 0.75,
    dry_fade_start: float = 0.35,
    tone_low_hz: float = 320.0,
    tone_high_hz: float = 5200.0,
    tail_beats: float = 0.0,
) -> np.ndarray:
    """Echo Out de DJ sincronizado ao BPM (padrão 3/4 de batida = dotted eighth).

    O sinal seco (dry) entra no delay e faz fade-out suave a partir de `dry_fade_start`,
    deixando as repetições quentes em ping-pong decaírem no ritmo da música.
    """
    x = ensure_stereo(audio)
    n = x.shape[1]
    tail_samples = max(0, int(round(tail_beats * (60.0 / bpm) * sr)))
    total = n + tail_samples

    padded = np.zeros((2, total), dtype=np.float32)
    padded[:, :n] = x

    delay_sec = max(0.02, subdivision * (60.0 / bpm))
    delay_samples = max(1, int(round(delay_sec * sr)))

    # Envelope de envio (send) e do sinal seco (dry)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    dry_env = np.ones(total, dtype=np.float32)
    fade_start = float(np.clip(dry_fade_start, 0.0, 0.95))
    fade_mask = u >= fade_start
    if np.any(fade_mask):
        t_f = (u[fade_mask] - fade_start) / max(1e-6, 1.0 - fade_start)
        dry_env[:n][fade_mask] = np.cos(0.5 * np.pi * t_f).astype(np.float32)
    dry_env[n:] = 0.0

    # O envio fica ativo enquanto há sinal antes do corte seco
    send_env = dry_env.copy()

    # Coeficientes dos filtros 1-polo LP/HP no loop de realimentação
    lp_alpha = 1.0 - math.exp(-2.0 * math.pi * tone_high_hz / sr)
    rc_hp = 1.0 / (2.0 * math.pi * tone_low_hz)
    dt = 1.0 / sr
    hp_alpha = rc_hp / (rc_hp + dt)

    wet_l, wet_r = _pingpong_delay_kernel(
        padded[0], padded[1], send_env, delay_samples,
        float(np.clip(feedback, 0.0, 0.92)), float(lp_alpha), float(hp_alpha),
    )
    wet = np.stack([wet_l, wet_r], axis=0)

    out = padded * dry_env[None, :] + wet * np.float32(wet_mix)
    return out.astype(np.float32)


def effect_reverb_wash(
    audio: np.ndarray,
    sr: int,
    room_size: float = 0.85,
    damping: float = 0.4,
    wet_start: float = 0.05,
    wet_end: float = 0.80,
    dry_end: float = 0.15,
    pre_hpf_hz: float = 220.0,
    tail_seconds: float = 0.0,
) -> np.ndarray:
    """Wash de reverb crescente (estilo build-up/transição atmosférica) com pré-HPF limpo."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    tail_samples = max(0, int(round(tail_seconds * sr)))
    total = n + tail_samples

    padded = np.zeros((2, total), dtype=np.float32)
    padded[:, :n] = x

    # Pré-filtro HPF no envio do reverb para nunca embolar sub-graves
    sos = signal.butter(2, min(pre_hpf_hz / (0.5 * sr), 0.45), btype="highpass", output="sos")
    rev_in = signal.sosfilt(sos, padded, axis=1).astype(np.float32)

    board = pedalboard.Pedalboard([
        pedalboard.Reverb(
            room_size=float(np.clip(room_size, 0.0, 1.0)),
            damping=float(np.clip(damping, 0.0, 1.0)),
            wet_level=1.0,
            dry_level=0.0,
            width=1.0,
        )
    ])
    wet = ensure_stereo(board(rev_in, float(sr)))

    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wet_env = np.full(total, float(wet_end), dtype=np.float32)
    wet_env[:n] = float(wet_start) + (float(wet_end) - float(wet_start)) * (u ** 1.4)

    dry_env = np.zeros(total, dtype=np.float32)
    dry_env[:n] = 1.0 + (float(dry_end) - 1.0) * (u ** 1.6)

    out = padded * dry_env[None, :] + wet * wet_env[None, :]
    return out.astype(np.float32)


def effect_beat_repeat(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    divisions: tuple[float, ...] | list[float] = (0.5, 0.25, 0.125),
    hpf_start_hz: float | None = 150.0,
    hpf_end_hz: float | None = 2800.0,
) -> np.ndarray:
    """Beat Repeat / Roll (Stutter) estilo Pioneer/Traktor para build-ups explosivos.

    Divide o trecho entre as subdivisões (ex.: 1/2 -> 1/4 -> 1/8 de batida), repetindo
    o micro-slice inicial de cada estágio com janela de crossfade Hann de 4 ms (zero cliques)
    e varredura opcional de HPF ascendente.
    """
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32 or not divisions:
        return x.copy()

    beat_samples = (60.0 / bpm) * sr
    n_stages = len(divisions)
    stage_len = n // n_stages
    fade = min(int(round(0.004 * sr)), max(4, stage_len // 16))
    out = np.zeros_like(x)

    for s_idx, div in enumerate(divisions):
        s0 = s_idx * stage_len
        s1 = n if s_idx == n_stages - 1 else (s_idx + 1) * stage_len
        chunk_len = max(16, int(round(float(div) * beat_samples)))
        # Captura o micro-slice limpo no início do estágio
        src_end = min(n, s0 + chunk_len)
        grain = x[:, s0:src_end].copy()
        if grain.shape[1] < 16:
            out[:, s0:s1] = x[:, s0:s1]
            continue

        # Micro-envelope Hann nas pontas do grão para zero clique no loop
        f = min(fade, grain.shape[1] // 4)
        if f > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, f, dtype=np.float32)))
            grain[:, :f] *= ramp[None, :]
            grain[:, -f:] *= ramp[::-1][None, :]

        g_len = grain.shape[1]
        pos = s0
        while pos < s1:
            take = min(g_len, s1 - pos)
            out[:, pos : pos + take] = grain[:, :take]
            pos += take

    if hpf_start_hz is not None and hpf_end_hz is not None:
        out = effect_filter_sweep(out, sr, mode="hp", start_hz=hpf_start_hz, end_hz=hpf_end_hz, q=1.5)
    return out.astype(np.float32)


def effect_vinyl_brake(
    audio: np.ndarray,
    sr: int,
    curve_power: float = 2.0,
    end_fade_ratio: float = 0.12,
) -> np.ndarray:
    """Vinyl Brake / Tape Stop: desaceleração contínua de rotação v(u) = (1 - u)^p -> 0.

    Reamostra o áudio com interpolação cúbica acompanhando a integral exata da velocidade:
        pos(u) = (N / (p + 1)) * (1 - (1 - u)^(p + 1))
    """
    del sr
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 16:
        return x.copy()

    p = max(0.5, float(curve_power))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Posição de leitura no buffer original (em amostras)
    src_pos = ((n - 1) / (p + 1.0)) * (1.0 - (1.0 - u) ** (p + 1.0))
    src_pos = np.clip(src_pos, 0.0, n - 1.0)

    t_orig = np.arange(n, dtype=np.float64)
    out = np.empty_like(x)
    for ch in range(2):
        cs = interpolate.CubicSpline(t_orig, x[ch].astype(np.float64))
        out[ch] = cs(src_pos).astype(np.float32)

    # Fade suave no final quando o prato para completamente
    fade_n = max(8, int(round(n * np.clip(end_fade_ratio, 0.02, 0.5))))
    fade_curve = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32))
    out[:, -fade_n:] *= fade_curve[None, :]
    return out


@njit(cache=True)
def _flanger_channel_kernel(
    x: np.ndarray,
    delay_samples_arr: np.ndarray,
    feedback: float,
    mix: float,
) -> np.ndarray:
    n = x.shape[0]
    max_d = int(np.ceil(np.max(delay_samples_arr))) + 4
    buf = np.zeros(max_d, dtype=np.float64)
    out = np.empty(n, dtype=np.float32)
    w = 0
    for i in range(n):
        d = delay_samples_arr[i]
        r = w - d
        while r < 0.0:
            r += max_d
        i0 = int(math.floor(r)) % max_d
        i1 = (i0 + 1) % max_d
        frac = r - math.floor(r)
        delayed = (1.0 - frac) * buf[i0] + frac * buf[i1]

        inp = float(x[i])
        buf[w] = inp + feedback * delayed
        out[i] = np.float32((1.0 - mix) * inp + mix * delayed)

        w += 1
        if w >= max_d:
            w = 0
    return out


def effect_flanger(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    period_beats: float = 4.0,
    min_ms: float = 0.6,
    max_ms: float = 5.5,
    feedback: float = 0.45,
    mix: float = 0.5,
) -> np.ndarray:
    """Flanger estéreo com LFO sincronizado a `period_beats` batidas (desfasado 90° em R)."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 16:
        return x.copy()

    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo_hz = (bpm / 60.0) / max(0.25, float(period_beats))
    min_s = min_ms * 1e-3 * sr
    max_s = max_ms * 1e-3 * sr
    mid_s = 0.5 * (min_s + max_s)
    amp_s = 0.5 * (max_s - min_s)

    d_l = mid_s + amp_s * np.sin(2.0 * np.pi * lfo_hz * t)
    d_r = mid_s + amp_s * np.sin(2.0 * np.pi * lfo_hz * t + 0.5 * np.pi)

    fb = float(np.clip(feedback, -0.85, 0.85))
    mx = float(np.clip(mix, 0.0, 1.0))
    out_l = _flanger_channel_kernel(x[0], d_l, fb, mx)
    out_r = _flanger_channel_kernel(x[1], d_r, fb, mx)
    return np.stack([out_l, out_r], axis=0)


def effect_eq_kill(
    audio: np.ndarray,
    sr: int,
    band: str = "low",
    gain: float = 0.0,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
) -> np.ndarray:
    """Corte de banda (kill) via Isolador LR4 + All-Pass sem deslocamento de fase."""
    x = ensure_stereo(audio)
    gl = gain if band == "low" else 1.0
    gm = gain if band == "mid" else 1.0
    gh = gain if band == "high" else 1.0
    return apply_3band_isolator(x, sr, g_low=gl, g_mid=gm, g_high=gh, low_hz=low_hz, high_hz=high_hz)


def effect_backspin(
    audio: np.ndarray,
    sr: int,
    speed_end: float = 5.5,
    curve_power: float = 2.2,
    end_fade_ratio: float = 0.18,
) -> np.ndarray:
    """Backspin / Spinback de toca-discos: leitura reversa acelerando com whip ressonante."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    p = max(0.6, float(curve_power))
    v0 = 0.55
    v1 = max(1.5, float(speed_end))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Integral normalizada da velocidade reversa v(u) = v0 + (v1 - v0) * u^p
    f_u = v0 * u + ((v1 - v0) / (p + 1.0)) * (u ** (p + 1.0))
    f_max = max(1e-6, float(f_u[-1]))
    src_pos = (n - 1.0) * (1.0 - f_u / f_max)
    src_pos = np.clip(src_pos, 0.0, n - 1.0)

    t_orig = np.arange(n, dtype=np.float64)
    out = np.empty_like(x)
    for ch in range(2):
        cs = interpolate.CubicSpline(t_orig, x[ch].astype(np.float64))
        out[ch] = cs(src_pos).astype(np.float32)

    # Leve abertura de HPF durante o spinback para som de prato autêntico e limpo
    out = effect_filter_sweep(out, sr, mode="hp", start_hz=90.0, end_hz=1900.0, q=1.15)

    fade_n = max(8, int(round(n * np.clip(end_fade_ratio, 0.04, 0.5))))
    fade_curve = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32))
    out[:, -fade_n:] *= fade_curve[None, :]
    return out.astype(np.float32)


@njit(cache=True)
def _smooth_gate_kernel(raw: np.ndarray, atk_coeff: float, rel_coeff: float) -> np.ndarray:
    n = raw.shape[0]
    out = np.empty(n, dtype=np.float32)
    env = float(raw[0]) if n > 0 else 1.0
    for i in range(n):
        target = float(raw[i])
        if target > env:
            env = env + atk_coeff * (target - env)
        else:
            env = env + rel_coeff * (target - env)
        out[i] = np.float32(env)
    return out


def effect_trans_gate(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    subdivision: float = 0.25,
    duty: float = 0.45,
    depth: float = 0.90,
    attack_ms: float = 4.0,
    release_ms: float = 12.0,
    pattern: tuple[int, ...] | list[int] | None = None,
) -> np.ndarray:
    """Trance Gate / Chopper estilo Pioneer DJM Trans sincronizado ao BPM (zero cliques)."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    sub = max(0.0625, float(subdivision))
    dty = float(np.clip(duty, 0.1, 0.95))
    dep = float(np.clip(depth, 0.0, 1.0))
    beat_sec = 60.0 / max(20.0, float(bpm))
    beats_t = np.arange(n, dtype=np.float64) / (float(sr) * beat_sec)
    step_f = beats_t / sub
    step_idx = np.floor(step_f).astype(np.int64)
    phase = step_f - step_idx

    raw_gate = (phase < dty).astype(np.float32)
    if pattern:
        pat = np.asarray([1.0 if int(v) > 0 else 0.0 for v in pattern], dtype=np.float32)
        if len(pat) > 0:
            raw_gate *= pat[step_idx % len(pat)]

    atk = 1.0 - math.exp(-1.0 / max(1.0, (max(0.5, float(attack_ms)) * 1e-3) * sr))
    rel = 1.0 - math.exp(-1.0 / max(1.0, (max(0.5, float(release_ms)) * 1e-3) * sr))
    smooth = _smooth_gate_kernel(raw_gate, atk, rel)
    gain = (1.0 - dep) + dep * smooth
    return (x * gain[None, :]).astype(np.float32)


@njit(cache=True)
def _phaser_channel_kernel(
    x: np.ndarray,
    coeff_arr: np.ndarray,
    stages: int,
    feedback: float,
    mix: float,
) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    states = np.zeros(stages, dtype=np.float64)
    fb_val = 0.0
    for i in range(n):
        a = float(coeff_arr[i])
        inp = float(x[i])
        sig = inp + feedback * fb_val
        for s in range(stages):
            y = a * sig + states[s]
            states[s] = sig - a * y
            sig = y
        fb_val = sig
        out[i] = np.float32((1.0 - mix) * inp + mix * sig)
    return out


def effect_phaser(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    period_beats: float = 8.0,
    min_hz: float = 260.0,
    max_hz: float = 3400.0,
    stages: int = 6,
    feedback: float = 0.45,
    mix: float = 0.55,
) -> np.ndarray:
    """Phaser estéreo de 6 estágios All-Pass com LFO sincronizado ao compasso (90° L/R)."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo_hz = (max(20.0, float(bpm)) / 60.0) / max(0.5, float(period_beats))
    lo = max(40.0, float(min_hz))
    hi = min(sr * 0.42, max(lo + 40.0, float(max_hz)))
    log_lo, log_hi = math.log(lo), math.log(hi)

    lfo_l = 0.5 * (1.0 + np.sin(2.0 * np.pi * lfo_hz * t))
    lfo_r = 0.5 * (1.0 + np.sin(2.0 * np.pi * lfo_hz * t + 0.5 * np.pi))

    fc_l = np.exp(log_lo + (log_hi - log_lo) * lfo_l)
    fc_r = np.exp(log_lo + (log_hi - log_lo) * lfo_r)
    tan_l = np.tan(np.pi * fc_l / float(sr))
    tan_r = np.tan(np.pi * fc_r / float(sr))
    a_l = (tan_l - 1.0) / (tan_l + 1.0)
    a_r = (tan_r - 1.0) / (tan_r + 1.0)

    n_st = max(2, min(12, int(stages)))
    fb = float(np.clip(feedback, -0.82, 0.82))
    mx = float(np.clip(mix, 0.0, 1.0))
    out_l = _phaser_channel_kernel(x[0], a_l, n_st, fb, mx)
    out_r = _phaser_channel_kernel(x[1], a_r, n_st, fb, mx)
    return np.stack([out_l, out_r], axis=0)


def effect_noise_riser(
    audio: np.ndarray,
    sr: int,
    mode: str = "up",
    start_hz: float = 280.0,
    end_hz: float = 8200.0,
    q: float = 2.6,
    level: float = 0.28,
    mix_dry: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Pioneer DJM Sound Color FX Noise Sweep: ruído estéreo filtrado ressonante para build-ups e impactos."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal((2, n)).astype(np.float32)
    # Suavização leve estilo ruído rosa para não ficar estridente
    sos_pink = signal.butter(1, min(3200.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    pink = signal.sosfilt(sos_pink, white, axis=1).astype(np.float32)

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    s_hz = max(40.0, float(start_hz))
    e_hz = max(40.0, float(end_hz))
    if mode == "down":
        cutoff = e_hz * (s_hz / e_hz) ** u
        env = ((1.0 - u) ** 1.7 * (1.0 - np.exp(-u * 60.0))).astype(np.float32)
    else:
        cutoff = s_hz * (e_hz / s_hz) ** u
        env = (u ** 1.85).astype(np.float32)
        # Micro fade-out final de 6 ms para evitar estalo na transição
        tail = min(int(0.006 * sr), n // 8)
        if tail > 1:
            env[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)

    swept = svf_filter(pink, sr, cutoff_hz=cutoff, q=float(np.clip(q, 0.6, 6.0)), mode="bp")
    rms_n = float(np.sqrt(np.mean(swept.astype(np.float64) ** 2))) + 1e-6
    ref_rms = max(0.08, float(np.sqrt(np.mean(x.astype(np.float64) ** 2))))
    riser = (swept / rms_n) * (ref_rms * float(np.clip(level, 0.02, 1.5))) * env[None, :]
    return (x * np.float32(mix_dry) + riser).astype(np.float32)


def effect_spiral_echo(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    subdivision: float = 0.5,
    feedback: float = 0.62,
    wet_mix: float = 0.72,
    pitch_ratio: float = 1.06,
    dry_fade_start: float = 0.50,
    tail_beats: float = 2.0,
) -> np.ndarray:
    """Pioneer DJM Spiral / Pitch Echo: cada repetição no BPM desloca o pitch em espiral estéreo."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    beat_sec = 60.0 / max(20.0, float(bpm))
    delay_samples = max(64, int(round(max(0.0625, float(subdivision)) * beat_sec * sr)))
    tail_samples = max(0, int(round(max(0.0, float(tail_beats)) * beat_sec * sr)))
    total = n + tail_samples

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    dry_env = np.ones(n, dtype=np.float32)
    fs = float(np.clip(dry_fade_start, 0.0, 0.98))
    mask = u >= fs
    if np.any(mask):
        tf = (u[mask] - fs) / max(1e-6, 1.0 - fs)
        dry_env[mask] = np.cos(0.5 * np.pi * tf).astype(np.float32)

    out = np.zeros((2, total), dtype=np.float32)
    out[:, :n] = x * dry_env[None, :]

    # Filtro passa-banda quente para as espirais
    lo_n = min(300.0 / (0.5 * sr), 0.40)
    hi_n = min(5600.0 / (0.5 * sr), 0.46)
    sos_bp = signal.butter(2, [lo_n, hi_n], btype="bandpass", output="sos")

    fb = float(np.clip(feedback, 0.1, 0.88))
    pr = float(np.clip(pitch_ratio, 0.80, 1.25))
    wet = np.zeros((2, total), dtype=np.float32)

    tap = signal.sosfilt(sos_bp, x * dry_env[None, :], axis=1).astype(np.float32)
    gain = fb
    max_taps = 7
    for k in range(1, max_taps + 1):
        offset = k * delay_samples
        if offset >= total or gain < 0.02:
            break
        # Reamostra cada tap em `pr` para criar a subida/descida em espiral
        m_in = tap.shape[1]
        m_out = max(16, int(round(m_in / pr)))
        pos = np.linspace(0.0, m_in - 1.0, m_out, dtype=np.float64)
        t_in = np.arange(m_in, dtype=np.float64)
        shifted = np.stack([
            np.interp(pos, t_in, tap[1].astype(np.float64)).astype(np.float32),  # ping-pong L <-> R
            np.interp(pos, t_in, tap[0].astype(np.float64)).astype(np.float32),
        ], axis=0)
        tap = signal.sosfilt(sos_bp, shifted, axis=1).astype(np.float32)

        take = min(tap.shape[1], total - offset)
        wet[:, offset : offset + take] += tap[:, :take] * np.float32(gain)
        gain *= fb

    out += wet * np.float32(np.clip(wet_mix, 0.0, 1.2))
    return out.astype(np.float32)


def effect_bitcrush(
    audio: np.ndarray,
    sr: int,
    bits: float = 6.0,
    downsample: int = 6,
    mix: float = 0.75,
    ramp: bool = True,
) -> np.ndarray:
    """Pioneer DJM Crush: redução de resolução de bits + decimação de sample rate (textura lo-fi)."""
    del sr
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 16:
        return x.copy()

    ds = max(1, min(32, int(round(downsample))))
    levels = 2.0 ** float(np.clip(bits, 2.0, 14.0))
    quant = np.round(x * levels) / levels
    if ds > 1:
        held = np.repeat(quant[:, ::ds], ds, axis=1)[:, :n]
    else:
        held = quant

    mx = float(np.clip(mix, 0.0, 1.0))
    if ramp:
        w = (0.15 * mx + 0.85 * mx * np.linspace(0.0, 1.0, n, dtype=np.float32) ** 1.3)[None, :]
    else:
        w = np.float32(mx)
    return (x * (1.0 - w) + held * w).astype(np.float32)


def effect_slip_roll(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    loop_beats: float = 0.5,
    hpf_start_hz: float | None = 120.0,
    hpf_end_hz: float | None = 1800.0,
    stutter_fade_ms: float = 4.0,
) -> np.ndarray:
    """Slip Roll / Loop Roll: repete uma fatia fixa de `loop_beats` com zero cliques e volta exata na grade."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    beat_samples = (60.0 / max(20.0, float(bpm))) * sr
    chunk_len = max(32, min(n, int(round(max(0.0625, float(loop_beats)) * beat_samples))))
    grain = x[:, :chunk_len].copy()

    f = min(int(round(max(1.0, float(stutter_fade_ms)) * 1e-3 * sr)), chunk_len // 4)
    if f > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, f, dtype=np.float32)))
        grain[:, :f] *= ramp[None, :]
        grain[:, -f:] *= ramp[::-1][None, :]

    out = np.zeros_like(x)
    pos = 0
    while pos < n:
        take = min(chunk_len, n - pos)
        out[:, pos : pos + take] = grain[:, :take]
        pos += take

    if hpf_start_hz is not None and hpf_end_hz is not None:
        out = effect_filter_sweep(out, sr, mode="hp", start_hz=float(hpf_start_hz), end_hz=float(hpf_end_hz), q=1.4)
    return out.astype(np.float32)


def effect_sub_drop(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    start_hz: float = 92.0,
    end_hz: float = 34.0,
    level: float = 0.42,
    decay_beats: float = 2.5,
) -> np.ndarray:
    """Impacto 808 Sub-Bass Drop: boom sub-grave descendente sincronizado ao downbeat."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n < 32:
        return x.copy()

    beat_sec = 60.0 / max(20.0, float(bpm))
    drop_len = min(n, max(64, int(round(max(0.5, float(decay_beats)) * beat_sec * sr))))
    t = np.arange(drop_len, dtype=np.float64) / float(sr)

    s_hz = max(40.0, float(start_hz))
    e_hz = max(24.0, min(s_hz, float(end_hz)))
    tau_f = max(0.06, 0.32 * beat_sec)
    f_inst = e_hz + (s_hz - e_hz) * np.exp(-t / tau_f)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)

    dur = max(0.1, drop_len / float(sr))
    atk = 1.0 - np.exp(-t / 0.005)
    dec = np.exp(-t / (0.42 * dur))
    fade_out = np.ones(drop_len, dtype=np.float64)
    fo_n = min(int(0.04 * sr), drop_len // 4)
    if fo_n > 1:
        fade_out[-fo_n:] = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fo_n))
    # Saturação analógica sutil (2º harmônico) para soar presente mesmo em caixas pequenas
    sub = np.tanh(1.35 * np.sin(phase)) * atk * dec * fade_out

    ref_rms = max(0.10, float(np.sqrt(np.mean(x.astype(np.float64) ** 2))))
    sub_f32 = (sub * ref_rms * float(np.clip(level, 0.05, 1.2))).astype(np.float32)

    out = x.copy()
    # Leve ducking no ataque (primeiros 80 ms) para headroom limpo
    duck_n = min(int(0.08 * sr), drop_len)
    if duck_n > 4:
        duck = np.linspace(0.78, 1.0, duck_n, dtype=np.float32)[None, :]
        out[:, :duck_n] *= duck
    out[0, :drop_len] += sub_f32
    out[1, :drop_len] += sub_f32
    return out.astype(np.float32)


def render_loop_clip(
    slice_audio: np.ndarray,
    sr: int,
    bpm: float,
    spec: LoopSpec,
    target_samples: int | None = None,
) -> np.ndarray:
    """Constrói um clipe de loop contínuo sem cliques a partir de `slice_audio` seguindo `LoopSpec`.

    Modos suportados:
    - `repeat`: repetição limpa com crossfade de costura Hann de ~8 ms
    - `ramp_hpf`: repetições com abertura progressiva de filtro HPF
    - `ramp_lpf`: repetições com fechamento/abertura progressiva de filtro LPF
    - `roll_halving`: dobra a velocidade do loop a cada estágio (L -> L/2 -> L/4 -> L/8)
    - `echo_fade`: repetições alimentando eco ping-pong na segunda metade
    """
    src = ensure_stereo(slice_audio)
    m = src.shape[1]
    if m < 32:
        return src.copy()

    total = int(target_samples) if target_samples is not None else int(m * max(2, int(spec.repeats)))
    total = max(m, total)
    fade = min(int(round(0.008 * sr)), max(4, m // 12))

    def _tile(grain: np.ndarray, length: int) -> np.ndarray:
        g = grain.copy()
        gl = g.shape[1]
        if gl < 8:
            return np.zeros((2, length), dtype=np.float32)
        f = min(fade, gl // 4)
        buf = np.zeros((2, length), dtype=np.float32)
        # Overlap-add na emenda entre repetições com período exato `gl` (sem deriva rítmica!)
        pos = 0
        first = True
        while pos < length:
            take = min(gl, length - pos)
            seg = g[:, :take].copy()
            if not first and f > 1 and take >= f:
                w = (0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, f, dtype=np.float32)))[None, :]
                buf[:, pos : pos + f] = buf[:, pos : pos + f] * (1.0 - w) + seg[:, :f] * w
                if take > f:
                    buf[:, pos + f : pos + take] = seg[:, f:take]
            else:
                buf[:, pos : pos + take] = seg
            pos += gl
            first = False
        return buf

    if spec.mode == "roll_halving":
        # 3 estágios: 1x -> 1/2 -> 1/4 do loop original
        stages = [1.0, 0.5, 0.25]
        st_len = total // len(stages)
        chunks: list[np.ndarray] = []
        for idx, frac in enumerate(stages):
            cur_len = total - idx * st_len if idx == len(stages) - 1 else st_len
            g_len = max(32, int(round(m * frac)))
            chunks.append(_tile(src[:, :g_len], cur_len))
        out = np.concatenate(chunks, axis=1)
        hpf_s = float(spec.params.get("hpf_start_hz", 140.0))
        hpf_e = float(spec.params.get("hpf_end_hz", 2400.0))
        return effect_filter_sweep(out, sr, mode="hp", start_hz=hpf_s, end_hz=hpf_e, q=1.45)

    out = _tile(src, total)
    if spec.mode == "ramp_hpf":
        return effect_filter_sweep(
            out, sr, mode="hp",
            start_hz=float(spec.params.get("start_hz", 60.0)),
            end_hz=float(spec.params.get("end_hz", 2600.0)),
            q=float(spec.params.get("q", 1.4)),
        )
    if spec.mode == "ramp_lpf":
        return effect_filter_sweep(
            out, sr, mode="lp",
            start_hz=float(spec.params.get("start_hz", 12000.0)),
            end_hz=float(spec.params.get("end_hz", 420.0)),
            q=float(spec.params.get("q", 1.4)),
        )
    if spec.mode == "echo_fade":
        return effect_echo_out(
            out, sr, bpm=bpm,
            subdivision=float(spec.params.get("subdivision", 0.75)),
            feedback=float(spec.params.get("feedback", 0.55)),
            wet_mix=float(spec.params.get("wet_mix", 0.70)),
            dry_fade_start=float(spec.params.get("dry_fade_start", 0.45)),
            tail_beats=0.0,
        )[:, :total]
    return out.astype(np.float32)


def apply_effect_clip(audio: np.ndarray, sr: int, bpm: float, spec: EffectSpec) -> np.ndarray:
    """Aplica um `EffectSpec` a um trecho de áudio já recortado para a janela do efeito."""
    p: dict[str, Any] = spec.params
    if spec.kind == "filter_sweep":
        return effect_filter_sweep(
            audio, sr,
            mode=str(p.get("mode", "hp")),
            start_hz=float(p.get("start_hz", 80.0)),
            end_hz=float(p.get("end_hz", 4200.0)),
            q=float(p.get("q", 1.4)),
            knob_start=p.get("knob_start"),
            knob_end=p.get("knob_end"),
        )
    if spec.kind == "echo_out":
        return effect_echo_out(
            audio, sr, bpm=bpm,
            subdivision=float(p.get("subdivision", 0.75)),
            feedback=float(p.get("feedback", 0.55)),
            wet_mix=float(p.get("wet_mix", 0.75)),
            dry_fade_start=float(p.get("dry_fade_start", 0.35)),
            tail_beats=float(p.get("tail_beats", 0.0)),
        )
    if spec.kind == "reverb_wash":
        return effect_reverb_wash(
            audio, sr,
            room_size=float(p.get("room_size", 0.85)),
            damping=float(p.get("damping", 0.4)),
            wet_start=float(p.get("wet_start", 0.05)),
            wet_end=float(p.get("wet_end", 0.80)),
            dry_end=float(p.get("dry_end", 0.25)),
            tail_seconds=float(p.get("tail_seconds", 0.0)),
        )
    if spec.kind == "beat_repeat":
        return effect_beat_repeat(
            audio, sr, bpm=bpm,
            divisions=tuple(p.get("divisions", (0.5, 0.25, 0.125))),
            hpf_start_hz=p.get("hpf_start_hz", 140.0),
            hpf_end_hz=p.get("hpf_end_hz", 2600.0),
        )
    if spec.kind == "vinyl_brake":
        return effect_vinyl_brake(
            audio, sr,
            curve_power=float(p.get("curve_power", 2.0)),
            end_fade_ratio=float(p.get("end_fade_ratio", 0.12)),
        )
    if spec.kind == "flanger":
        return effect_flanger(
            audio, sr, bpm=bpm,
            period_beats=float(p.get("period_beats", 4.0)),
            min_ms=float(p.get("min_ms", 0.6)),
            max_ms=float(p.get("max_ms", 5.5)),
            feedback=float(p.get("feedback", 0.45)),
            mix=float(p.get("mix", 0.5)),
        )
    if spec.kind == "eq_kill":
        return effect_eq_kill(
            audio, sr,
            band=str(p.get("band", "low")),
            gain=float(p.get("gain", 0.0)),
        )
    if spec.kind == "backspin":
        return effect_backspin(
            audio, sr,
            speed_end=float(p.get("speed_end", 5.5)),
            curve_power=float(p.get("curve_power", 2.2)),
            end_fade_ratio=float(p.get("end_fade_ratio", 0.18)),
        )
    if spec.kind == "trans_gate":
        return effect_trans_gate(
            audio, sr, bpm=bpm,
            subdivision=float(p.get("subdivision", 0.25)),
            duty=float(p.get("duty", 0.45)),
            depth=float(p.get("depth", 0.90)),
            attack_ms=float(p.get("attack_ms", 4.0)),
            release_ms=float(p.get("release_ms", 12.0)),
            pattern=p.get("pattern"),
        )
    if spec.kind == "phaser":
        return effect_phaser(
            audio, sr, bpm=bpm,
            period_beats=float(p.get("period_beats", 8.0)),
            min_hz=float(p.get("min_hz", 260.0)),
            max_hz=float(p.get("max_hz", 3400.0)),
            stages=int(p.get("stages", 6)),
            feedback=float(p.get("feedback", 0.45)),
            mix=float(p.get("mix", 0.55)),
        )
    if spec.kind == "noise_riser":
        return effect_noise_riser(
            audio, sr,
            mode=str(p.get("mode", "up")),
            start_hz=float(p.get("start_hz", 280.0)),
            end_hz=float(p.get("end_hz", 8200.0)),
            q=float(p.get("q", 2.6)),
            level=float(p.get("level", 0.28)),
            mix_dry=float(p.get("mix_dry", 1.0)),
            seed=int(p.get("seed", 42)),
        )
    if spec.kind == "spiral_echo":
        return effect_spiral_echo(
            audio, sr, bpm=bpm,
            subdivision=float(p.get("subdivision", 0.5)),
            feedback=float(p.get("feedback", 0.62)),
            wet_mix=float(p.get("wet_mix", 0.72)),
            pitch_ratio=float(p.get("pitch_ratio", 1.06)),
            dry_fade_start=float(p.get("dry_fade_start", 0.50)),
            tail_beats=float(p.get("tail_beats", 2.0)),
        )
    if spec.kind == "bitcrush":
        return effect_bitcrush(
            audio, sr,
            bits=float(p.get("bits", 6.0)),
            downsample=int(p.get("downsample", 6)),
            mix=float(p.get("mix", 0.75)),
            ramp=bool(p.get("ramp", True)),
        )
    if spec.kind == "slip_roll":
        return effect_slip_roll(
            audio, sr, bpm=bpm,
            loop_beats=float(p.get("loop_beats", 0.5)),
            hpf_start_hz=p.get("hpf_start_hz", 120.0),
            hpf_end_hz=p.get("hpf_end_hz", 1800.0),
            stutter_fade_ms=float(p.get("stutter_fade_ms", 4.0)),
        )
    if spec.kind == "sub_drop":
        return effect_sub_drop(
            audio, sr, bpm=bpm,
            start_hz=float(p.get("start_hz", 92.0)),
            end_hz=float(p.get("end_hz", 34.0)),
            level=float(p.get("level", 0.42)),
            decay_beats=float(p.get("decay_beats", 2.5)),
        )
    raise ValueError(f"efeito não suportado: {spec.kind!r}")


def apply_track_effects(
    audio: np.ndarray,
    sr: int,
    grid: BeatGrid,
    effects: tuple[EffectSpec, ...] | list[EffectSpec],
    offset_seconds: float = 0.0,
) -> np.ndarray:
    """Aplica uma lista de efeitos sincronizados em janelas específicas da faixa, com crossfade suave de borda."""
    out = ensure_stereo(audio).copy()
    n = out.shape[1]
    xfade = max(16, int(round(0.010 * sr)))  # 10 ms de crossfade de entrada/saída

    for spec in effects:
        t0 = grid.time(spec.at_beat) - offset_seconds
        t1 = grid.time(spec.at_beat + spec.duration_beats) - offset_seconds
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        if i1 - i0 < 64:
            continue

        seg = out[:, i0:i1].copy()
        processed = apply_effect_clip(seg, sr, grid.bpm, spec)

        # Se o efeito gerar cauda (echo_out / reverb_wash), mescla a cauda sobre o áudio seguinte
        proc_len = processed.shape[1]
        main_len = i1 - i0
        main_part = processed[:, :main_len]

        f = min(xfade, main_len // 4)
        if f > 1:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)
            main_part[:, :f] = seg[:, :f] * (1.0 - w[None, :]) + main_part[:, :f] * w[None, :]
            if proc_len == main_len:
                main_part[:, -f:] = main_part[:, -f:] * (1.0 - w[None, :]) + seg[:, -f:] * w[None, :]

        out[:, i0:i1] = main_part
        if proc_len > main_len and i1 < n:
            tail = processed[:, main_len:]
            take = min(tail.shape[1], n - i1)
            out[:, i1 : i1 + take] += tail[:, :take]

    return out

"""Biblioteca de efeitos DJ sincronizados ao BPM (Beat-Synced FX Engine).

Todos os efeitos operam em estéreo canônico `(2, N)` float32, parametrizados em batidas:
- `filter_sweep`: varredura HPF/LPF/Color FX via Cytomic TPT-SVF
- `echo_out`: delay estéreo ping-pong com feedback filtrado (estilo Pioneer DJM Echo) + cauda
- `reverb_wash`: wash crescente de reverb (Pedalboard) com pré-HPF para não embolar grave
- `beat_repeat`: stutter / roll progressivo (1/2 -> 1/4 -> 1/8 -> 1/16) com micro-crossfades Hann
- `vinyl_brake`: parada de toca-discos com desaceleração exponencial e interpolação cúbica
- `flanger`: modulação LFO em batidas sobre linha de atraso fracionária
- `eq_kill`: corte total de banda (Low/Mid/High) via Isolador LR4 + All-Pass
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pedalboard
from scipy import interpolate, signal

from ..domain import BeatGrid, EffectSpec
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

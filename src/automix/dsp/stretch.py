"""Time-stretching com preservação de transientes (Rubber Band via Pedalboard),
warping sincronizado a `TempoRamp` e alinhamento fino de fase pelo kick (< 1 ms).
"""

from __future__ import annotations

import numpy as np
import pedalboard
from scipy import signal

from ..domain import BeatGrid, TempoRamp


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Garante formato canônico `(2, N)` float32 contíguo em memória."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(np.stack([arr, arr], axis=0))
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return np.ascontiguousarray(arr)
        if arr.shape[0] == 1:
            return np.ascontiguousarray(np.repeat(arr, 2, axis=0))
        if arr.shape[1] == 2 and arr.shape[0] > 2:
            return np.ascontiguousarray(arr.T)
        # Multicanal (>2): downmix para estéreo
        return np.ascontiguousarray(arr[:2])
    raise ValueError(f"formato de áudio não suportado: {arr.shape}")


def fit_length(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Ajusta o comprimento de `(C, N)` para `target_samples` com fade de borda seguro."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    if n == target_samples:
        return x
    if n > target_samples:
        return x[:, :target_samples].copy()
    pad = np.zeros((2, target_samples - n), dtype=np.float32)
    return np.concatenate([x, pad], axis=1)


# Contexto extra (em segundos) processado antes e depois de cada trecho pelo Rubber Band e descartado.
# O stretcher devolve um início com fade-in/silêncio (~10–45 ms) e, no modo de razão variável, uma
# cauda silenciosa de ~95 ms; com essas guardas o trecho útil nunca contém essas bordas.
_STRETCH_GUARD_SECONDS = 0.25


def _rubberband(x: np.ndarray, sr: int, stretch: float | np.ndarray, pitch: float, high_quality: bool) -> np.ndarray:
    return ensure_stereo(
        pedalboard.time_stretch(
            x,
            float(sr),
            stretch_factor=stretch,
            pitch_shift_in_semitones=float(pitch),
            high_quality=high_quality,
            transient_mode="crisp",
            transient_detector="compound",
            retain_phase_continuity=True,
            preserve_formants=True,
        )
    )


def take_samples(audio: np.ndarray, start: int, length: int) -> np.ndarray:
    """Recorta `length` amostras a partir do índice `start` (pode ser negativo), com zero-padding nas bordas."""
    x = ensure_stereo(audio)
    n = x.shape[1]
    length = max(0, int(length))
    out = np.zeros((2, length), dtype=np.float32)
    src0 = max(0, start)
    src1 = min(n, start + length)
    if src1 > src0:
        out[:, src0 - start : src1 - start] = x[:, src0:src1]
    return out


def time_stretch_constant(
    audio: np.ndarray,
    sr: int,
    speed_ratio: float = 1.0,
    pitch_shift_semitones: float = 0.0,
    high_quality: bool = True,
) -> np.ndarray:
    """Altera andamento e/ou tom via Rubber Band R3 mantendo transientes nítidos e formantes.

    O sinal é processado com guardas de silêncio nas duas pontas para que o fade-in inicial do
    stretcher não "engula" o começo do trecho; a saída tem exatamente `round(N / speed_ratio)` amostras.
    """
    x = ensure_stereo(audio)
    if abs(speed_ratio - 1.0) < 1e-4 and abs(pitch_shift_semitones) < 1e-4:
        return x.copy()
    n = x.shape[1]
    guard = int(round(_STRETCH_GUARD_SECONDS * sr))
    padded = np.pad(x, ((0, 0), (guard, guard)))
    stretched = _rubberband(padded, sr, float(speed_ratio), pitch_shift_semitones, high_quality)
    return take_samples(stretched, int(round(guard / speed_ratio)), int(round(n / speed_ratio)))


def extract_segment(audio: np.ndarray, sr: int, t0: float, t1: float) -> np.ndarray:
    """Extrai trecho `[t0, t1]` em segundos de `(2, N)` com zero-padding seguro nas bordas."""
    i0 = int(round(t0 * sr))
    i1 = int(round(t1 * sr))
    return take_samples(audio, i0, max(1, i1 - i0))


def tempo_ramp_source_times(grid: BeatGrid, start_beat: float, ramp: TempoRamp, t_out: np.ndarray) -> np.ndarray:
    """Mapa exato: instante de saída (s, relativo ao início da transição) -> instante na faixa de origem (s).

    Fora de `[0, ramp.duration]` a faixa segue no andamento das pontas da rampa (pre/post-roll).
    """
    t = np.atleast_1d(np.asarray(t_out, dtype=np.float64))
    dur = ramp.duration
    phi = np.empty_like(t)
    lo = t < 0.0
    hi = t > dur
    mid = ~(lo | hi)
    phi[mid] = ramp.beat(t[mid])
    phi[lo] = t[lo] * (ramp.bpm_start / 60.0)
    phi[hi] = ramp.beats + (t[hi] - dur) * (ramp.bpm_end / 60.0)
    return grid.times_array(start_beat + phi)


def tempo_ramp_output_times(grid: BeatGrid, start_beat: float, ramp: TempoRamp, t_src: np.ndarray) -> np.ndarray:
    """Inverso exato de `tempo_ramp_source_times`: instante na origem (s) -> instante de saída (s)."""
    phi = grid.beats_array(np.atleast_1d(np.asarray(t_src, dtype=np.float64))) - start_beat
    out = np.empty_like(phi)
    lo = phi < 0.0
    hi = phi > ramp.beats
    mid = ~(lo | hi)
    out[mid] = ramp.time(phi[mid])
    out[lo] = phi[lo] * (60.0 / ramp.bpm_start)
    out[hi] = ramp.duration + (phi[hi] - ramp.beats) * (60.0 / ramp.bpm_end)
    return out


def warp_to_tempo_ramp(
    audio: np.ndarray,
    sr: int,
    grid: BeatGrid,
    start_beat: float,
    ramp: TempoRamp,
    pitch_shift_semitones: float = 0.0,
    high_quality: bool = True,
    pad_before: int = 0,
    pad_after: int = 0,
) -> np.ndarray:
    """Mapeia o trecho `[start_beat, start_beat + ramp.beats]` da faixa para a grade da `TempoRamp`.

    A batida `start_beat + phi` da origem cai exatamente em `ramp.time(phi)` na saída. A razão de
    velocidade instantânea por amostra de entrada é a derivada do mapa de tempo:
        speed(t_src) = d t_src / d t_out = B_target(phi) / B_src_local(phi)
    aplicada pelo time-stretcher variável do Rubber Band (Pedalboard).

    Retorna `pad_before + round(ramp.duration * sr) + pad_after` amostras: o índice `pad_before`
    corresponde ao início da transição; os pads contêm a faixa continuando no andamento das pontas
    da rampa (úteis para aquecer filtros, deslocar fase sem inserir silêncio e casar emendas).
    """
    x = ensure_stereo(audio)
    target = max(1, int(round(ramp.duration * sr)))
    pad_before = max(0, int(pad_before))
    pad_after = max(0, int(pad_after))
    total = pad_before + target + pad_after
    guard = int(round(_STRETCH_GUARD_SECONDS * sr))

    # Janela da origem que cobre a saída [-(pad_before + guard), target + pad_after + guard]
    t_edges = tempo_ramp_source_times(
        grid, start_beat, ramp, np.array([-(pad_before + guard) / sr, (target + pad_after + guard) / sr])
    )
    i_lo = int(np.floor(t_edges[0] * sr))
    i_hi = int(np.ceil(t_edges[1] * sr)) + 1
    seg = take_samples(x, i_lo, i_hi - i_lo)

    t_src = (i_lo + np.arange(seg.shape[1], dtype=np.float64)) / float(sr)
    t_out = tempo_ramp_output_times(grid, start_beat, ramp, t_src)
    # Índice (na saída do stretcher) onde começa a janela pedida: a 1ª amostra de entrada cai em t_out[0]
    first = int(round(-pad_before - t_out[0] * sr))

    speed = np.clip((1.0 / sr) / np.maximum(np.gradient(t_out), 1e-12), 0.5, 2.0)

    # Sem mudança de andamento nem de tom: cópia exata da origem (sem passar pelo stretcher)
    if np.max(np.abs(speed - 1.0)) < 1e-4 and abs(pitch_shift_semitones) < 1e-4:
        return take_samples(seg, first, total)

    stretch_arg: float | np.ndarray = float(np.mean(speed)) if np.ptp(speed) < 1e-7 else speed
    warped = _rubberband(seg, sr, stretch_arg, pitch_shift_semitones, high_quality)
    return take_samples(warped, first, total)


def estimate_alignment_lag(
    reference: np.ndarray,
    search: np.ndarray,
    max_lag: int,
    sr: int,
    lowpass_hz: float = 1500.0,
) -> tuple[int, float]:
    """Encontra o atraso inteiro que alinha `reference` dentro de `search` (correlação normalizada).

    `search` deve ter `len(reference) + 2 * max_lag` amostras e estar centrado: `lag = 0` significa
    `search[max_lag + i] ≈ reference[i]`. Retorna `(lag, correlação_no_pico)` com `lag` em
    `[-max_lag, max_lag]`. Usa só a faixa < `lowpass_hz`, robusta a pequenas diferenças de fase de
    agudos introduzidas pelo time-stretcher.
    """
    r = ensure_stereo(reference).mean(axis=0).astype(np.float64)
    s = ensure_stereo(search).mean(axis=0).astype(np.float64)
    m = len(r)
    if m < 32 or len(s) < m + 2 * max_lag:
        return 0, 0.0
    s = s[: m + 2 * max_lag]
    sos = signal.butter(4, min(lowpass_hz / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    r = signal.sosfiltfilt(sos, r)
    s = signal.sosfiltfilt(sos, s)
    corr = signal.correlate(s, r, mode="valid", method="fft")
    csum = np.concatenate([[0.0], np.cumsum(s * s)])
    e_s = csum[m:] - csum[:-m]
    e_r = float(np.dot(r, r))
    if e_r <= 1e-12:
        return 0, 0.0
    ncc = corr / np.sqrt(np.maximum(e_s, 1e-12) * e_r)
    j = int(np.argmax(ncc))
    return j - max_lag, float(ncc[j])


def refine_kick_phase(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    max_shift_ms: float = 35.0,
) -> tuple[int, float]:
    """Calcula o deslocamento fino (em amostras) para alinhar os kicks de B aos de A.

    Retorna `(shift_samples, confidence)` onde `shift_samples > 0` indica que B deve ser
    atrasado em `shift_samples` amostras (deslocado para a direita) para casar o ataque do kick.
    """
    a = ensure_stereo(audio_a).mean(axis=0).astype(np.float64)
    b = ensure_stereo(audio_b).mean(axis=0).astype(np.float64)
    n = min(len(a), len(b))
    if n < int(sr * 0.5):
        return 0, 0.0
    a, b = a[:n], b[:n]

    # Filtra apenas região de kick/sub (< 150 Hz)
    sos = signal.butter(4, min(150.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    la = signal.sosfilt(sos, a)
    lb = signal.sosfilt(sos, b)

    # Envelope de ataque (derivada positiva da energia RMS em janelas de 2 ms)
    hop = max(1, int(round(sr * 0.002)))
    n_frames = n // hop
    if n_frames < 20:
        return 0, 0.0

    ea = np.sqrt(np.mean(la[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    eb = np.sqrt(np.mean(lb[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))

    oa = np.maximum(0.0, np.diff(ea, prepend=ea[0]))
    ob = np.maximum(0.0, np.diff(eb, prepend=eb[0]))

    norm = float(np.linalg.norm(oa) * np.linalg.norm(ob))
    if norm < 1e-8:
        return 0, 0.0

    max_lag_frames = max(1, int(round((max_shift_ms * 1e-3 * sr) / hop)))
    lags = np.arange(-max_lag_frames, max_lag_frames + 1)
    scores = np.empty(len(lags), dtype=np.float64)

    for idx, lag in enumerate(lags):
        if lag >= 0:
            scores[idx] = float(np.dot(oa[lag:], ob[: n_frames - lag])) / norm
        else:
            k = -lag
            scores[idx] = float(np.dot(oa[: n_frames - k], ob[k:])) / norm

    best_i = int(np.argmax(scores))
    best_score = float(scores[best_i])
    med_score = float(np.median(scores))
    # Confiança mede quão destacado é o pico em relação ao fundo
    confidence = max(0.0, min(1.0, (best_score - med_score) / (best_score + 1e-8)))

    if best_score < 0.12 or confidence < 0.25:
        return 0, confidence
    return int(lags[best_i] * hop), confidence


def shift_audio(audio: np.ndarray, shift_samples: int) -> np.ndarray:
    """Desloca áudio estéreo por `shift_samples` (>0 atrasa / insere silêncio no início)."""
    x = ensure_stereo(audio)
    if shift_samples == 0:
        return x.copy()
    n = x.shape[1]
    out = np.zeros_like(x)
    if shift_samples > 0:
        if shift_samples < n:
            out[:, shift_samples:] = x[:, : n - shift_samples]
    else:
        s = -shift_samples
        if s < n:
            out[:, : n - s] = x[:, s:]
    return out

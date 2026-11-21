"""Detecção de batidas e downbeats: `beat_this` (Transformer SOTA) com fallback `librosa` + inferência de compasso."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..domain import BeatGrid

logger = logging.getLogger(__name__)


def _try_beat_this(audio_path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Usa `beat_this` (CPJKU, ISMIR 2024) se estiver instalado."""
    try:
        import torch
        from beat_this.inference import File2Beats
    except ImportError:
        return None

    try:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        tracker = File2Beats(checkpoint_path="final0", device=device, dbn=False)
        beats, downbeats = tracker(str(audio_path))
        beats_arr = np.asarray(beats, dtype=np.float64)
        db_arr = np.asarray(downbeats, dtype=np.float64)
        if len(beats_arr) >= 8:
            return beats_arr, db_arr
    except Exception as exc:  # pragma: no cover
        logger.warning("beat_this falhou (%s); usando fallback librosa.", exc)
    return None


def _infer_downbeat_phase(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    beats_per_bar: int = 4,
) -> tuple[int, ...]:
    """Infere qual fase (0..3) corresponde ao tempo 1 do compasso via acento grave + mudança harmônica."""
    import librosa

    n = len(beat_times)
    if n < beats_per_bar * 2:
        return tuple(range(0, n, beats_per_bar))

    hop = 512
    # 1. Energia de graves (< 200 Hz) em cada batida (kick forte no tempo 1)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_energy = np.mean(S[freqs <= 200.0, :], axis=0)

    # 2. Mudança harmônica (fluxo de croma: acordes trocam predominantemente no tempo 1!)
    chroma = librosa.feature.chroma_stft(S=S**2, sr=sr)
    ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    period = float(np.median(np.diff(beat_times)))
    edges = np.append(beat_times, beat_times[-1] + period)

    beat_low = np.zeros(n, dtype=np.float64)
    beat_chroma = np.zeros((12, n), dtype=np.float64)
    for i in range(n):
        sel = (ft >= edges[i]) & (ft < edges[i + 1])
        if not np.any(sel):
            idx = min(len(ft) - 1, int(np.searchsorted(ft, edges[i])))
            beat_low[i] = low_energy[idx]
            beat_chroma[:, i] = chroma[:, idx]
        else:
            # Ataque no primeiro terço da batida caracteriza kick no downbeat
            sel_idx = np.flatnonzero(sel)
            head = sel_idx[: max(1, len(sel_idx) // 2)]
            beat_low[i] = float(np.max(low_energy[head]))
            beat_chroma[:, i] = np.mean(chroma[:, sel_idx], axis=1)

    # Normaliza cada batida
    low_norm = beat_low / (np.mean(beat_low) + 1e-8)
    c_norms = np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8
    cn = beat_chroma / c_norms
    # Fluxo harmônico entrando na batida i: 1 - cos(c[i], c[i-1])
    harm_change = np.zeros(n, dtype=np.float64)
    harm_change[1:] = 1.0 - np.sum(cn[:, 1:] * cn[:, :-1], axis=0)
    harm_norm = harm_change / (np.mean(harm_change) + 1e-8)

    accent = 0.45 * low_norm + 0.55 * harm_norm
    phase_scores = [float(np.mean(accent[p::beats_per_bar])) for p in range(beats_per_bar)]
    best_phase = int(np.argmax(phase_scores))
    return tuple(range(best_phase, n, beats_per_bar))


def _map_downbeat_times(beat_times: np.ndarray, downbeat_times: np.ndarray) -> tuple[int, ...]:
    if len(downbeat_times) == 0:
        return ()
    indices: list[int] = []
    for dt in downbeat_times:
        idx = int(np.argmin(np.abs(beat_times - dt)))
        if abs(beat_times[idx] - dt) <= 0.12 and (not indices or idx != indices[-1]):
            indices.append(idx)
    return tuple(indices)


def kick_onset_envelope(y_mono: np.ndarray, sr: int, frame_seconds: float = 0.0029) -> tuple[np.ndarray, float]:
    """Envelope de ataque com resolução de ~3 ms, ênfase no kick (< 160 Hz) + médios (160 Hz–4 kHz).

    Fluxo positivo do log da energia por banda (filtros de fase zero, sem atraso de grupo).
    Retorna `(env, frame_dt)`; o quadro `m` está centrado em `(m + 0.5) * frame_dt` segundos.
    """
    from scipy import signal

    y = np.asarray(y_mono, dtype=np.float64).reshape(-1)
    hop = max(8, int(round(frame_seconds * sr)))
    n_frames = len(y) // hop
    if n_frames < 8:
        return np.zeros(max(n_frames, 1), dtype=np.float64), hop / float(sr)

    def _band_flux(x: np.ndarray) -> np.ndarray:
        energy = np.mean(x[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1)
        energy = np.convolve(energy, np.ones(3) / 3.0, mode="same")
        log_e = np.log1p(1e4 * energy / (float(energy.max()) + 1e-18))
        return np.maximum(0.0, np.diff(log_e, prepend=log_e[:1]))

    nyq = 0.5 * sr
    sos_low = signal.butter(4, min(160.0 / nyq, 0.45), btype="lowpass", output="sos")
    sos_mid = signal.butter(2, [160.0 / nyq, min(4000.0 / nyq, 0.45)], btype="bandpass", output="sos")
    env = _band_flux(signal.sosfiltfilt(sos_low, y)) + 0.3 * _band_flux(signal.sosfiltfilt(sos_mid, y))
    ref = float(np.percentile(env, 99.5))
    if ref > 0.0:
        env = np.clip(env / ref, 0.0, 1.5)
    return env, hop / float(sr)


def comb_phase_offset(
    env: np.ndarray,
    frame_dt: float,
    beat_times: np.ndarray,
    max_offset: float = 0.05,
    step: float = 0.0005,
) -> tuple[float, float]:
    """Deslocamento único (s) que melhor encaixa um pente de batidas nos ataques do envelope.

    Soma `env(t_b + delta)` sobre todas as batidas para cada `delta` em `[-max_offset, max_offset]`
    e devolve `(delta_ótimo, confiança)`. Confiança (0..1) = destaque do pico sobre o maior entre a
    mediana e o 2º melhor pico a mais de `separation` do ótimo: curvas bimodais (ex.: kick e caixa/808
    competindo) ficam com confiança baixa em vez de escolherem um lado ao acaso. É zerada quando o
    ótimo cai na borda da busca (fase provavelmente fora do alcance).
    """
    separation = 0.012
    bt = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if len(bt) == 0 or len(env) < 4:
        return 0.0, 0.0
    deltas = np.arange(-max_offset, max_offset + 0.5 * step, step)
    frame_t = (np.arange(len(env), dtype=np.float64) + 0.5) * frame_dt
    score = np.interp(bt[None, :] + deltas[:, None], frame_t, env, left=0.0, right=0.0).sum(axis=1)
    j = int(np.argmax(score))
    peak = float(score[j])
    if peak <= 1e-9 or j in (0, len(deltas) - 1):
        return 0.0, 0.0
    # Rival = maior OUTRO máximo local afastado do ótimo (o "ombro" do próprio pico não conta)
    rival = float(np.median(score))
    is_local_max = np.r_[False, (score[1:-1] >= score[:-2]) & (score[1:-1] > score[2:]), False]
    far_peaks = is_local_max & (np.abs(deltas - deltas[j]) > separation)
    if np.any(far_peaks):
        rival = max(rival, float(np.max(score[far_peaks])))
    confidence = max(0.0, min(1.0, (peak - rival) / peak))
    # Refinamento parabólico sub-passo
    y0, y1, y2 = float(score[j - 1]), peak, float(score[j + 1])
    den = y0 - 2.0 * y1 + y2
    frac = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    return float(deltas[j] + np.clip(frac, -0.5, 0.5) * step), confidence


def refine_beat_grid(
    y_mono: np.ndarray,
    sr: int,
    grid: BeatGrid,
    half_window: int = 12,
    max_offset: float = 0.05,
    min_confidence: float = 0.15,
) -> BeatGrid:
    """Prepara a grade para beatmatching: regularização robusta + ancoragem de fase nos kicks reais.

    1. `BeatGrid.regularized`: remove jitter de quantização (~11.6 ms no librosa) e outliers.
    2. Pente global no envelope de ataque: corrige o atraso sistemático do tracker (tipicamente
       10–35 ms e diferente em cada música, o que desalinharia os kicks de A e B na virada).
    """
    reg = grid.regularized(half_window=half_window)
    env, frame_dt = kick_onset_envelope(y_mono, sr)
    offset, confidence = comb_phase_offset(env, frame_dt, np.asarray(reg.times), max_offset=max_offset)
    if confidence < min_confidence:
        return reg
    return reg.shifted(offset)


def detect_beats_and_downbeats(
    y_mono: np.ndarray,
    sr: int,
    audio_path: str | Path | None = None,
    prefer_neural: bool = True,
    beats_per_bar: int = 4,
) -> BeatGrid:
    """Detecta grade de batidas e downbeats (usa `beat_this` se disponível, senão `librosa`)."""
    if prefer_neural and audio_path is not None:
        neural = _try_beat_this(audio_path)
        if neural is not None:
            beats_arr, db_arr = neural
            beats_arr = np.unique(np.round(beats_arr, 4))
            downbeats = _map_downbeat_times(beats_arr, db_arr)
            if not downbeats:
                downbeats = _infer_downbeat_phase(y_mono, sr, beats_arr, beats_per_bar=beats_per_bar)
            return BeatGrid(
                times=tuple(float(t) for t in beats_arr),
                downbeats=downbeats,
                beats_per_bar=beats_per_bar,
            )

    import librosa

    hop = 256 if sr <= 24000 else 512
    oenv = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=hop)
    tempo_est = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=oenv, sr=sr, hop_length=hop))[0])

    # Mantém estimativa inicial na faixa musical natural de DJ (72..175 BPM)
    while tempo_est < 72.0 and tempo_est > 1.0:
        tempo_est *= 2.0
    while tempo_est > 175.0:
        tempo_est *= 0.5

    _, frames = librosa.beat.beat_track(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop,
        start_bpm=tempo_est,
        tightness=350,
    )
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    times = np.unique(np.round(times, 4))
    if len(times) < 8:
        # Fallback regular se a música for puramente ambiente/sem transientes claros
        duration = len(y_mono) / float(sr)
        bpm = max(72.0, min(175.0, tempo_est if tempo_est > 1.0 else 120.0))
        count = max(8, int(duration * bpm / 60.0))
        return BeatGrid.regular(bpm=bpm, count=count, beats_per_bar=beats_per_bar)

    downbeats = _infer_downbeat_phase(y_mono, sr, times, beats_per_bar=beats_per_bar)
    return BeatGrid(
        times=tuple(float(t) for t in times),
        downbeats=downbeats,
        beats_per_bar=beats_per_bar,
    )

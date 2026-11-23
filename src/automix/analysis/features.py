"""Extração de características espectrais, tonalidade (Camelot), loudness e pipeline `analyze_track`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from ..domain import BeatGrid, BeatSpectralProfile, MusicalKey, TrackAnalysis
from ..dsp.crossover import split_3band
from ..dsp.mastering import measure_lufs, measure_true_peak_db
from ..dsp.stretch import ensure_stereo
from .beats import detect_beats_and_downbeats
from .stems import separate_stems
from .structure import (
    detect_all_drops,
    detect_events,
    find_cue_candidates,
    find_highlights,
    find_loop_candidates,
    segment_structure,
)

# Perfis tonais (Sha'ath + Krumhansl-Schmuckler + Temperley) para máxima robustez em EDM/Pop/MPB
_SHAATH_MAJ = np.array([6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4], dtype=np.float64)
_SHAATH_MIN = np.array([6.5, 2.7, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2], dtype=np.float64)

_KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

_TEMP_MAJ = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64)
_TEMP_MIN = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64)


def _norm_profile(p: np.ndarray) -> np.ndarray:
    z = p - np.mean(p)
    return z / (np.linalg.norm(z) + 1e-8)


_ENSEMBLE_MAJ = _norm_profile(
    0.45 * _norm_profile(_SHAATH_MAJ) + 0.35 * _norm_profile(_KS_MAJ) + 0.20 * _norm_profile(_TEMP_MAJ)
)
_ENSEMBLE_MIN = _norm_profile(
    0.45 * _norm_profile(_SHAATH_MIN) + 0.35 * _norm_profile(_KS_MIN) + 0.20 * _norm_profile(_TEMP_MIN)
)


def load_audio(path: str | Path, sr: int = 44100, duration: float | None = None) -> tuple[np.ndarray, int]:
    """Carrega qualquer formato de áudio (WAV/FLAC/MP3/M4A/OGG) como estéreo `(2, N)` float32 em `sr`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"arquivo de áudio não encontrado: {p}")

    # 1. Caminho rápido: Pedalboard AudioFile (C++ JUCE, lê MP3/WAV/FLAC/M4A/AIFF/OGG com resample integrado)
    try:
        import pedalboard.io as pbio

        with pbio.AudioFile(str(p)).resampled_to(sr) as f:
            n_frames = f.frames if duration is None else min(f.frames, int(round(duration * sr)))
            audio = f.read(n_frames)
        return ensure_stereo(audio), sr
    except Exception:
        pass

    # 2. Fallback: soundfile + soxr
    try:
        data, orig_sr = sf.read(str(p), dtype="float32", always_2d=True)
        audio = data.T  # (C, N)
        if duration is not None:
            audio = audio[:, : int(round(duration * orig_sr))]
        audio = ensure_stereo(audio)
        if orig_sr != sr:
            import soxr

            audio = np.stack([soxr.resample(audio[ch], orig_sr, sr) for ch in range(2)], axis=0).astype(np.float32)
        return audio, sr
    except Exception:
        pass

    # 3. Último fallback: librosa (via audioread/ffmpeg)
    import librosa

    y, _ = librosa.load(str(p), sr=sr, mono=False, duration=duration)
    return ensure_stereo(y), sr


def estimate_key_from_chroma(chroma: np.ndarray) -> tuple[MusicalKey, float]:
    """Estima a tonalidade musical (24 chaves) a partir de um cromagrama `(12, T)`."""
    c = np.asarray(chroma, dtype=np.float64)
    if c.ndim == 2:
        # Ponderação por energia para ignorar compassos silenciosos
        weights = np.sum(c, axis=0) + 1e-8
        vec = np.average(c, axis=1, weights=weights)
    else:
        vec = c

    vec_n = _norm_profile(vec)
    scores: list[tuple[float, MusicalKey]] = []
    for tonic in range(12):
        maj_p = np.roll(_ENSEMBLE_MAJ, tonic)
        min_p = np.roll(_ENSEMBLE_MIN, tonic)
        scores.append((float(np.dot(vec_n, maj_p)), MusicalKey(tonic, "major")))
        scores.append((float(np.dot(vec_n, min_p)), MusicalKey(tonic, "minor")))

    scores.sort(key=lambda item: item[0], reverse=True)
    best_score, best_key = scores[0]
    second_score = scores[1][0]
    # Confiança combina correlação absoluta + margem sobre a 2ª melhor hipótese
    margin = max(0.0, best_score - second_score)
    confidence = float(np.clip(0.55 * max(0.0, best_score) + 2.2 * margin, 0.0, 1.0))
    return best_key, confidence


def _estimate_vocal_envelope(stereo: np.ndarray, sr: int, vocal_stem: np.ndarray | None = None) -> np.ndarray:
    """Estima envelope de atividade vocal [0, 1] em taxa de frames (hop=512)."""
    hop = 512
    mono_total = 0.5 * (stereo[0] + stereo[1])

    def _frame_rms(x: np.ndarray) -> np.ndarray:
        n_frames = max(1, (len(x) - 1) // hop + 1)
        pad = n_frames * hop - len(x)
        xp = np.pad(x, (0, max(0, pad)))
        return np.sqrt(np.mean(xp.reshape(n_frames, hop) ** 2, axis=1))

    tot_rms = _frame_rms(mono_total) + 1e-6

    if vocal_stem is not None:
        v_mono = 0.5 * (vocal_stem[0] + vocal_stem[1])
        v_rms = _frame_rms(v_mono)
        ratio = v_rms / tot_rms
        # Combina presença absoluta e relativa do vocal
        abs_act = np.clip(v_rms / (float(np.percentile(v_rms, 90)) + 1e-6), 0.0, 1.0)
        return np.clip(0.6 * ratio * 1.8 + 0.4 * abs_act, 0.0, 1.0).astype(np.float32)

    # Estimador de engenharia de som sem stem neural:
    # Vocais ficam majoritariamente no canal Mid (L+R)/2, na faixa de formantes 320-3400 Hz,
    # e possuem maior concentração harmônica/central que instrumentos estéreo abertos (Side).
    mid_ch = mono_total.astype(np.float64)
    side_ch = (0.5 * (stereo[0] - stereo[1])).astype(np.float64)
    sos = signal.butter(3, [320.0 / (0.5 * sr), min(3400.0 / (0.5 * sr), 0.46)], btype="bandpass", output="sos")
    mid_v = signal.sosfilt(sos, mid_ch)
    side_v = signal.sosfilt(sos, side_ch)

    m_rms = _frame_rms(mid_v.astype(np.float32))
    s_rms = _frame_rms(side_v.astype(np.float32))
    center_focus = np.clip((m_rms - 0.5 * s_rms) / (m_rms + s_rms + 1e-6), 0.0, 1.0)
    band_share = np.clip(m_rms / tot_rms, 0.0, 1.0)
    raw = center_focus * band_share
    scale = float(np.percentile(raw, 95)) + 1e-6
    # Modulação moderada: se a faixa for puramente grave/silenciosa, atividade vocal fica próxima de 0
    return np.clip((raw / max(scale, 0.25)) * np.clip(band_share * 1.6, 0.0, 1.0), 0.0, 1.0).astype(np.float32)


def extract_beat_profile(
    stereo: np.ndarray,
    sr: int,
    grid: BeatGrid,
    vocal_stem: np.ndarray | None = None,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
) -> BeatSpectralProfile:
    """Extrai o perfil espectral completo sincronizado à grade de batidas."""
    import librosa

    x = ensure_stereo(stereo)
    mono = 0.5 * (x[0] + x[1])
    hop = 512

    # 3 bandas exatas via nosso divisor LR4 + All-Pass (garante coerência total com o motor de mix!)
    low_sig, mid_sig, high_sig = split_3band(mono, sr, low_hz=low_hz, high_hz=high_hz)

    # Características frame-a-frame
    rms_f = librosa.feature.rms(y=mono, hop_length=hop)[0]
    oenv_f = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    cent_f = librosa.feature.spectral_centroid(y=mono, sr=sr, hop_length=hop)[0]
    flat_f = librosa.feature.spectral_flatness(y=mono, hop_length=hop)[0]

    # HPSS para razão percussiva vs harmônica
    y_harm, y_perc = librosa.effects.hpss(mono, margin=(1.0, 1.5))
    rms_h = librosa.feature.rms(y=y_harm, hop_length=hop)[0]
    rms_p = librosa.feature.rms(y=y_perc, hop_length=hop)[0]
    perc_ratio_f = rms_p / (rms_h + rms_p + 1e-7)

    # Croma CQT (melhor resolução em graves/médios que STFT) sobre parte harmônica (evita ruído de bateria!)
    chroma_f = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop)
    mfcc_f = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13, hop_length=hop)
    vocal_f = _estimate_vocal_envelope(x, sr, vocal_stem=vocal_stem)

    m = min(
        len(rms_f), len(oenv_f), len(cent_f), len(flat_f), len(perc_ratio_f),
        chroma_f.shape[1], mfcc_f.shape[1], len(vocal_f),
    )
    ft = librosa.frames_to_time(np.arange(m), sr=sr, hop_length=hop)

    n_beats = len(grid)
    edges = list(grid.times) + [grid.times[-1] + grid.period]

    rms_b = np.zeros(n_beats, dtype=np.float32)
    low_db = np.zeros(n_beats, dtype=np.float32)
    mid_db = np.zeros(n_beats, dtype=np.float32)
    high_db = np.zeros(n_beats, dtype=np.float32)
    peak_b = np.zeros(n_beats, dtype=np.float32)
    cent_b = np.zeros(n_beats, dtype=np.float32)
    flat_b = np.zeros(n_beats, dtype=np.float32)
    perc_b = np.zeros(n_beats, dtype=np.float32)
    voc_b = np.zeros(n_beats, dtype=np.float32)
    chroma_b = np.zeros((12, n_beats), dtype=np.float32)
    mfcc_b = np.zeros((13, n_beats), dtype=np.float32)

    n_samp = len(mono)
    for i, (t0, t1) in enumerate(zip(edges, edges[1:])):
        # Energia exata por sub-banda em dBFS no intervalo da batida
        s0 = max(0, min(n_samp - 1, int(round(t0 * sr))))
        s1 = max(s0 + 1, min(n_samp, int(round(t1 * sr))))
        low_db[i] = float(20.0 * math.log10(float(np.sqrt(np.mean(low_sig[s0:s1] ** 2))) + 1e-5))
        mid_db[i] = float(20.0 * math.log10(float(np.sqrt(np.mean(mid_sig[s0:s1] ** 2))) + 1e-5))
        high_db[i] = float(20.0 * math.log10(float(np.sqrt(np.mean(high_sig[s0:s1] ** 2))) + 1e-5))

        sel = (ft >= t0) & (ft < t1)
        if not np.any(sel):
            idx = min(m - 1, int(np.searchsorted(ft, t0)))
            sel = np.zeros(m, dtype=bool)
            sel[idx] = True

        rms_b[i] = float(np.mean(rms_f[:m][sel]))
        peak_b[i] = float(np.max(oenv_f[:m][sel]))
        cent_b[i] = float(np.mean(cent_f[:m][sel]))
        flat_b[i] = float(np.mean(flat_f[:m][sel]))
        perc_b[i] = float(np.mean(perc_ratio_f[:m][sel]))
        voc_b[i] = float(np.mean(vocal_f[:m][sel]))
        chroma_b[:, i] = np.mean(chroma_f[:, :m][:, sel], axis=1)
        mfcc_b[:, i] = np.mean(mfcc_f[:, :m][:, sel], axis=1)

    return BeatSpectralProfile(
        rms=rms_b,
        low_db=low_db,
        mid_db=mid_db,
        high_db=high_db,
        peak=peak_b,
        centroid=cent_b,
        flatness=flat_b,
        percussive_ratio=perc_b,
        vocal_activity=voc_b,
        chroma=chroma_b,
        mfcc=mfcc_b,
    )


def compute_timbre_embedding(profile: BeatSpectralProfile) -> tuple[float, ...]:
    """Calcula assinatura timbral L2-normalizada de 28 dimensões para ordenação de setlist."""
    mfcc_mean = np.mean(profile.mfcc, axis=1)
    mfcc_std = np.std(profile.mfcc, axis=1)
    extra = np.array([
        float(np.mean(profile.percussive_ratio)) * 10.0,
        float(np.mean(profile.centroid)) / 1000.0,
    ], dtype=np.float64)
    vec = np.concatenate([mfcc_mean, mfcc_std, extra]).astype(np.float64)
    norm = float(np.linalg.norm(vec)) + 1e-8
    return tuple(float(v) for v in (vec / norm))


def analyze_track(
    path: str | Path,
    sr: int = 44100,
    duration: float | None = None,
    prefer_neural_beats: bool = True,
    use_stems: bool = False,
    stem_cache_dir: str | Path | None = ".automix-cache/stems",
) -> TrackAnalysis:
    """Executa o pipeline completo de análise musical (BPM, grade, Camelot, LUFS, estrutura, cues)."""
    p = Path(path)
    stereo, sr = load_audio(p, sr=sr, duration=duration)
    dur = stereo.shape[1] / float(sr)
    if dur < 4.0:
        raise ValueError(f"a faixa {p.name!r} é curta demais para análise ({dur:.1f}s, mínimo 4s)")

    mono = 0.5 * (stereo[0] + stereo[1])
    grid = detect_beats_and_downbeats(
        mono, sr, audio_path=p if duration is None else None, prefer_neural=prefer_neural_beats,
    )

    vocal_stem = None
    if use_stems:
        stems = separate_stems(stereo, sr=sr, cache_dir=stem_cache_dir)
        vocal_stem = stems.vocals

    profile = extract_beat_profile(stereo, sr, grid, vocal_stem=vocal_stem)
    key, key_conf = estimate_key_from_chroma(profile.chroma)
    lufs = measure_lufs(stereo, sr)
    true_peak = measure_true_peak_db(stereo, sr)

    hits, risers, drop = detect_events(profile)
    drops = detect_all_drops(profile, grid)
    if drop is None and drops:
        drop = drops[0]
    sections = segment_structure(profile, grid, drop_beat=drop, drops=drops)
    cue_in, cue_out = find_cue_candidates(profile, sections, grid)
    loop_cands = find_loop_candidates(profile, sections, grid)
    highlights = find_highlights(profile, sections, grid, drop_beat=drop, drops=drops)
    emb = compute_timbre_embedding(profile)

    return TrackAnalysis(
        file=str(p),
        grid=grid,
        duration=dur,
        key=key,
        key_confidence=key_conf,
        lufs=lufs,
        true_peak_db=true_peak,
        profile=profile,
        hits=hits,
        risers=risers,
        drop=drop,
        sections=sections,
        cue_in_candidates=cue_in,
        cue_out_candidates=cue_out,
        loop_candidates=loop_cands,
        highlights=highlights,
        embedding=emb,
    )

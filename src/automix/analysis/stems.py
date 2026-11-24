"""Separação neural de stems (`drums`, `bass`, `vocals`, `other`) com cache em disco.

Ordem automática de backends:
1. `demucs-mlx` (nativo Apple Silicon M4 — até ~30× mais rápido que tempo real!)
2. `demucs` (PyTorch HTDemucs em MPS/CPU)
3. Fallback DSP determinístico (LR4 Sub-Bass + HPSS Percussive + Mid-Side Formant Vocal),
   garantindo reconstrução aditiva exata (`drums + bass + vocals + other == audio`) mesmo sem GPU/pesos.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import signal

from ..dsp.stretch import ensure_stereo

logger = logging.getLogger(__name__)

StemBackend = Literal["auto", "demucs-mlx", "demucs", "dsp"]
ResolvedStemBackend = Literal["demucs-mlx", "demucs", "dsp"]

_MODEL_LOCK = threading.Lock()
_DEMUCS_MLX_SEP: Any = None
_DEMUCS_TORCH_MODELS: dict[str, Any] = {}


@dataclass(frozen=True)
class Stems:
    """Quatro stems estéreo `(2, N)` float32 perfeitamente sincronizados.

    `backend` diz quem separou: `dsp` não é uma separação de verdade (a "voz" é o canal central na faixa
    de formantes), então a análise de voz não a trata como stem.
    """

    drums: np.ndarray
    bass: np.ndarray
    vocals: np.ndarray
    other: np.ndarray
    backend: ResolvedStemBackend = "dsp"

    def mix(
        self,
        drums: float | np.ndarray = 1.0,
        bass: float | np.ndarray = 1.0,
        vocals: float | np.ndarray = 1.0,
        other: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Recombina stems com ganhos escalares ou curvas por amostra `(N,)`."""
        def _mul(x: np.ndarray, g: float | np.ndarray) -> np.ndarray:
            if np.isscalar(g):
                return x * np.float32(g)
            arr = np.asarray(g, dtype=np.float32)
            return x * arr[None, :]

        total = (
            _mul(self.drums, drums)
            + _mul(self.bass, bass)
            + _mul(self.vocals, vocals)
            + _mul(self.other, other)
        )
        return total.astype(np.float32)


def separate_stems_dsp(audio: np.ndarray, sr: int) -> Stems:
    """Separador DSP leve de reconstrução aditiva exata (fallback rápido e 100% offline).

    - `bass`: banda grave < 210 Hz via Linkwitz-Riley LR4 compensado em fase.
    - `drums`: componente percussivo (HPSS) acima de 210 Hz.
    - `vocals`: energia harmônica no canal central (Mid) na faixa de formantes vocais (280-3600 Hz).
    - `other`: resíduo exato (`audio - bass - drums - vocals`) garantindo soma unitária perfeita!
    """
    import librosa

    x = ensure_stereo(audio)
    x_f64 = x.astype(np.float64)
    # Linkwitz-Riley LR4 fase-zero: Butterworth 2ª ordem em ida-e-volta via sosfiltfilt (|B2|^2, fase 0)
    sos_lp = signal.butter(2, min(210.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    padlen_lp = 3 * (2 * sos_lp.shape[0] + 1)
    if x_f64.shape[1] > padlen_lp:
        bass = signal.sosfiltfilt(sos_lp, x_f64, axis=-1).astype(np.float32)
    else:
        bass = signal.sosfilt(sos_lp, x_f64, axis=-1).astype(np.float32)
    upper = (x - bass).astype(np.float32)

    # HPSS estéreo sobre a porção acima do sub-grave
    drums = np.empty_like(upper)
    harm = np.empty_like(upper)
    for ch in range(2):
        h_c, p_c = librosa.effects.hpss(upper[ch], margin=(1.2, 2.0))
        harm[ch] = h_c.astype(np.float32)
        drums[ch] = p_c.astype(np.float32)

    # Canal central (Mid) na região vocal (280..3600 Hz) com filtro fase-zero (sem deslocamento de fase)
    mid_f64 = 0.5 * (harm[0].astype(np.float64) + harm[1].astype(np.float64))
    sos_bp = signal.butter(
        3,
        [min(280.0 / (0.5 * sr), 0.4), min(3600.0 / (0.5 * sr), 0.46)],
        btype="bandpass",
        output="sos",
    )
    padlen = 3 * (2 * sos_bp.shape[0] + 1)
    if len(mid_f64) > padlen:
        voc_mono = signal.sosfiltfilt(sos_bp, mid_f64).astype(np.float32)
    else:
        voc_mono = signal.sosfilt(sos_bp, mid_f64).astype(np.float32)
    vocals = np.stack([voc_mono, voc_mono], axis=0)

    bass = bass.astype(np.float32)
    other = (x - bass - drums - vocals).astype(np.float32)
    return Stems(drums=drums, bass=bass, vocals=vocals, other=other)


def _get_demucs_mlx_separator() -> Any:  # pragma: no cover
    global _DEMUCS_MLX_SEP
    with _MODEL_LOCK:
        if _DEMUCS_MLX_SEP is None:
            from demucs_mlx import Separator  # type: ignore[import-not-found]

            _DEMUCS_MLX_SEP = Separator(model="htdemucs")
        return _DEMUCS_MLX_SEP


def _get_demucs_torch_model(device: str) -> Any:  # pragma: no cover
    with _MODEL_LOCK:
        model = _DEMUCS_TORCH_MODELS.get(device)
        if model is None:
            from demucs.pretrained import get_model  # type: ignore[import-not-found]

            model = get_model("htdemucs")
            model.to(device)
            _DEMUCS_TORCH_MODELS[device] = model
        return model


def _try_demucs_mlx(audio: np.ndarray, sr: int) -> Stems | None:
    if importlib.util.find_spec("demucs_mlx") is None:
        return None
    try:  # pragma: no cover
        sep = _get_demucs_mlx_separator()
        if hasattr(sep, "separate_array"):  # demucs-mlx antigo: reamostra sozinho
            _, stems_dict = sep.separate_array(audio, sr=sr)
        else:
            # demucs-mlx >= 1.6 só tem `separate_tensor`, que espera o áudio já na taxa do modelo (44,1 kHz)
            model_sr = int(sep.samplerate)
            x = np.ascontiguousarray(ensure_stereo(audio), dtype=np.float32)
            if sr != model_sr:
                x = signal.resample_poly(x, model_sr, sr, axis=1).astype(np.float32)
            _, stems_dict = sep.separate_tensor(x)
            n = audio.shape[-1]
            stems_dict = {
                k: (
                    signal.resample_poly(np.asarray(v, dtype=np.float32), sr, model_sr, axis=1)
                    if sr != model_sr
                    else np.asarray(v, dtype=np.float32)
                )[:, :n]
                for k, v in stems_dict.items()
            }
        return Stems(
            drums=ensure_stereo(stems_dict["drums"]),
            bass=ensure_stereo(stems_dict["bass"]),
            vocals=ensure_stereo(stems_dict["vocals"]),
            other=ensure_stereo(stems_dict["other"]),
            backend="demucs-mlx",
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("demucs-mlx falhou (%s); tentando fallback.", exc)
        return None


def _try_demucs_torch(audio: np.ndarray, sr: int) -> Stems | None:
    if importlib.util.find_spec("demucs") is None:
        return None
    try:  # pragma: no cover
        import torch
        from demucs.apply import apply_model  # type: ignore[import-not-found]

        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model = _get_demucs_torch_model(device)
        wav = torch.from_numpy(ensure_stereo(audio)).unsqueeze(0).to(device)
        with torch.no_grad():
            sources = apply_model(model, wav, split=True, progress=False)[0].cpu().numpy()
        names = list(model.sources)
        by_name = {name: ensure_stereo(sources[i]) for i, name in enumerate(names)}
        return Stems(
            drums=by_name["drums"],
            bass=by_name["bass"],
            vocals=by_name["vocals"],
            other=by_name["other"],
            backend="demucs",
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("demucs torch falhou (%s); usando separador DSP.", exc)
        return None


def _resolve_backend(backend: StemBackend) -> ResolvedStemBackend:
    """Resolve o backend efetivo disponível para evitar colisão de cache entre DSP e Demucs."""
    if backend == "dsp":
        return "dsp"
    has_mlx = importlib.util.find_spec("demucs_mlx") is not None
    has_torch = importlib.util.find_spec("demucs") is not None
    if backend == "demucs-mlx":
        return "demucs-mlx" if has_mlx else "dsp"
    if backend == "demucs":
        return "demucs" if has_torch else "dsp"
    if has_mlx:
        return "demucs-mlx"
    if has_torch:
        return "demucs"
    return "dsp"


def _audio_hash(audio: np.ndarray, sr: int, backend: str) -> str:
    h = hashlib.sha256()
    h.update(f"{sr}:{audio.shape}:{backend}".encode())
    # Amostra distribuída para hashing ultrarrápido sem cópia gigante
    flat = audio.ravel()
    step = max(1, len(flat) // 4096)
    h.update(flat[::step].tobytes())
    return h.hexdigest()[:16]


def _cache_file_for(cache_dir: str | Path, audio: np.ndarray, sr: int, backend: str) -> Path:
    key = _audio_hash(audio, sr, backend)
    return Path(cache_dir) / f"stems_{backend}_{key}.npz"


def _load_cached_stems(path: Path, backend: ResolvedStemBackend) -> Stems | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        return Stems(
            drums=data["drums"].copy(),
            bass=data["bass"].copy(),
            vocals=data["vocals"].copy(),
            other=data["other"].copy(),
            backend=backend,
        )


def separate_stems(
    audio: np.ndarray,
    sr: int = 44100,
    backend: StemBackend = "auto",
    cache_dir: str | Path | None = None,
) -> Stems:
    """Separa o áudio estéreo `(2, N)` em `{drums, bass, vocals, other}` com cache opcional."""
    x = ensure_stereo(audio)
    preferred = _resolve_backend(backend)

    if cache_dir is not None:
        cached = _load_cached_stems(_cache_file_for(cache_dir, x, sr, preferred), preferred)
        if cached is not None:
            return cached

    stems: Stems | None = None
    actual_backend: ResolvedStemBackend = "dsp"

    if backend in ("auto", "demucs-mlx"):
        stems = _try_demucs_mlx(x, sr)
        if stems is not None:
            actual_backend = "demucs-mlx"
    if stems is None and backend in ("auto", "demucs"):
        stems = _try_demucs_torch(x, sr)
        if stems is not None:
            actual_backend = "demucs"
    if stems is None:
        actual_backend = "dsp"
        if cache_dir is not None and preferred != "dsp":
            cached_dsp = _load_cached_stems(_cache_file_for(cache_dir, x, sr, "dsp"), "dsp")
            if cached_dsp is not None:
                return cached_dsp
        stems = separate_stems_dsp(x, sr)
    if stems.backend != actual_backend:
        stems = replace(stems, backend=actual_backend)

    if cache_dir is not None:
        cache_path = _cache_file_for(cache_dir, x, sr, actual_backend)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            drums=stems.drums,
            bass=stems.bass,
            vocals=stems.vocals,
            other=stems.other,
        )
    return stems

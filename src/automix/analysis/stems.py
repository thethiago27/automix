"""Separação neural de stems (`drums`, `bass`, `vocals`, `other`) com cache em disco.

Ordem automática de backends:
1. `demucs-mlx` (nativo Apple Silicon M4 — até ~30× mais rápido que tempo real!)
2. `demucs` (PyTorch HTDemucs em MPS/CPU)
3. Fallback DSP determinístico (LR4 Sub-Bass + HPSS Percussive + Mid-Side Formant Vocal),
   garantindo reconstrução aditiva exata (`drums + bass + vocals + other == audio`) mesmo sem GPU/pesos.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import signal

from ..dsp.crossover import split_3band
from ..dsp.stretch import ensure_stereo

logger = logging.getLogger(__name__)

StemBackend = Literal["auto", "demucs-mlx", "demucs", "dsp"]


@dataclass(frozen=True)
class Stems:
    """Quatro stems estéreo `(2, N)` float32 perfeitamente sincronizados."""

    drums: np.ndarray
    bass: np.ndarray
    vocals: np.ndarray
    other: np.ndarray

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
    low, mid, high = split_3band(x, sr, low_hz=210.0, high_hz=3600.0)
    upper = mid + high

    # HPSS estéreo sobre a porção acima do sub-grave
    drums = np.empty_like(upper)
    harm = np.empty_like(upper)
    for ch in range(2):
        h_c, p_c = librosa.effects.hpss(upper[ch], margin=(1.2, 2.0))
        harm[ch] = h_c.astype(np.float32)
        drums[ch] = p_c.astype(np.float32)

    # Canal central (Mid) na região vocal (280..3600 Hz)
    mid_ch = 0.5 * (harm[0] + harm[1])
    sos_bp = signal.butter(
        3,
        [min(280.0 / (0.5 * sr), 0.4), min(3600.0 / (0.5 * sr), 0.46)],
        btype="bandpass",
        output="sos",
    )
    voc_mono = signal.sosfilt(sos_bp, mid_ch.astype(np.float64)).astype(np.float32)
    vocals = np.stack([voc_mono, voc_mono], axis=0)

    bass = low
    other = (x - bass - drums - vocals).astype(np.float32)
    return Stems(drums=drums, bass=bass, vocals=vocals, other=other)


def _try_demucs_mlx(audio: np.ndarray, sr: int) -> Stems | None:
    try:
        from demucs_mlx import Separator  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:  # pragma: no cover
        sep = Separator(model="htdemucs")
        _, stems_dict = sep.separate_array(audio, sr=sr)
        return Stems(
            drums=ensure_stereo(stems_dict["drums"]),
            bass=ensure_stereo(stems_dict["bass"]),
            vocals=ensure_stereo(stems_dict["vocals"]),
            other=ensure_stereo(stems_dict["other"]),
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("demucs-mlx falhou (%s); tentando fallback.", exc)
        return None


def _try_demucs_torch(audio: np.ndarray, sr: int) -> Stems | None:
    try:
        import torch
        from demucs.apply import apply_model  # type: ignore[import-not-found]
        from demucs.pretrained import get_model  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:  # pragma: no cover
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model = get_model("htdemucs")
        model.to(device)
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
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("demucs torch falhou (%s); usando separador DSP.", exc)
        return None


def _audio_hash(audio: np.ndarray, sr: int, backend: str) -> str:
    h = hashlib.sha256()
    h.update(f"{sr}:{audio.shape}:{backend}".encode())
    # Amostra distribuída para hashing ultrarrápido sem cópia gigante
    flat = audio.ravel()
    step = max(1, len(flat) // 4096)
    h.update(flat[::step].tobytes())
    return h.hexdigest()[:16]


def separate_stems(
    audio: np.ndarray,
    sr: int = 44100,
    backend: StemBackend = "auto",
    cache_dir: str | Path | None = None,
) -> Stems:
    """Separa o áudio estéreo `(2, N)` em `{drums, bass, vocals, other}` com cache opcional."""
    x = ensure_stereo(audio)

    cache_path: Path | None = None
    if cache_dir is not None:
        key = _audio_hash(x, sr, backend)
        cache_path = Path(cache_dir) / f"stems_{key}.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            return Stems(
                drums=data["drums"],
                bass=data["bass"],
                vocals=data["vocals"],
                other=data["other"],
            )

    stems: Stems | None = None
    if backend in ("auto", "demucs-mlx"):
        stems = _try_demucs_mlx(x, sr)
    if stems is None and backend in ("auto", "demucs"):
        stems = _try_demucs_torch(x, sr)
    if stems is None:
        stems = separate_stems_dsp(x, sr)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            drums=stems.drums,
            bass=stems.bass,
            vocals=stems.vocals,
            other=stems.other,
        )
    return stems

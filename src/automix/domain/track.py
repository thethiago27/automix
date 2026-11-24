"""Modelos de domínio para análise espectral, estrutural e harmônica de faixas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .beatgrid import BeatGrid
from .harmony import MusicalKey

SectionLabel = Literal["intro", "verse", "buildup", "drop", "breakdown", "outro"]
LoopCandidateKind = Literal["instrumental_groove", "vocal_hook", "buildup_groove"]


@dataclass(frozen=True)
class LoopCandidate:
    """Trecho candidato para loop DJ (groove instrumental limpo, gancho vocal ou build-up)."""

    start_beat: int
    length_beats: int
    kind: LoopCandidateKind
    score: float
    vocal_mean: float
    energy: float

    def __post_init__(self) -> None:
        if self.length_beats <= 0:
            raise ValueError("length_beats do candidato de loop precisa ser positivo")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_beat": int(self.start_beat),
            "length_beats": int(self.length_beats),
            "kind": self.kind,
            "score": round(float(self.score), 4),
            "vocal_mean": round(float(self.vocal_mean), 4),
            "energy": round(float(self.energy), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoopCandidate:
        return cls(
            start_beat=int(data["start_beat"]),
            length_beats=int(data["length_beats"]),
            kind=data.get("kind", "instrumental_groove"),
            score=float(data.get("score", 0.5)),
            vocal_mean=float(data.get("vocal_mean", 0.0)),
            energy=float(data.get("energy", 0.5)),
        )


@dataclass(frozen=True)
class HighlightSegment:
    """Melhor trecho tocável da música (ex.: buildup + drop principal, clímax ou refrão)."""

    start_beat: int
    end_beat: int
    label: str
    score: float
    energy: float

    def __post_init__(self) -> None:
        if self.end_beat <= self.start_beat:
            raise ValueError("end_beat do highlight precisa ser maior que start_beat")

    @property
    def beats(self) -> int:
        return self.end_beat - self.start_beat

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_beat": int(self.start_beat),
            "end_beat": int(self.end_beat),
            "label": self.label,
            "score": round(float(self.score), 4),
            "energy": round(float(self.energy), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HighlightSegment:
        return cls(
            start_beat=int(data["start_beat"]),
            end_beat=int(data["end_beat"]),
            label=str(data.get("label", "highlight")),
            score=float(data.get("score", 0.5)),
            energy=float(data.get("energy", 0.5)),
        )


@dataclass(frozen=True)
class Section:
    """Segmento estrutural de uma faixa indexado em batidas."""

    start_beat: int
    end_beat: int
    label: SectionLabel
    energy: float  # energia média normalizada em [0, 1]

    def __post_init__(self) -> None:
        if self.end_beat <= self.start_beat:
            raise ValueError("end_beat precisa ser maior que start_beat")

    @property
    def beats(self) -> int:
        return self.end_beat - self.start_beat

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_beat": self.start_beat,
            "end_beat": self.end_beat,
            "label": self.label,
            "energy": round(self.energy, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Section:
        return cls(
            start_beat=int(data["start_beat"]),
            end_beat=int(data["end_beat"]),
            label=data["label"],
            energy=float(data["energy"]),
        )


@dataclass(frozen=True)
class KeySegment:
    """Segmento tonal (modulação) indexado em batidas."""

    start_beat: int
    end_beat: int
    key: MusicalKey

    def __post_init__(self) -> None:
        if self.end_beat <= self.start_beat:
            raise ValueError("end_beat do KeySegment precisa ser maior que start_beat")

    @property
    def beats(self) -> int:
        return self.end_beat - self.start_beat

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_beat": int(self.start_beat),
            "end_beat": int(self.end_beat),
            "key": self.key.camelot,
            "key_name": self.key.name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KeySegment:
        raw_key = data.get("key") or data.get("key_name")
        if raw_key is None:
            raise ValueError("KeySegment requer 'key' ou 'key_name'")
        return cls(
            start_beat=int(data["start_beat"]),
            end_beat=int(data["end_beat"]),
            key=MusicalKey.parse(str(raw_key)),
        )


@dataclass(frozen=True)
class BeatSpectralProfile:
    """Vetor espectral e rítmico por batida (desacoplado de I/O, 100% testável).

    Todos os arrays 1D têm comprimento N (número de batidas);
    `chroma` tem forma (12, N) e `mfcc` tem forma (13, N).
    """

    rms: np.ndarray               # energia RMS linear em cada batida
    low_db: np.ndarray            # sub/graves 20-250 Hz (dB relativo)
    mid_db: np.ndarray            # médios 250-2500 Hz (dB relativo)
    high_db: np.ndarray           # agudos 2500-20000 Hz (dB relativo)
    peak: np.ndarray              # pico de ataque (onset strength)
    centroid: np.ndarray          # brilho (centroide espectral em Hz)
    flatness: np.ndarray          # ruidosidade espectral [0, 1] (alta em risers/white noise)
    percussive_ratio: np.ndarray  # razão energia percussiva / total [0, 1]
    vocal_activity: np.ndarray    # probabilidade/energia vocal [0, 1]
    chroma: np.ndarray            # (12, N) cromagrama CQT normalizado
    mfcc: np.ndarray              # (13, N) MFCCs de timbre por batida

    def __post_init__(self) -> None:
        n = len(self.rms)
        for name in ("low_db", "mid_db", "high_db", "peak", "centroid", "flatness",
                     "percussive_ratio", "vocal_activity"):
            arr = getattr(self, name)
            if len(arr) != n:
                raise ValueError(f"array {name!r} tem tamanho {len(arr)}, esperado {n}")
        if self.chroma.shape != (12, n):
            raise ValueError(f"chroma tem forma {self.chroma.shape}, esperado (12, {n})")
        if self.mfcc.shape[1] != n:
            raise ValueError(f"mfcc tem forma {self.mfcc.shape}, esperado (K, {n})")

    def __len__(self) -> int:
        return len(self.rms)

    def energy_normalized(self) -> np.ndarray:
        """Energia RMS normalizada em [0, 1] usando percentil 95 para robustez a picos."""
        scale = float(np.percentile(self.rms, 95)) if len(self.rms) else 1.0
        if scale <= 1e-8:
            return np.zeros_like(self.rms)
        return np.clip(self.rms / scale, 0.0, 1.0)

    def band_linear_power(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Potência linear por banda `(low, mid, high)` convertida de dBFS (`10**(db/10)`)."""
        def _pow(db: np.ndarray) -> np.ndarray:
            amp = 10.0 ** (np.clip(db, -65.0, 0.0) / 20.0)
            return (amp * amp).astype(np.float32)

        return _pow(self.low_db), _pow(self.mid_db), _pow(self.high_db)

    def integrated_power_ref(self) -> float:
        """Potência linear média integrada em toda a faixa para normalização que preserva contraste entre seções."""
        if not len(self.rms):
            return 1.0
        low_p, mid_p, high_p = self.band_linear_power()
        total_p = low_p + mid_p + high_p
        active = total_p[total_p > 1e-8]
        ref = float(np.mean(active)) if len(active) else float(np.mean(total_p))
        return max(1e-7, ref)

    def slice_beats(self, start: int, end: int) -> BeatSpectralProfile:
        """Recorta o perfil entre [start, end) com padding por borda se exceder limites."""
        n = len(self)
        idx = np.clip(np.arange(start, end), 0, n - 1)
        return BeatSpectralProfile(
            rms=self.rms[idx],
            low_db=self.low_db[idx],
            mid_db=self.mid_db[idx],
            high_db=self.high_db[idx],
            peak=self.peak[idx],
            centroid=self.centroid[idx],
            flatness=self.flatness[idx],
            percussive_ratio=self.percussive_ratio[idx],
            vocal_activity=self.vocal_activity[idx],
            chroma=self.chroma[:, idx],
            mfcc=self.mfcc[:, idx],
        )

    def to_feature_matrix(
        self,
        *,
        rms_ref: float | None = None,
        peak_ref: float | None = None,
    ) -> np.ndarray:
        """Retorna matriz (N, D) normalizada de características por batida para ML.

        Quando `rms_ref` / `peak_ref` são fornecidos (ex.: percentil 95 da faixa inteira), preserva o
        contraste de energia entre seções (outro calmo vs drop) em janelas recortadas.
        """
        n = len(self)
        if rms_ref is not None and rms_ref > 1e-8:
            e_norm = np.clip(self.rms / float(rms_ref), 0.0, 1.0)
        else:
            e_norm = self.energy_normalized()
        low_n = np.clip((self.low_db + 60.0) / 60.0, 0.0, 1.0)
        mid_n = np.clip((self.mid_db + 60.0) / 60.0, 0.0, 1.0)
        high_n = np.clip((self.high_db + 60.0) / 60.0, 0.0, 1.0)
        if peak_ref is not None and peak_ref > 1e-8:
            peak_scale = float(peak_ref)
        else:
            peak_scale = float(np.percentile(self.peak, 95)) + 1e-8
        peak_n = np.clip(self.peak / peak_scale, 0.0, 1.0)
        cent_n = np.clip(self.centroid / 8000.0, 0.0, 1.0)

        scalar_feats = np.stack([
            e_norm,
            low_n,
            mid_n,
            high_n,
            peak_n,
            cent_n,
            np.clip(self.flatness, 0.0, 1.0),
            np.clip(self.percussive_ratio, 0.0, 1.0),
            np.clip(self.vocal_activity, 0.0, 1.0),
        ], axis=1)  # (N, 9)

        chroma_t = self.chroma.T  # (N, 12)
        c_norm = np.linalg.norm(chroma_t, axis=1, keepdims=True) + 1e-8
        chroma_t = chroma_t / c_norm

        assert scalar_feats.shape == (n, 9)
        return np.concatenate([scalar_feats, chroma_t], axis=1).astype(np.float32)  # (N, 21)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rms": [round(float(x), 5) for x in self.rms],
            "low_db": [round(float(x), 2) for x in self.low_db],
            "mid_db": [round(float(x), 2) for x in self.mid_db],
            "high_db": [round(float(x), 2) for x in self.high_db],
            "peak": [round(float(x), 4) for x in self.peak],
            "centroid": [round(float(x), 1) for x in self.centroid],
            "flatness": [round(float(x), 4) for x in self.flatness],
            "percussive_ratio": [round(float(x), 4) for x in self.percussive_ratio],
            "vocal_activity": [round(float(x), 4) for x in self.vocal_activity],
            "chroma": [[round(float(v), 4) for v in row] for row in self.chroma],
            "mfcc": [[round(float(v), 3) for v in row] for row in self.mfcc],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeatSpectralProfile:
        return cls(
            rms=np.asarray(data["rms"], dtype=np.float32),
            low_db=np.asarray(data["low_db"], dtype=np.float32),
            mid_db=np.asarray(data["mid_db"], dtype=np.float32),
            high_db=np.asarray(data["high_db"], dtype=np.float32),
            peak=np.asarray(data["peak"], dtype=np.float32),
            centroid=np.asarray(data["centroid"], dtype=np.float32),
            flatness=np.asarray(data["flatness"], dtype=np.float32),
            percussive_ratio=np.asarray(data["percussive_ratio"], dtype=np.float32),
            vocal_activity=np.asarray(data["vocal_activity"], dtype=np.float32),
            chroma=np.asarray(data["chroma"], dtype=np.float32),
            mfcc=np.asarray(data["mfcc"], dtype=np.float32),
        )


def _window_mean(arr: np.ndarray, start_beat: int, end_beat: int) -> float | None:
    """Média de `arr[start:end)` recortada aos limites; janela vazia usa a batida mais próxima."""
    n = len(arr)
    if n == 0:
        return None
    lo = max(0, min(n - 1, int(start_beat)))
    hi = max(lo + 1, min(n, int(end_beat)))
    vals = arr[lo:hi]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else None


def transition_bass_overlap(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    beats: int,
) -> float | None:
    """Baixo dos dois decks ao mesmo tempo na virada, batida a batida (0 = nunca, 1 = sempre cheio).

    A batida `k` da transição toca `a[cue_out_a - beats + k]` junto com `b[cue_in_b + k]`; batidas fora
    de alguma das faixas ficam de fora. None sem presença de baixo da Apple nas duas faixas.
    """
    if not (a.has_instrument_activity and b.has_instrument_activity) or beats <= 0:
        return None
    ks = np.arange(int(beats))
    ia = int(cue_out_a) - int(beats) + ks
    ib = int(cue_in_b) + ks
    ok = (ia >= 0) & (ia < len(a.bass_activity)) & (ib >= 0) & (ib < len(b.bass_activity))
    if not np.any(ok):
        return None
    bass_a = np.asarray(a.bass_activity, dtype=np.float64)
    bass_b = np.asarray(b.bass_activity, dtype=np.float64)
    return float(np.mean(bass_a[ia[ok]] * bass_b[ib[ok]]))


@dataclass(frozen=True)
class TrackAnalysis:
    """Análise completa de uma música, tudo indexado pela grade de batidas."""

    file: str
    grid: BeatGrid
    duration: float
    key: MusicalKey
    key_confidence: float
    lufs: float
    true_peak_db: float
    profile: BeatSpectralProfile
    hits: tuple[int, ...] = ()
    risers: tuple[tuple[int, int], ...] = ()
    drop: int | None = None
    sections: tuple[Section, ...] = ()
    cue_in_candidates: tuple[int, ...] = ()
    cue_out_candidates: tuple[int, ...] = ()
    loop_candidates: tuple[LoopCandidate, ...] = ()
    highlights: tuple[HighlightSegment, ...] = ()
    embedding: tuple[float, ...] = field(default_factory=tuple)
    analysis_backend: str = "librosa"
    key_segments: tuple[KeySegment, ...] = ()
    phrase_boundaries: tuple[int, ...] = ()
    pace_by_beat: tuple[float, ...] = ()
    drum_activity: tuple[float, ...] = ()
    bass_activity: tuple[float, ...] = ()
    other_activity: tuple[float, ...] = ()
    loudness_short_term: tuple[float, ...] = ()

    @property
    def bpm(self) -> float:
        return self.grid.bpm

    @property
    def mean_energy(self) -> float:
        """Índice de energia percebida [0, 1] combinando RMS absoluto, loudness (LUFS) e drive percussivo."""
        if not len(self.profile):
            return 0.0
        rms_raw = float(np.mean(self.profile.rms))
        # Compressão monotônica suave para preservar ordenação mesmo em sinais intensos
        rms_e = rms_raw / (rms_raw + 0.35)
        lufs_e = float(np.clip((self.lufs + 24.0) / 18.0, 0.0, 1.0))
        perc_e = float(np.mean(self.profile.percussive_ratio))
        return 0.45 * rms_e + 0.35 * lufs_e + 0.20 * perc_e

    @property
    def vocal_density(self) -> float:
        v = self.profile.vocal_activity
        return float(np.mean(v)) if len(v) else 0.0

    @property
    def mean_pace(self) -> float | None:
        """Ritmo/intensidade percebida média (pace) em batidas, ou None se não disponível."""
        if not self.pace_by_beat:
            return None
        vals = [float(v) for v in self.pace_by_beat if math.isfinite(float(v))]
        return float(sum(vals) / len(vals)) if vals else None

    @property
    def has_modulation(self) -> bool:
        """True quando a Apple achou mais de uma tonalidade ao longo da faixa (`key_segments`)."""
        return len({seg.key for seg in self.key_segments}) > 1

    def key_at_range(self, start_beat: int, end_beat: int) -> MusicalKey:
        """Retorna a tonalidade dominante em `[start_beat, end_beat)` usando `key_segments` (fallback: `self.key`)."""
        if not self.key_segments:
            return self.key
        lo = int(start_beat)
        hi = max(lo + 1, int(end_beat))
        weights: dict[MusicalKey, int] = {}
        for seg in self.key_segments:
            overlap = min(hi, seg.end_beat) - max(lo, seg.start_beat)
            if overlap > 0:
                weights[seg.key] = weights.get(seg.key, 0) + overlap
        if not weights:
            return self.key
        return max(weights.items(), key=lambda kv: kv[1])[0]

    def local_lufs_at_range(self, start_beat: int, end_beat: int) -> float:
        """Retorna o loudness médio em LUFS em `[start_beat, end_beat)` usando `loudness_short_term`."""
        n = len(self.loudness_short_term)
        if n == 0:
            return float(self.lufs)
        raw_lo = int(start_beat)
        raw_hi = int(end_beat)
        if raw_hi <= raw_lo:
            if 0 <= raw_lo < n and math.isfinite(float(self.loudness_short_term[raw_lo])):
                return float(self.loudness_short_term[raw_lo])
            return float(self.lufs)
        lo = max(0, min(n, raw_lo))
        hi = max(lo, min(n, raw_hi))
        if hi <= lo:
            return float(self.lufs)
        vals = [float(v) for v in self.loudness_short_term[lo:hi] if math.isfinite(float(v))]
        return float(sum(vals) / len(vals)) if vals else float(self.lufs)

    def pace_intensity_by_beat(self) -> np.ndarray | None:
        """`pace` normalizado pela taxa de compassos: 0..1 e comparável entre faixas de BPM diferentes.

        O `PaceResult` da Apple vem em eventos/min quantizados em frações do andamento (medido em
        2026-11-23 em 10 faixas: BPM/24 … BPM/4); o teto observado é um evento por compasso. Ex.:
        "I Know The End" fica em ~0,33 quase a música toda e sobe para 1,0 só no clímax final.
        """
        if not self.pace_by_beat or self.bpm <= 0:
            return None
        bar_rate = self.bpm / max(1, self.grid.beats_per_bar)
        arr = np.asarray(self.pace_by_beat, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return np.clip(arr / bar_rate, 0.0, 1.0)

    @property
    def mean_pace_intensity(self) -> float | None:
        arr = self.pace_intensity_by_beat()
        return float(np.mean(arr)) if arr is not None and len(arr) else None

    def pace_intensity_at_range(self, start_beat: int, end_beat: int) -> float | None:
        """Intensidade rítmica média (0..1) em `[start_beat, end_beat)`, ou None sem `pace`."""
        arr = self.pace_intensity_by_beat()
        if arr is None:
            return None
        return _window_mean(arr, start_beat, end_beat)

    @property
    def has_instrument_activity(self) -> bool:
        """True quando há presença por batida de bateria e baixo (Apple MusicUnderstanding)."""
        n = len(self.profile)
        return n > 0 and len(self.drum_activity) == n and len(self.bass_activity) == n

    def instrument_mean(self, instrument: str, start_beat: int, end_beat: int) -> float | None:
        """Presença média (0..1) de `vocal`/`drum`/`bass`/`other` em `[start_beat, end_beat)`.

        `vocal` sempre existe (stems, Apple ou heurística); os demais só com Apple, senão None.
        """
        series: Any
        if instrument == "vocal":
            series = self.profile.vocal_activity
        elif instrument == "drum":
            series = self.drum_activity
        elif instrument == "bass":
            series = self.bass_activity
        elif instrument == "other":
            series = self.other_activity
        else:
            raise ValueError(f"instrumento desconhecido: {instrument!r}")
        if len(series) != len(self.profile) or not len(series):
            return None
        return _window_mean(np.asarray(series, dtype=np.float64), start_beat, end_beat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "bpm": round(self.grid.bpm, 3),
            "duration": round(self.duration, 3),
            "key": self.key.camelot,
            "key_name": self.key.name,
            "key_confidence": round(self.key_confidence, 4),
            "lufs": round(self.lufs, 2),
            "true_peak_db": round(self.true_peak_db, 2),
            "beats_per_bar": self.grid.beats_per_bar,
            "beats": [round(t, 4) for t in self.grid.times],
            "downbeats": list(self.grid.downbeats),
            "drop": self.drop,
            "hits": list(self.hits),
            "risers": [list(r) for r in self.risers],
            "sections": [s.to_dict() for s in self.sections],
            "cue_in_candidates": list(self.cue_in_candidates),
            "cue_out_candidates": list(self.cue_out_candidates),
            "loop_candidates": [lc.to_dict() for lc in self.loop_candidates],
            "highlights": [hl.to_dict() for hl in self.highlights],
            "embedding": [round(float(x), 5) for x in self.embedding],
            "analysis_backend": self.analysis_backend,
            "key_segments": [ks.to_dict() for ks in self.key_segments],
            "phrase_boundaries": list(self.phrase_boundaries),
            "pace_by_beat": [round(float(x), 3) for x in self.pace_by_beat],
            "drum_activity": [round(float(x), 4) for x in self.drum_activity],
            "bass_activity": [round(float(x), 4) for x in self.bass_activity],
            "other_activity": [round(float(x), 4) for x in self.other_activity],
            "loudness_short_term": [round(float(x), 2) for x in self.loudness_short_term],
            "profile": self.profile.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackAnalysis:
        grid = BeatGrid(
            times=tuple(float(t) for t in data["beats"]),
            downbeats=tuple(int(d) for d in data.get("downbeats", ())),
            beats_per_bar=int(data.get("beats_per_bar", 4)),
        )
        return cls(
            file=str(data["file"]),
            grid=grid,
            duration=float(data["duration"]),
            key=MusicalKey.parse(str(data["key"])),
            key_confidence=float(data.get("key_confidence", 0.5)),
            lufs=float(data.get("lufs", -14.0)),
            true_peak_db=float(data.get("true_peak_db", -1.0)),
            profile=BeatSpectralProfile.from_dict(data["profile"]),
            hits=tuple(int(h) for h in data.get("hits", ())),
            risers=tuple((int(a), int(b)) for a, b in data.get("risers", ())),
            drop=data.get("drop"),
            sections=tuple(Section.from_dict(s) for s in data.get("sections", ())),
            cue_in_candidates=tuple(int(c) for c in data.get("cue_in_candidates", ())),
            cue_out_candidates=tuple(int(c) for c in data.get("cue_out_candidates", ())),
            loop_candidates=tuple(LoopCandidate.from_dict(lc) for lc in data.get("loop_candidates", ())),
            highlights=tuple(HighlightSegment.from_dict(hl) for hl in data.get("highlights", ())),
            embedding=tuple(float(x) for x in data.get("embedding", ())),
            analysis_backend=str(data.get("analysis_backend", "librosa")),
            key_segments=tuple(KeySegment.from_dict(ks) for ks in data.get("key_segments", ())),
            phrase_boundaries=tuple(int(b) for b in data.get("phrase_boundaries", ())),
            pace_by_beat=tuple(float(x) for x in data.get("pace_by_beat", ())),
            drum_activity=tuple(float(x) for x in data.get("drum_activity", ())),
            bass_activity=tuple(float(x) for x in data.get("bass_activity", ())),
            other_activity=tuple(float(x) for x in data.get("other_activity", ())),
            loudness_short_term=tuple(float(x) for x in data.get("loudness_short_term", ())),
        )

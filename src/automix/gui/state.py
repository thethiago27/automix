"""Estado central, gerenciador de jobs assíncronos, cache de waveforms RGB e gerador de set demo."""

from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis import load_audio
from ..domain import MixPlan, TrackAnalysis
from ..dsp.crossover import split_3band
from ..dsp.mastering import normalize_loudness, true_peak_limiter
from ..ml import load_reviewed_transitions
from ..render import save_audio
from .messages import job_failure

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "Na fila..."
    logs: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "message": self.message,
            "logs": list(self.logs[-60:]),
            "extra": dict(self.extra),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class JobManager:
    """Executa tarefas pesadas de DSP/ML em background sem travar a interface."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}

    def submit(self, kind: str, fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def _runner() -> None:
            with self._lock:
                job.status = "running"
                job.progress = 0.02
            try:
                res = fn(job)
                with self._lock:
                    job.result = res
                    job.progress = 1.0
                    job.status = "done"
                    job.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    job.error = job_failure(kind, exc)
                    job.status = "error"
                    job.message = job.error
                    job.logs.append(f"ERRO: {type(exc).__name__}: {exc}")
                    job.finished_at = time.time()

        t = threading.Thread(target=_runner, name=f"automix-job-{kind}-{job.id}", daemon=True)
        t.start()
        return job

    def update(
        self,
        job: Job,
        *,
        progress: float | None = None,
        message: str | None = None,
        log: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if progress is not None:
                job.progress = max(0.0, min(1.0, float(progress)))
            if message is not None:
                job.message = message
            if log is not None:
                job.logs.append(log)
            if extra is not None:
                job.extra.update(extra)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]
            return [j.to_dict() for j in items]


@dataclass
class TrackRecord:
    track_id: str
    path: Path
    analysis: TrackAnalysis
    analysis_json: Path | None = None
    waveform: dict[str, list[float]] | None = None

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def filename(self) -> str:
        return self.path.name

    def summary_dict(self) -> dict[str, Any]:
        a = self.analysis
        return {
            "track_id": self.track_id,
            "name": self.name,
            "filename": self.filename,
            "path": str(self.path),
            "bpm": round(a.bpm, 2),
            "duration": round(a.duration, 3),
            "key": a.key.camelot,
            "key_name": a.key.name,
            "key_short": a.key.short_name,
            "key_confidence": round(a.key_confidence, 3),
            "lufs": round(a.lufs, 2),
            "true_peak_db": round(a.true_peak_db, 2),
            "mean_energy": round(a.mean_energy, 3),
            "vocal_density": round(a.vocal_density, 3),
            "beats_count": len(a.grid),
            "downbeats_count": len(a.grid.downbeats),
            "drop": a.drop,
            "sections": [s.to_dict() for s in a.sections],
            "cue_in_candidates": list(a.cue_in_candidates[:5]),
            "cue_out_candidates": list(a.cue_out_candidates[:5]),
            "risers": [list(r) for r in a.risers],
            "hits": list(a.hits[:24]),
            "has_waveform": self.waveform is not None,
        }


def compute_rgb_waveform(audio_path: Path, n_bins: int = 420) -> dict[str, list[float]]:
    """Calcula picos de waveform RGB 3-bandas (Low/Mid/High via LR4) para visualização estilo CDJ/Rekordbox."""
    audio, sr = load_audio(audio_path, sr=22050)
    mono = 0.5 * (audio[0] + audio[1])
    stereo_mono = np.stack([mono, mono], axis=0)

    low, mid, high = split_3band(stereo_mono, sr=sr, low_hz=250.0, high_hz=2500.0)
    n = mono.shape[0]
    bins = max(32, min(n_bins, n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)

    amp = np.zeros(bins, dtype=np.float32)
    b_low = np.zeros(bins, dtype=np.float32)
    b_mid = np.zeros(bins, dtype=np.float32)
    b_high = np.zeros(bins, dtype=np.float32)

    m_abs = np.abs(mono)
    l_sq = low[0] ** 2
    mi_sq = mid[0] ** 2
    h_sq = high[0] ** 2

    for i in range(bins):
        s0, s1 = int(edges[i]), int(edges[i + 1])
        if s1 <= s0:
            continue
        # Pico suave (percentil 95) dá contorno visual muito mais limpo que max absoluto
        seg = m_abs[s0:s1]
        amp[i] = float(np.percentile(seg, 94))
        b_low[i] = math.sqrt(float(np.mean(l_sq[s0:s1])) + 1e-12)
        b_mid[i] = math.sqrt(float(np.mean(mi_sq[s0:s1])) + 1e-12)
        b_high[i] = math.sqrt(float(np.mean(h_sq[s0:s1])) + 1e-12)

    peak_ref = float(np.percentile(amp, 99)) + 1e-6
    amp = np.clip(amp / peak_ref, 0.0, 1.0)

    # Normaliza cada banda de forma perceptualmente balanceada para colorização RGB vívida
    l_ref = float(np.percentile(b_low, 96)) + 1e-6
    m_ref = float(np.percentile(b_mid, 96)) + 1e-6
    h_ref = float(np.percentile(b_high, 96)) + 1e-6

    b_low = np.clip(b_low / l_ref, 0.0, 1.0)
    b_mid = np.clip(b_mid / m_ref, 0.0, 1.0)
    b_high = np.clip(b_high / h_ref, 0.0, 1.0)

    return {
        "amp": [round(float(x), 4) for x in amp],
        "low": [round(float(x), 4) for x in b_low],
        "mid": [round(float(x), 4) for x in b_mid],
        "high": [round(float(x), 4) for x in b_high],
    }


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _synthesize_electronic_track(
    *,
    bpm: float,
    root_midi: int,
    n_beats: int = 64,
    sr: int = 44100,
    energy: float = 0.85,
    bright: float = 0.5,
    has_vocal_pad: bool = False,
    seed: int = 1,
) -> np.ndarray:
    """Sintetiza uma faixa eletrônica estéreo musical e estruturada (intro -> buildup -> drop -> outro)."""
    rng = np.random.default_rng(seed)
    beat_sec = 60.0 / bpm
    total_sec = n_beats * beat_sec
    n = int(round(total_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_pos = t / beat_sec

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Estrutura clara em 64 batidas:
    # 0..16 intro | 16..24 buildup + riser | 24..48 drop | 48..64 outro
    intro_end = min(16, n_beats // 4)
    drop_start = min(24, int(n_beats * 0.375))
    outro_start = max(drop_start + 16, n_beats - 16)

    # 1. Kick 4-on-the-floor com pitch envelope (sub punch real)
    kick_len = int(0.24 * sr)
    kt = np.arange(kick_len, dtype=np.float64) / float(sr)
    kick_freq = 46.0 + 135.0 * np.exp(-kt * 32.0)
    kick_phase = 2.0 * np.pi * np.cumsum(kick_freq) / float(sr)
    kick_wave = np.sin(kick_phase) * np.exp(-kt * 13.0) * (1.0 - np.exp(-kt * 600.0))
    kick_click = np.sin(2.0 * np.pi * 1600.0 * kt) * np.exp(-kt * 110.0) * 0.25
    kick = (kick_wave + kick_click) * (0.78 + 0.25 * energy)

    # 2. Hi-hat fechado e aberto (offbeat)
    hat_len = int(0.08 * sr)
    ht = np.arange(hat_len, dtype=np.float64) / float(sr)
    hat_noise = rng.standard_normal(hat_len)
    hat_noise = np.diff(hat_noise, prepend=0.0)
    hat_closed = hat_noise * np.exp(-ht * 55.0) * (0.14 + 0.12 * bright)
    hat_open = hat_noise * np.exp(-ht * 18.0) * (0.18 + 0.14 * bright)

    # 3. Clap no tempo 2 e 4 no drop
    clap_len = int(0.14 * sr)
    ct = np.arange(clap_len, dtype=np.float64) / float(sr)
    clap = rng.standard_normal(clap_len) * (
        np.exp(-ct * 26.0) + 0.6 * np.exp(-np.maximum(0.0, ct - 0.012) * 32.0)
    ) * 0.18

    for b in range(n_beats):
        idx = int(round(b * beat_sec * sr))
        in_buildup = intro_end <= b < drop_start
        in_drop = drop_start <= b < outro_start

        # Kick: presente na intro, drop e outro (pausa nos últimos 4 beats do buildup para impacto!)
        if not (in_buildup and b >= drop_start - 4):
            gain_k = 1.0 if in_drop else (0.72 if b < intro_end else 0.68)
            end = min(n, idx + kick_len)
            left[idx:end] += kick[: end - idx] * gain_k
            right[idx:end] += kick[: end - idx] * gain_k

        # Snare roll no buildup
        if in_buildup:
            step = 0.5 if b < drop_start - 4 else 0.25
            sub = 0.0
            while sub < 0.99:
                s_idx = int(round((b + sub) * beat_sec * sr))
                s_end = min(n, s_idx + clap_len)
                ramp = (b - intro_end + sub) / max(1.0, float(drop_start - intro_end))
                left[s_idx:s_end] += clap[: s_end - s_idx] * (0.4 + 0.9 * ramp)
                right[s_idx:s_end] += clap[: s_end - s_idx] * (0.4 + 0.9 * ramp)
                sub += step

        # Offbeat hi-hats
        off_idx = int(round((b + 0.5) * beat_sec * sr))
        if off_idx < n:
            h_wave = hat_open if in_drop else hat_closed
            h_end = min(n, off_idx + hat_len)
            left[off_idx:h_end] += h_wave[: h_end - off_idx] * 0.85
            right[off_idx:h_end] += h_wave[: h_end - off_idx] * 1.05

        # Clap em 1 e 3 (0-indexed: beats 1, 3) durante o drop
        if in_drop and b % 2 == 1:
            c_end = min(n, idx + clap_len)
            left[idx:c_end] += clap[: c_end - idx] * 1.1
            right[idx:c_end] += clap[: c_end - idx] * 0.9

    # 4. Linha de baixo Rolling Sub (escala menor natural: 0, 3, 5, 7, 10)
    bass_pattern = [0, 0, 3, 0, 7, 5, 3, 0]
    bass = np.zeros(n, dtype=np.float64)
    for step in range(n_beats * 2):  # colcheias
        b_cur = step * 0.5
        if intro_end <= b_cur < drop_start:
            continue
        semi = bass_pattern[step % len(bass_pattern)]
        freq = _midi_to_hz(root_midi - 12 + semi)
        s0 = int(round(b_cur * beat_sec * sr))
        s1 = min(n, int(round((b_cur + 0.48) * beat_sec * sr)))
        if s1 <= s0:
            continue
        lt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        env = np.exp(-lt * 6.5) * (1.0 - np.exp(-lt * 160.0))
        # Sidechain pump no beat inteiro
        sc = 0.35 if (step % 2 == 0) else 1.0
        amp_b = (0.42 if drop_start <= b_cur < outro_start else 0.22) * energy * sc
        tone = np.sin(2.0 * np.pi * freq * lt) + 0.32 * np.sin(4.0 * np.pi * freq * lt)
        bass[s0:s1] += tone * env * amp_b

    left += bass
    right += bass

    # 5. Acordes estéreo quentes (progressão i -> VI -> III -> VII em menor)
    chords = [
        [0, 3, 7, 10],
        [-4, 0, 3, 7],
        [3, 7, 10, 14],
        [-2, 2, 5, 10],
    ]
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for bar in range(n_beats // 4):
        ch = chords[bar % len(chords)]
        b0 = bar * 4
        s0 = int(round(b0 * beat_sec * sr))
        s1 = min(n, int(round((b0 + 4) * beat_sec * sr)))
        if s1 <= s0:
            continue
        lt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        env = np.sin(np.pi * np.clip(lt / max(1e-4, (s1 - s0) / float(sr)), 0.0, 1.0)) ** 0.35
        # Intensidade acompanha a seção
        if drop_start <= b0 < outro_start:
            sec_g = 0.22 * energy
        elif intro_end <= b0 < drop_start:
            sec_g = 0.18 * energy
        else:
            sec_g = 0.11 * energy

        for j, interval in enumerate(ch):
            f_l = _midi_to_hz(root_midi + 12 + interval) * (1.0 - 0.0025 * (j % 2))
            f_r = _midi_to_hz(root_midi + 12 + interval) * (1.0 + 0.0025 * (j % 2))
            w_l = np.sin(2.0 * np.pi * f_l * lt) + 0.35 * bright * np.sin(4.0 * np.pi * f_l * lt)
            w_r = np.sin(2.0 * np.pi * f_r * lt) + 0.35 * bright * np.sin(4.0 * np.pi * f_r * lt)
            pad_l[s0:s1] += w_l * env * sec_g * 0.28
            pad_r[s0:s1] += w_r * env * sec_g * 0.28

    left += pad_l
    right += pad_r

    # 6. Arpejo melódico brilhante no Drop
    arp_notes = [0, 3, 7, 10, 12, 10, 7, 3]
    for step in range(drop_start * 4, outro_start * 4):  # semicolcheias
        b_cur = step * 0.25
        semi = arp_notes[step % len(arp_notes)]
        freq = _midi_to_hz(root_midi + 24 + semi)
        s0 = int(round(b_cur * beat_sec * sr))
        s1 = min(n, int(round((b_cur + 0.22) * beat_sec * sr)))
        if s1 <= s0:
            continue
        lt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        env = np.exp(-lt * 16.0) * (1.0 - np.exp(-lt * 300.0))
        pluck = (np.sin(2.0 * np.pi * freq * lt) + 0.4 * np.sin(4.0 * np.pi * freq * lt)) * env
        pan = 0.5 + 0.32 * math.sin(step * 0.7)
        g = (0.14 + 0.14 * bright) * energy
        left[s0:s1] += pluck * g * (1.0 - pan)
        right[s0:s1] += pluck * g * pan

    # 7. White-noise riser no buildup -> impacto no drop!
    r0 = int(round(intro_end * beat_sec * sr))
    r1 = int(round(drop_start * beat_sec * sr))
    if r1 > r0:
        r_len = r1 - r0
        u = np.linspace(0.0, 1.0, r_len)
        riser = rng.standard_normal(r_len) * (u ** 2.4) * 0.22 * energy
        # Sweep sintético ascendente
        sweep_f = 220.0 * (2.0 ** (3.5 * u))
        sweep = np.sin(2.0 * np.pi * np.cumsum(sweep_f) / float(sr)) * (u ** 1.8) * 0.14
        left[r0:r1] += riser + sweep
        right[r0:r1] += rng.standard_normal(r_len) * (u ** 2.4) * 0.22 * energy + sweep

    # 8. Formante vocal suave opcional (para exercitar detector de choque vocal & stems!)
    if has_vocal_pad:
        v_mask = np.clip(np.sin(np.pi * np.clip((beat_pos - 8.0) / max(1.0, n_beats - 16.0), 0.0, 1.0)), 0.0, 1.0)
        f0 = _midi_to_hz(root_midi + 19)  # 5ª acima
        vib = 1.0 + 0.008 * np.sin(2.0 * np.pi * 5.2 * t)
        ph = 2.0 * np.pi * np.cumsum(f0 * vib) / float(sr)
        # Harmônicos na faixa vocal 500–2400 Hz
        voc = (0.55 * np.sin(ph) + 0.40 * np.sin(2.0 * ph) + 0.28 * np.sin(3.0 * ph)) * v_mask * 0.16
        left += voc * 0.95
        right += voc * 1.05

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    stereo, _ = normalize_loudness(stereo, sr=sr, target_lufs=-14.0)
    stereo = true_peak_limiter(stereo, sr=sr, ceiling_db=-1.0)
    return stereo


def generate_demo_tracks(out_dir: Path) -> list[Path]:
    """Cria um pack de 4 faixas eletrônicas harmônicas prontas para testar todo o AutoMix Studio."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_Neon_Horizon_122bpm_8A.wav", 122.0, 57, 64, 0.72, 0.42, False, 11),  # A minor = 8A
        ("02_Midnight_Pulse_124bpm_9A.wav", 124.0, 64, 64, 0.86, 0.62, False, 22),  # E minor = 9A
        ("03_Solar_Flare_126bpm_10A.wav", 126.0, 59, 64, 0.98, 0.88, False, 33),  # B minor = 10A
        ("04_Velvet_Afterglow_123bpm_8A.wav", 123.0, 57, 64, 0.76, 0.50, True, 44),  # A minor = 8A + vocal
    ]
    paths: list[Path] = []
    for fname, bpm, root, beats, energy, bright, vocal, seed in specs:
        dest = out_dir / fname
        if not dest.exists():
            audio = _synthesize_electronic_track(
                bpm=bpm,
                root_midi=root,
                n_beats=beats,
                energy=energy,
                bright=bright,
                has_vocal_pad=vocal,
                seed=seed,
            )
            save_audio(audio, 44100, dest)
        paths.append(dest.resolve())
    return paths


class StudioState:
    """Estado em memória do AutoMix Studio (thread-safe)."""

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = (workspace_dir or (Path.cwd() / ".automix-gui")).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("uploads", "renders", "previews", "fx", "models", "demo_tracks", "training"):
            (self.workspace_dir / sub).mkdir(parents=True, exist_ok=True)
        # Transições aprovadas nas revisões por IA, usadas como exemplos no treino do modelo
        self.reviewed_dataset_path = self.workspace_dir / "training" / "reviewed_transitions.jsonl"

        self.jobs = JobManager()
        self._tracks: dict[str, TrackRecord] = {}
        self._path_to_id: dict[str, str] = {}
        self._allowed_files: set[Path] = set()

        self.plan: MixPlan | None = None
        self.plan_path: Path | None = None
        self.plan_base_dir: Path = self.workspace_dir

        self.last_render: dict[str, Any] | None = None
        self.last_review: dict[str, Any] | None = None
        self.transition_auditions: dict[int, dict[str, Any]] = {}
        self.fx_preview: dict[str, Any] | None = None
        self.train_history: list[dict[str, Any]] = []
        self.last_train: dict[str, Any] | None = None

    def training_data_summary(self) -> dict[str, int]:
        """Quantas transições revisadas pela IA estão guardadas para o treino (e quantas mudaram de estilo)."""
        examples = load_reviewed_transitions(self.reviewed_dataset_path)
        return {
            "reviewed_transitions": len(examples),
            "style_changed": sum(1 for ex in examples if ex.style_changed),
        }

    def _make_track_id(self, path: Path) -> str:
        h = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
        return f"trk_{h}"

    def register_allowed_file(self, path: Path) -> Path:
        resolved = path.resolve()
        with self._lock:
            self._allowed_files.add(resolved)
        return resolved

    def is_file_allowed(self, path: Path) -> bool:
        resolved = path.resolve()
        with self._lock:
            if resolved in self._allowed_files:
                return True
            try:
                resolved.relative_to(self.workspace_dir)
                return True
            except ValueError:
                return False

    def upsert_track(self, path: Path, analysis: TrackAnalysis, analysis_json: Path | None = None) -> TrackRecord:
        resolved = path.resolve()
        tid = self._make_track_id(resolved)
        with self._lock:
            existing = self._tracks.get(tid)
            waveform = existing.waveform if existing else None
            rec = TrackRecord(
                track_id=tid,
                path=resolved,
                analysis=analysis,
                analysis_json=analysis_json,
                waveform=waveform,
            )
            self._tracks[tid] = rec
            self._path_to_id[str(resolved)] = tid
            self._allowed_files.add(resolved)
            return rec

    def get_track(self, track_id: str) -> TrackRecord | None:
        with self._lock:
            return self._tracks.get(track_id)

    def find_track_by_path(self, path_str: str, base_dir: Path | None = None) -> TrackRecord | None:
        p = Path(path_str)
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        else:
            p = p.resolve()
        with self._lock:
            tid = self._path_to_id.get(str(p))
            return self._tracks.get(tid) if tid else None

    def remove_track(self, track_id: str) -> bool:
        with self._lock:
            rec = self._tracks.pop(track_id, None)
            if rec is None:
                return False
            self._path_to_id.pop(str(rec.path), None)
            return True

    def list_tracks(self) -> list[TrackRecord]:
        with self._lock:
            return list(self._tracks.values())

    def discover_models(self) -> list[dict[str, Any]]:
        found: list[Path] = []
        search_dirs = [self.workspace_dir / "models", Path.cwd()]
        seen: set[Path] = set()
        for d in search_dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob("*.pt")):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
        models: list[dict[str, Any]] = []
        for p in found:
            st = p.stat()
            models.append({
                "name": p.name,
                "path": str(p),
                "size_kb": round(st.st_size / 1024.0, 1),
                "modified": st.st_mtime,
            })
        return models

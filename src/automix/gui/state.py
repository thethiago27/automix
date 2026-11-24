"""Estado central, workspace de projetos persistentes, gerenciador de jobs, waveforms RGB e set demo."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis import load_audio
from ..cancellation import CancelCheck, OperationCancelled, raise_if_cancelled
from ..domain import MixPlan, TempoRamp, TrackAnalysis
from ..dsp.crossover import split_3band
from ..dsp.mastering import normalize_loudness, true_peak_limiter
from ..io import find_sidecar_analysis, load_analysis_for, load_mixplan, save_analysis, save_mixplan
from ..ml import load_reviewed_transitions
from ..ml.review_dataset import load_listening_feedback
from ..ml.style_learner import StyleLearner
from ..render import save_audio
from .messages import job_cancelled, job_cancelling, job_failure
from .projects import (
    PROJECT_MANIFEST,
    PROJECT_SCHEMA_VERSION,
    STUDIO_REGISTRY,
    TRAINING_STATE_FILE,
    ProjectRef,
    analysis_cache_path,
    atomic_write_json,
    build_artifact_url,
    default_studio_root,
    ensure_project_dirs,
    extract_artifact_rel_path,
    from_stored_path,
    inspect_project_summary,
    is_within,
    load_waveform_cache,
    migrate_legacy_gui_dir,
    read_json_safe,
    rebase_mixplan_paths,
    save_waveform_cache,
    slugify_project_name,
    to_stored_path,
)

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}
_UNSET: Any = object()
MAX_PLAN_HISTORY = 40


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error | cancelled
    progress: float = 0.0
    message: str = "Na fila..."
    logs: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    # Cancelamento cooperativo: o pedido só marca o evento; a tarefa confere nos pontos de checagem
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_event.is_set()

    def should_cancel(self) -> bool:
        """Função de checagem passada às tarefas longas (`automix.cancellation`)."""
        return self.cancel_event.is_set()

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
            "cancel_requested": self.cancel_requested,
        }


class JobManager:
    """Executa tarefas pesadas de DSP/ML em background sem travar a interface.

    As threads NÃO são daemon: uma thread daemon é parada de forma abrupta no encerramento do processo
    e pode deixar um arquivo gravado pela metade. No encerramento, `shutdown()` pede o cancelamento de
    todas as tarefas e espera cada uma chegar a um ponto de checagem.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._threads: dict[str, threading.Thread] = {}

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
            except OperationCancelled:
                with self._lock:
                    job.status = "cancelled"
                    job.message = job_cancelled(kind, job.extra)
                    job.logs.append("Tarefa cancelada a pedido do usuário.")
                    job.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    job.error = job_failure(kind, exc, job.extra)
                    job.status = "error"
                    job.message = job.error
                    job.logs.append(f"ERRO: {type(exc).__name__}: {exc}")
                    job.finished_at = time.time()
            finally:
                with self._lock:
                    self._threads.pop(job.id, None)

        t = threading.Thread(target=_runner, name=f"automix-job-{kind}-{job.id}", daemon=False)
        with self._lock:
            self._threads[job.id] = t
        t.start()
        return job

    def cancel(self, job_id: str) -> Job | None:
        """Pede o cancelamento. A tarefa segue "running" até chegar a um ponto de checagem e sair."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "running"):
                return job
            if not job.cancel_event.is_set():
                job.cancel_event.set()
                job.message = job_cancelling(job.kind)
                job.logs.append("Cancelamento pedido: a tarefa para no próximo ponto seguro.")
            return job

    def cancel_snapshot(self, job_id: str) -> tuple[bool, dict[str, Any]] | None:
        """Pede o cancelamento e lê o estado sob o mesmo lock, evitando falso 409."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status not in ("queued", "running"):
                return False, job.to_dict()
            if not job.cancel_event.is_set():
                job.cancel_event.set()
                job.message = job_cancelling(job.kind)
                job.logs.append("Cancelamento pedido: a tarefa para no próximo ponto seguro.")
            return True, job.to_dict()

    def get_dict(self, job_id: str) -> dict[str, Any] | None:
        """Retorna um snapshot serializado da tarefa sob o lock."""
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job.to_dict()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Pede o cancelamento de todas as tarefas e espera até `timeout` segundos por elas."""
        with self._lock:
            for job in self._jobs.values():
                if job.status in ("queued", "running"):
                    job.cancel_event.set()
            threads = list(self._threads.values())
        deadline = time.monotonic() + max(0.0, timeout)
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))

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
            if message is not None and not job.cancel_event.is_set():
                job.message = message
            if log is not None:
                job.logs.append(log)
            if extra is not None:
                job.extra.update(extra)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def has_running(self) -> bool:
        with self._lock:
            return any(j.status in ("queued", "running") for j in self._jobs.values())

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
            "loop_candidates": [lc.to_dict() for lc in a.loop_candidates[:6]],
            "highlights": [hl.to_dict() for hl in a.highlights[:4]],
            "risers": [list(r) for r in a.risers],
            "hits": list(a.hits[:24]),
            "has_waveform": self.waveform is not None,
            "analysis_backend": a.analysis_backend,
            "mean_pace": round(a.mean_pace, 2) if a.mean_pace is not None else None,
            "key_changes": max(0, len(a.key_segments) - 1),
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


def generate_demo_tracks(out_dir: Path, *, should_cancel: CancelCheck | None = None) -> list[Path]:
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
        raise_if_cancelled(should_cancel)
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
    """Estado central do AutoMix Studio com suporte completo a projetos persistentes (thread-safe)."""

    def __init__(self, workspace_dir: Path | None = None, project: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._explicit_workspace = workspace_dir is not None
        self.studio_root = (
            Path(workspace_dir).expanduser().resolve() if workspace_dir is not None else default_studio_root()
        )
        self.studio_root.mkdir(parents=True, exist_ok=True)

        self.projects_dir = self.studio_root / "projects"
        self.models_dir = self.studio_root / "models"
        self.stem_cache_dir = self.studio_root / "stems"
        self.training_dir = self.studio_root / "training"
        for d in (self.projects_dir, self.models_dir, self.stem_cache_dir, self.training_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.registry_path = self.studio_root / STUDIO_REGISTRY
        self.training_state_path = self.training_dir / TRAINING_STATE_FILE
        # Transições aprovadas nas revisões por IA, compartilhadas entre projetos
        self.reviewed_dataset_path = self.training_dir / "reviewed_transitions.jsonl"
        # Votos dos testes de escuta às cegas regra × modelo, compartilhados entre projetos
        self.listening_tests_path = self.training_dir / "listening_tests.jsonl"
        # Testes A/B gerados e ainda sem voto (o que é A e o que é B fica só aqui até o voto)
        self.ab_tests: dict[str, dict[str, Any]] = {}
        # Modelo de estilo embutido: começa igual à regra e aprende com votos, trocas à mão e revisões
        self.style_learner = StyleLearner(self.training_dir)

        # Versão do plano: contador que nunca volta (nem ao trocar de projeto) e sobe a cada troca de
        # `self.plan`. É o validador do lost update: quem leu o plano na versão v só grava se ainda é v.
        self._plan: MixPlan | None = None
        self._plan_version = 0
        self._undo_stack: list[tuple[MixPlan, str]] = []
        self._redo_stack: list[tuple[MixPlan, str]] = []
        # Revisão por IA que terminou com o plano já alterado pelo usuário: guardada, nunca aplicada sozinha
        self.pending_review: dict[str, Any] | None = None

        self.jobs = JobManager()
        self._projects: dict[str, ProjectRef] = {}
        self._active_project_id: str | None = None

        # Estado em memória do projeto ativo
        self._tracks: dict[str, TrackRecord] = {}
        self._path_to_id: dict[str, str] = {}
        self._allowed_files: set[Path] = set()
        self.plan_path: Path | None = None
        self.plan_base_dir: Path = self.studio_root
        self.last_render: dict[str, Any] | None = None
        self.last_review: dict[str, Any] | None = None
        self.transition_auditions: dict[int, dict[str, Any]] = {}
        self.fx_preview: dict[str, Any] | None = None
        self.active_model_path: str | None = None  # legado (rede treinada à mão): lido e regravado, sem uso
        # Trocas de estilo feitas à mão, por par de músicas, esperando a exportação para virar preferência
        self.pending_style_edits: dict[str, dict[str, Any]] = {}
        self.ui_state: dict[str, Any] = {}
        self.missing_files: list[str] = []
        self.pending_analysis_paths: list[Path] = []

        # Estado global de treino (compartilhado entre projetos)
        self.train_history: list[dict[str, Any]] = []
        self.last_train: dict[str, Any] | None = None

        self._load_training_state()
        had_registry = self.registry_path.exists()
        self._load_registry()

        # Primeira abertura com workspace padrão: importa sessão legada de `.automix-gui/` se existir
        if not had_registry and not self._projects and not self._explicit_workspace:
            migrated = migrate_legacy_gui_dir(self.studio_root, Path.cwd() / ".automix-gui", AUDIO_EXTS)
            if migrated is not None:
                self._projects[migrated.id] = migrated
                self._active_project_id = migrated.id
                self._save_registry()

        # Abre o projeto pedido via CLI, ou reabre o último ativo, ou cria um projeto inicial
        if project is not None:
            _, pending = self.open_or_create_project_target(project)
            self.pending_analysis_paths = pending
        elif self._active_project_id and self._active_project_id in self._projects:
            ref = self._projects[self._active_project_id]
            if ref.path.exists() and ref.path.is_dir():
                self.pending_analysis_paths = self.open_project(ref.id)
            else:
                self._open_fallback_or_create()
        else:
            self._open_fallback_or_create()

    # --- Plano ativo e versão (compare-and-set) ---

    @property
    def plan(self) -> MixPlan | None:
        return self._plan

    @plan.setter
    def plan(self, value: MixPlan | None) -> None:
        with self._lock:
            self._plan = value
            self._plan_version += 1

    @property
    def plan_version(self) -> int:
        with self._lock:
            return self._plan_version

    @staticmethod
    def etag_for(version: int) -> str:
        return f'"plan-{int(version)}"'

    def plan_etag(self) -> str | None:
        """Validador forte do plano (RFC 9110 §8.8.3), `None` quando não há plano."""
        with self._lock:
            return None if self._plan is None else self.etag_for(self._plan_version)

    def snapshot_plan(self) -> tuple[MixPlan | None, int]:
        """`(plano, versão)` lidos juntos, sob o lock."""
        with self._lock:
            return self._plan, self._plan_version

    def push_undo(self, prev_plan: MixPlan | None, label: str = "Edição no mix") -> None:
        """Empilha o estado anterior do MixPlan para Desfazer e limpa o Refazer."""
        if prev_plan is None:
            return
        with self._lock:
            self._undo_stack.append((copy.deepcopy(prev_plan), label))
            if len(self._undo_stack) > MAX_PLAN_HISTORY:
                del self._undo_stack[:-MAX_PLAN_HISTORY]
            self._redo_stack.clear()

    def clear_plan_history(self) -> None:
        with self._lock:
            self._undo_stack.clear()
            self._redo_stack.clear()

    def history_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "can_undo": bool(self._undo_stack and self._plan is not None),
                "can_redo": bool(self._redo_stack and self._plan is not None),
                "undo_label": self._undo_stack[-1][1] if self._undo_stack else None,
                "redo_label": self._redo_stack[-1][1] if self._redo_stack else None,
                "undo_count": len(self._undo_stack),
                "redo_count": len(self._redo_stack),
            }

    def undo_plan(self) -> tuple[MixPlan, str] | None:
        """Volta para o snapshot anterior no histórico do projeto ativo."""
        with self._lock:
            if not self._undo_stack or self._plan is None:
                return None
            prev_plan, label = self._undo_stack.pop()
            self._redo_stack.append((copy.deepcopy(self._plan), label))
            if len(self._redo_stack) > MAX_PLAN_HISTORY:
                del self._redo_stack[:-MAX_PLAN_HISTORY]
            self.plan = prev_plan
            return prev_plan, label

    def redo_plan(self) -> tuple[MixPlan, str] | None:
        """Reaplica um snapshot recém-desfeito."""
        with self._lock:
            if not self._redo_stack or self._plan is None:
                return None
            next_plan, label = self._redo_stack.pop()
            self._undo_stack.append((copy.deepcopy(self._plan), label))
            if len(self._undo_stack) > MAX_PLAN_HISTORY:
                del self._undo_stack[:-MAX_PLAN_HISTORY]
            self.plan = next_plan
            return next_plan, label

    @property
    def active_project(self) -> ProjectRef:
        with self._lock:
            assert self._active_project_id is not None
            return self._projects[self._active_project_id]

    @property
    def workspace_dir(self) -> Path:
        """Diretório do projeto ativo (onde ficam uploads, mix.yaml, renders, previews, fx)."""
        return self.active_project.path

    def has_active_jobs(self) -> bool:
        return self.jobs.has_running()

    def _open_fallback_or_create(self) -> None:
        existing = [
            ref for ref in sorted(self._projects.values(), key=lambda r: r.last_opened_at, reverse=True)
            if ref.path.exists() and ref.path.is_dir()
        ]
        if existing:
            self.pending_analysis_paths = self.open_project(existing[0].id)
        else:
            self.create_project("Projeto 1", switch=True)
            self.pending_analysis_paths = []

    # --- Registro global (`studio.json`) e treino global ---

    def _load_registry(self) -> None:
        raw = read_json_safe(self.registry_path)
        if not raw:
            return
        self._projects.clear()
        for item in raw.get("projects", []):
            if not isinstance(item, dict) or not item.get("path"):
                continue
            ref = ProjectRef.from_dict(item, projects_dir=self.projects_dir)
            self._projects[ref.id] = ref
        active_id = raw.get("active_project_id")
        self._active_project_id = str(active_id) if isinstance(active_id, str) and active_id in self._projects else None

    def _save_registry(self) -> None:
        with self._lock:
            data = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "active_project_id": self._active_project_id,
                "projects": [
                    ref.to_dict()
                    for ref in sorted(self._projects.values(), key=lambda r: r.last_opened_at, reverse=True)
                ],
            }
            atomic_write_json(self.registry_path, data)

    def _load_training_state(self) -> None:
        raw = read_json_safe(self.training_state_path)
        if not raw:
            return
        hist = raw.get("train_history")
        if isinstance(hist, list):
            self.train_history = [p for p in hist if isinstance(p, dict)]
        last = raw.get("last_train")
        if isinstance(last, dict):
            ckpt = last.get("checkpoint_path")
            if not ckpt or Path(str(ckpt)).exists():
                self.last_train = last

    def save_training_state(self) -> None:
        with self._lock:
            atomic_write_json(
                self.training_state_path,
                {
                    "train_history": list(self.train_history),
                    "last_train": self.last_train,
                },
            )

    def training_data_summary(self) -> dict[str, int]:
        """Quantas transições revisadas pela IA e votos A/B estão guardados para o treino."""
        examples = load_reviewed_transitions(self.reviewed_dataset_path)
        origins = [ex.label_origin for ex in examples]
        feedback = load_listening_feedback(self.listening_tests_path)
        ab_actionable = [
            fb for fb in feedback
            if fb.winner in ("rule", "net", "neither") or fb.preferred_style is not None
        ]
        return {
            "reviewed_transitions": len(examples),
            "style_changed": sum(1 for ex in examples if ex.style_changed),
            "flag_forced": origins.count("forced"),
            "free_changes": origins.count("free"),
            "unknown_origin": origins.count("unknown"),
            "ab_feedback_count": len(ab_actionable),
            "ab_neither_count": sum(1 for fb in feedback if fb.winner == "neither"),
        }

    # --- Testes de escuta às cegas (regra × modelo) ---

    def append_listening_result(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.listening_tests_path.parent.mkdir(parents=True, exist_ok=True)
            with self.listening_tests_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"v": 1, **record}, ensure_ascii=False) + "\n")

    def listening_summary(self, model_path: str | None = None) -> dict[str, Any]:
        """Placar dos testes de escuta: todos e, com `model_path`, só os desse modelo."""
        records: list[dict[str, Any]] = []
        with self._lock:
            if self.listening_tests_path.exists():
                for line in self.listening_tests_path.read_text(encoding="utf-8").splitlines():
                    try:
                        raw = json.loads(line)
                    except ValueError:
                        continue
                    # Placar antigo regra × rede (v1/v2); os votos do modelo embutido (v3) entram em `style_learner`
                    if (
                        isinstance(raw, dict)
                        and int(raw.get("v", 1) or 1) < 3
                        and raw.get("winner") in ("rule", "net", "tie", "neither")
                    ):
                        records.append(raw)

        def _count(items: list[dict[str, Any]]) -> dict[str, int]:
            winners = [r["winner"] for r in items]
            return {
                "total": len(items),
                "net_wins": winners.count("net"),
                "rule_wins": winners.count("rule"),
                "ties": winners.count("tie"),
                "neither": winners.count("neither"),
            }

        out: dict[str, Any] = {"all": _count(records), "model_path": model_path, "model": None}
        if model_path:
            key = str(Path(model_path).expanduser().resolve())
            out["model"] = _count([r for r in records if r.get("model_path") == key])
        return out

    # --- Trocas de estilo feitas à mão (o modelo embutido só aprende com as que chegam à exportação) ---

    def _style_pair_key(self, file_a: str, file_b: str, base_dir: Path | None) -> str:
        def _abs(f: str) -> str:
            rec = self.find_track_by_path(f, base_dir)
            if rec is not None:
                return str(Path(rec.path).resolve())
            path = Path(f).expanduser()
            if not path.is_absolute() and base_dir is not None:
                path = base_dir / path
            return str(path.resolve())

        return f"{_abs(file_a)}|{_abs(file_b)}"

    def note_manual_style_edit(
        self, file_a: str, file_b: str, from_style: str, to_style: str, *, base_dir: Path | None = None,
    ) -> None:
        """Guarda a troca de estilo da virada A→B, por par de músicas. Voltar ao estilo original desfaz o registro."""
        with self._lock:
            key = self._style_pair_key(file_a, file_b, base_dir)
            prev = self.pending_style_edits.get(key)
            origin = str(prev["from_style"]) if prev else str(from_style)
            if to_style == origin:
                self.pending_style_edits.pop(key, None)
            else:
                self.pending_style_edits[key] = {
                    "pair": key,
                    "from_style": origin,
                    "to_style": str(to_style),
                    "edited_at": time.time(),
                }
            self.save_project(touch_updated=False)

    def take_exported_style_edits(self, plan: MixPlan, base_dir: Path | None) -> list[dict[str, Any]]:
        """Trocas à mão que o plano exportado ainda tem (com o índice da transição) e esvazia a espera.

        Uma troca desfeita ou substituída (outro estilo no plano exportado) é descartada. Depois de exportar nada
        fica esperando: a próxima exportação só conta o que mudar dali em diante.
        """
        with self._lock:
            if not self.pending_style_edits:
                return []
            out: list[dict[str, Any]] = []
            for i, tr in enumerate(plan.transitions):
                key = self._style_pair_key(plan.tracks[i].file, plan.tracks[i + 1].file, base_dir)
                edit = self.pending_style_edits.get(key)
                if edit is not None and tr.style == edit["to_style"]:
                    out.append({**edit, "index": i})
            self.pending_style_edits.clear()
            self.save_project(touch_updated=False)
            return out

    # --- Persistência e ciclo de vida dos Projetos ---

    def _estimate_plan_duration(self) -> float | None:
        plan = self.plan
        if plan is None:
            return None
        by_id = {t.id: t for t in plan.tracks}
        total_play = 0.0
        for t in plan.tracks:
            rec = self.find_track_by_path(t.file, base_dir=self.plan_base_dir)
            if rec is not None:
                grid = rec.analysis.grid
                base_s = max(0.0, grid.time(t.cue_out) - grid.time(t.cue_in))
                cut_s = sum(max(0.0, grid.time(c.end_beat) - grid.time(c.start_beat)) for c in t.cuts)
                loop_s = sum(lp.extra_beats * grid.period for lp in t.loops)
                total_play += max(0.0, base_s - cut_s + loop_s)
            else:
                beat_sec = 60.0 / max(1.0, t.bpm)
                total_play += max(0.0, t.effective_beats * beat_sec)
        total_tr = 0.0
        for tr in plan.transitions:
            ta, tb = by_id.get(tr.from_id), by_id.get(tr.to_id)
            if ta and tb:
                total_tr += TempoRamp(
                    bpm_start=ta.bpm, bpm_end=tb.bpm, beats=float(tr.beats), curve=tr.tempo_ramp,
                ).duration
        return round(max(0.0, total_play - total_tr), 2)

    def _build_project_stats(self) -> dict[str, Any]:
        review_score: float | None = None
        if isinstance(self.last_review, dict) and isinstance(self.last_review.get("score_after"), (int, float)):
            review_score = round(float(self.last_review["score_after"]), 1)
        return {
            "track_count": len(self._tracks),
            "has_plan": self.plan is not None,
            "transition_count": len(self.plan.transitions) if self.plan else 0,
            "estimated_duration_sec": self._estimate_plan_duration(),
            "has_render": self.last_render is not None,
            "review_score": review_score,
        }

    def save_project(self, *, touch_updated: bool = True) -> None:
        """Persiste o estado completo do projeto ativo em `<projeto>/project.json`."""
        with self._lock:
            if not self._active_project_id or self._active_project_id not in self._projects:
                return
            ref = self._projects[self._active_project_id]
            proj_dir = ref.path
            ensure_project_dirs(proj_dir)

            tracks_payload: list[dict[str, Any]] = []
            for rec in self._tracks.values():
                abs_p, rel_p = to_stored_path(rec.path, proj_dir)
                ana_abs: str | None = None
                ana_rel: str | None = None
                if rec.analysis_json is not None:
                    ana_abs, ana_rel = to_stored_path(rec.analysis_json, proj_dir)
                # Garante cópia de fallback da análise no cache interno do projeto
                cached_ana = analysis_cache_path(proj_dir, rec.track_id)
                if not cached_ana.exists():
                    try:
                        # Sem SHA-1: não relê o áudio de cada faixa com o lock do estado preso
                        save_analysis(rec.analysis, cached_ana, source=rec.path, hash_source=False)
                    except OSError:
                        pass
                tracks_payload.append({
                    "track_id": rec.track_id,
                    "path": abs_p,
                    "rel_path": rel_p,
                    "analysis_json": ana_abs,
                    "analysis_rel_path": ana_rel,
                })

            plan_file: str | None = None
            if self.plan is not None:
                dest = self.plan_path or (proj_dir / "mix.yaml")
                try:
                    plan_file = dest.resolve().relative_to(proj_dir.resolve()).as_posix()
                except ValueError:
                    plan_file = str(dest.resolve())

            now = time.time()
            if touch_updated:
                ref.updated_at = now

            manifest: dict[str, Any] = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "id": ref.id,
                "name": ref.name,
                "description": ref.description,
                "created_at": ref.created_at,
                "updated_at": ref.updated_at,
                "tracks": tracks_payload,
                "plan_file": plan_file,
                "active_model_path": self.active_model_path,
                "ui": dict(self.ui_state),
                "stats": self._build_project_stats(),
                "last_render": self.last_render,
                "last_review": self.last_review,
                "pending_review": self._persist_pending_review(proj_dir),
                "fx_preview": self.fx_preview,
                "transition_auditions": {str(k): v for k, v in self.transition_auditions.items()},
                "pending_style_edits": [dict(v) for v in self.pending_style_edits.values()],
            }
            atomic_write_json(proj_dir / PROJECT_MANIFEST, manifest)
            self._save_registry()

    def _persist_pending_review(self, proj_dir: Path) -> dict[str, Any] | None:
        """Grava os planos da revisão pendente em `reviews/` e devolve a entrada do manifesto."""
        pending = self.pending_review
        if pending is None:
            return None
        reviews_dir = proj_dir / "reviews"
        reviews_dir.mkdir(parents=True, exist_ok=True)
        plan_file = reviews_dir / "pending_review.yaml"
        base_file = reviews_dir / "pending_review_base.yaml"
        if not pending.get("persisted"):
            save_mixplan(pending["plan"], plan_file)
            save_mixplan(pending["base_plan"], base_file)
            pending["persisted"] = True
        return {
            "review": pending["review"],
            "created_at": pending.get("created_at"),
            "plan_file": plan_file.relative_to(proj_dir).as_posix(),
            "base_plan_file": base_file.relative_to(proj_dir).as_posix(),
            "training_examples": list(pending.get("training_examples") or []),
        }

    def _hydrate_pending_review(self, raw: Any, proj_dir: Path) -> dict[str, Any] | None:
        if not isinstance(raw, dict) or not isinstance(raw.get("review"), dict):
            return None
        try:
            plan = load_mixplan(proj_dir / str(raw["plan_file"]))
            base_plan = load_mixplan(proj_dir / str(raw["base_plan_file"]))
        except Exception:
            return None
        raw_examples = raw.get("training_examples")
        training_examples = (
            [dict(ex) for ex in raw_examples if isinstance(ex, dict)]
            if isinstance(raw_examples, list)
            else []
        )
        # Depois de reabrir, a versão em que a revisão começou não existe mais: aplicar exige confirmação
        return {
            "review": dict(raw["review"]),
            "plan": plan,
            "base_plan": base_plan,
            "base_version": None,
            "created_at": raw.get("created_at"),
            "training_examples": training_examples,
            "persisted": True,
        }

    def clear_pending_review(self) -> None:
        with self._lock:
            self.pending_review = None
            if self._active_project_id and self._active_project_id in self._projects:
                reviews_dir = self._projects[self._active_project_id].path / "reviews"
                for name in ("pending_review.yaml", "pending_review_base.yaml"):
                    try:
                        (reviews_dir / name).unlink(missing_ok=True)
                    except OSError:
                        pass

    def _clear_active_memory(self) -> None:
        self._tracks.clear()
        self._path_to_id.clear()
        self._allowed_files.clear()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.plan = None
        self.plan_path = None
        self.last_render = None
        self.last_review = None
        self.pending_review = None
        self.ab_tests.clear()
        self.transition_auditions.clear()
        self.fx_preview = None
        self.active_model_path = None
        self.pending_style_edits = {}
        self.ui_state = {}
        self.missing_files = []
        self.pending_analysis_paths = []

    def _try_load_track_analysis(
        self,
        audio_path: Path,
        proj_dir: Path,
        explicit_analysis: Path | None = None,
    ) -> tuple[TrackAnalysis, Path | None] | None:
        """Análise já gravada para `audio_path`: a indicada, a que fica ao lado do áudio ou a cópia do projeto.

        Só vale a que foi gerada para este áudio no estado atual do arquivo; senão a faixa volta para a
        fila de análise (antes `track.flac` herdava a análise de `track.wav`, e áudio trocado, a antiga).
        Cache antigo, sem impressão digital, também vai para a fila: conferir exige decodificar o áudio,
        o que não cabe aqui (lock do estado preso); `analyze_or_load` confere no job e reaproveita o cache.
        """
        if explicit_analysis is not None:
            ana = load_analysis_for(audio_path, explicit_analysis)
            if ana is not None:
                return ana, explicit_analysis.resolve()
        hit = find_sidecar_analysis(audio_path)
        if hit is not None:
            return hit[0], hit[1].resolve()
        project_copy = analysis_cache_path(proj_dir, self._make_track_id(audio_path))
        ana = load_analysis_for(audio_path, project_copy)
        if ana is not None:
            return ana, project_copy.resolve()
        try:
            # Cópia que não vale mais para este áudio: sai, para o `save_project` regravar após a reanálise
            project_copy.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    def _hydrate_render_artifact(self, raw: Any, proj_dir: Path, project_id: str) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        rel = raw.get("artifact_rel_path") or extract_artifact_rel_path(raw.get("audio_url"))
        if not rel:
            return None
        audio_url = build_artifact_url(str(rel), proj_dir, project_id)
        if audio_url is None:
            return None

        data = dict(raw)
        data["artifact_rel_path"] = str(rel)
        data["audio_url"] = audio_url

        prev_rel = raw.get("preview_rel_path") or extract_artifact_rel_path(raw.get("preview_url"))
        data["preview_url"] = build_artifact_url(str(prev_rel), proj_dir, project_id) if prev_rel else None
        if prev_rel and data["preview_url"]:
            data["preview_rel_path"] = str(prev_rel)

        diag_rel = raw.get("diagnostic_rel_path") or extract_artifact_rel_path(raw.get("diagnostic_url"))
        data["diagnostic_url"] = build_artifact_url(str(diag_rel), proj_dir, project_id) if diag_rel else None
        if diag_rel and data["diagnostic_url"]:
            data["diagnostic_rel_path"] = str(diag_rel)

        cue_rel = raw.get("cue_rel_path") or extract_artifact_rel_path(raw.get("cue_url"))
        data["cue_url"] = build_artifact_url(str(cue_rel), proj_dir, project_id) if cue_rel else None
        if cue_rel and data["cue_url"]:
            data["cue_rel_path"] = str(cue_rel)

        return data

    def _hydrate_auditions(self, raw: Any, proj_dir: Path, project_id: str) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        if not isinstance(raw, dict):
            return out
        for k, val in raw.items():
            if not isinstance(val, dict):
                continue
            try:
                idx = int(k)
            except (TypeError, ValueError):
                continue
            rel = val.get("artifact_rel_path") or extract_artifact_rel_path(val.get("audio_url"))
            if not rel:
                continue
            url = build_artifact_url(str(rel), proj_dir, project_id)
            if url is None:
                continue
            item = dict(val)
            item["artifact_rel_path"] = str(rel)
            item["audio_url"] = url
            out[idx] = item
        return out

    def _hydrate_fx_preview(self, raw: Any, proj_dir: Path, project_id: str) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        wet_rel = raw.get("wet_rel_path") or extract_artifact_rel_path(raw.get("wet_url"))
        dry_rel = raw.get("dry_rel_path") or extract_artifact_rel_path(raw.get("dry_url"))
        if not wet_rel or not dry_rel:
            return None
        wet_url = build_artifact_url(str(wet_rel), proj_dir, project_id)
        dry_url = build_artifact_url(str(dry_rel), proj_dir, project_id)
        if wet_url is None or dry_url is None:
            return None
        item = dict(raw)
        item["wet_rel_path"] = str(wet_rel)
        item["dry_rel_path"] = str(dry_rel)
        item["wet_url"] = wet_url
        item["dry_url"] = dry_url
        return item

    def _load_active_project(self) -> list[Path]:
        """Carrega o estado completo do projeto ativo a partir do disco.

        Retorna caminhos de áudio que existem mas ainda precisam de análise em background.
        """
        assert self._active_project_id is not None
        ref = self._projects[self._active_project_id]
        proj_dir = ref.path
        ensure_project_dirs(proj_dir)

        self._clear_active_memory()
        self.plan_base_dir = proj_dir

        manifest = read_json_safe(proj_dir / PROJECT_MANIFEST)
        pending: list[Path] = []
        pending_seen: set[Path] = set()
        missing_seen: set[str] = set()

        def _record_missing(p: Path) -> None:
            s = str(p)
            if s not in missing_seen:
                missing_seen.add(s)
                self.missing_files.append(s)

        def _queue_pending(p: Path) -> None:
            rp = p.resolve()
            if rp not in pending_seen:
                pending_seen.add(rp)
                pending.append(rp)

        if manifest:
            if isinstance(manifest.get("name"), str) and manifest["name"].strip():
                ref.name = manifest["name"].strip()
            if isinstance(manifest.get("description"), str):
                ref.description = manifest["description"]
            if isinstance(manifest.get("created_at"), (int, float)):
                ref.created_at = float(manifest["created_at"])
            if isinstance(manifest.get("updated_at"), (int, float)):
                ref.updated_at = float(manifest["updated_at"])

            model_p = manifest.get("active_model_path")
            if isinstance(model_p, str) and model_p and Path(model_p).expanduser().exists():
                self.active_model_path = str(Path(model_p).expanduser().resolve())

            if isinstance(manifest.get("ui"), dict):
                self.ui_state = dict(manifest["ui"])

            for item in manifest.get("tracks", []):
                if not isinstance(item, dict):
                    continue
                audio_p = from_stored_path(item.get("path"), item.get("rel_path"), proj_dir)
                if audio_p is None:
                    continue
                if not audio_p.exists():
                    _record_missing(audio_p)
                    continue
                ana_p = from_stored_path(item.get("analysis_json"), item.get("analysis_rel_path"), proj_dir)
                loaded = self._try_load_track_analysis(audio_p, proj_dir, explicit_analysis=ana_p)
                if loaded is not None:
                    ana, jpath = loaded
                    rec = self.upsert_track(audio_p, ana, jpath)
                    rec.waveform = load_waveform_cache(proj_dir, rec.track_id)
                else:
                    self.register_allowed_file(audio_p)
                    _queue_pending(audio_p)

            plan_file = manifest.get("plan_file")
            plan_candidate: Path | None = None
            if isinstance(plan_file, str) and plan_file:
                cand = Path(plan_file).expanduser()
                plan_candidate = cand.resolve() if cand.is_absolute() else (proj_dir / cand).resolve()
            elif "plan_file" not in manifest and (proj_dir / "mix.yaml").exists():
                plan_candidate = (proj_dir / "mix.yaml").resolve()

            if plan_candidate is not None and plan_candidate.exists():
                try:
                    plan = load_mixplan(plan_candidate)
                    self.plan = plan
                    self.plan_path = plan_candidate
                    self.plan_base_dir = plan_candidate.parent.resolve()
                except Exception:
                    self.plan = None
                    self.plan_path = None

            self.last_render = self._hydrate_render_artifact(manifest.get("last_render"), proj_dir, ref.id)
            if isinstance(manifest.get("last_review"), dict):
                self.last_review = dict(manifest["last_review"])
            self.pending_review = self._hydrate_pending_review(manifest.get("pending_review"), proj_dir)
            self.transition_auditions = self._hydrate_auditions(
                manifest.get("transition_auditions"), proj_dir, ref.id,
            )
            self.fx_preview = self._hydrate_fx_preview(manifest.get("fx_preview"), proj_dir, ref.id)
            self.pending_style_edits = {
                str(item["pair"]): dict(item)
                for item in manifest.get("pending_style_edits") or []
                if isinstance(item, dict) and item.get("pair") and item.get("from_style") and item.get("to_style")
            }
        elif (proj_dir / "mix.yaml").exists():
            try:
                p = (proj_dir / "mix.yaml").resolve()
                self.plan = load_mixplan(p)
                self.plan_path = p
                self.plan_base_dir = p.parent.resolve()
            except Exception:
                pass

        # Garante que toda faixa referenciada no MixPlan também esteja carregada na biblioteca
        if self.plan is not None:
            for entry in self.plan.tracks:
                raw_p = Path(entry.file).expanduser()
                resolved = raw_p.resolve() if raw_p.is_absolute() else (self.plan_base_dir / raw_p).resolve()
                if not resolved.exists():
                    _record_missing(resolved)
                    continue
                self.register_allowed_file(resolved)
                if self.find_track_by_path(str(resolved)) is not None:
                    continue
                ana_p: Path | None = None
                if entry.analysis:
                    raw_a = Path(entry.analysis).expanduser()
                    ana_p = raw_a.resolve() if raw_a.is_absolute() else (self.plan_base_dir / raw_a).resolve()
                loaded = self._try_load_track_analysis(resolved, proj_dir, explicit_analysis=ana_p)
                if loaded is not None:
                    ana, jpath = loaded
                    rec = self.upsert_track(resolved, ana, jpath)
                    rec.waveform = load_waveform_cache(proj_dir, rec.track_id)
                else:
                    _queue_pending(resolved)

        ref.last_opened_at = time.time()
        if manifest is None:
            self.save_project(touch_updated=False)
        else:
            self._save_registry()
        self.pending_analysis_paths = list(pending)
        return pending

    def _unique_managed_dir(self, name: str, proj_id: str) -> Path:
        slug = slugify_project_name(name)
        candidate = (self.projects_dir / f"{slug}-{proj_id[-6:]}").resolve()
        if not candidate.exists():
            return candidate
        return (self.projects_dir / f"{slug}-{uuid.uuid4().hex[:8]}").resolve()

    def create_project(
        self,
        name: str,
        *,
        directory: Path | None = None,
        description: str = "",
        switch: bool = True,
    ) -> ProjectRef:
        clean_name = name.strip() or "Novo Projeto"
        with self._lock:
            if switch and self.has_active_jobs():
                raise RuntimeError("Aguarde a tarefa atual terminar antes de trocar de projeto.")
            if switch and self._active_project_id and self._active_project_id in self._projects:
                self.save_project(touch_updated=False)

            proj_id = f"proj_{uuid.uuid4().hex[:8]}"
            if directory is not None:
                proj_dir = Path(directory).expanduser().resolve()
                is_managed = is_within(proj_dir, self.projects_dir)
                # Evita sobrescrever silenciosamente um projeto já existente no mesmo caminho
                for existing in self._projects.values():
                    if existing.path.resolve() == proj_dir:
                        raise ValueError("Já existe um projeto cadastrado nessa pasta. Use 'Abrir pasta' para abri-lo.")
                if (proj_dir / PROJECT_MANIFEST).exists():
                    raise ValueError("Essa pasta já contém um projeto AutoMix. Use 'Abrir pasta' para abri-lo.")
            else:
                proj_dir = self._unique_managed_dir(clean_name, proj_id)
                is_managed = True

            ensure_project_dirs(proj_dir)
            now = time.time()
            ref = ProjectRef(
                id=proj_id,
                name=clean_name,
                path=proj_dir,
                description=description.strip(),
                created_at=now,
                updated_at=now,
                last_opened_at=now,
                is_managed=is_managed,
            )
            self._projects[ref.id] = ref
            manifest = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "id": ref.id,
                "name": ref.name,
                "description": ref.description,
                "created_at": ref.created_at,
                "updated_at": ref.updated_at,
                "tracks": [],
                "plan_file": None,
                "active_model_path": None,
                "ui": {"active_tab": "library"},
                "stats": {
                    "track_count": 0,
                    "has_plan": False,
                    "transition_count": 0,
                    "estimated_duration_sec": None,
                    "has_render": False,
                    "review_score": None,
                },
                "last_render": None,
                "last_review": None,
                "fx_preview": None,
                "transition_auditions": {},
            }
            atomic_write_json(proj_dir / PROJECT_MANIFEST, manifest)

            if switch:
                self._active_project_id = ref.id
                self._load_active_project()
            else:
                self._save_registry()
            return ref

    def open_project(self, project_id: str) -> list[Path]:
        with self._lock:
            if project_id not in self._projects:
                raise KeyError("Projeto não encontrado.")
            if self.has_active_jobs() and project_id != self._active_project_id:
                raise RuntimeError("Aguarde a tarefa atual terminar antes de trocar de projeto.")

            ref = self._projects[project_id]
            if not ref.path.exists() or not ref.path.is_dir():
                raise FileNotFoundError(f"Pasta do projeto não encontrada: {ref.path}")

            if (
                self._active_project_id
                and self._active_project_id != project_id
                and self._active_project_id in self._projects
            ):
                self.save_project(touch_updated=False)

            self._active_project_id = project_id
            return self._load_active_project()

    def open_project_path(self, path: Path, *, name: str | None = None) -> tuple[ProjectRef, list[Path]]:
        """Abre uma pasta do disco como projeto (com `project.json`, `mix.yaml`, áudios ou vazia)."""
        with self._lock:
            if self.has_active_jobs():
                raise RuntimeError("Aguarde a tarefa atual terminar antes de trocar de projeto.")

            target = Path(path).expanduser().resolve()
            if target.is_file() and target.name == PROJECT_MANIFEST:
                target = target.parent.resolve()
            if not target.exists():
                raise FileNotFoundError(f"Pasta não encontrada: {target}")
            if not target.is_dir():
                raise ValueError(f"Informe uma pasta de projeto, não um arquivo: {target}")

            # Se a pasta já está cadastrada, apenas abre
            for existing in self._projects.values():
                if existing.path.resolve() == target:
                    pending = self.open_project(existing.id)
                    return existing, pending

            if self._active_project_id and self._active_project_id in self._projects:
                self.save_project(touch_updated=False)

            manifest = read_json_safe(target / PROJECT_MANIFEST)
            now = time.time()
            is_managed = is_within(target, self.projects_dir)

            if manifest:
                proj_id = str(manifest.get("id") or f"proj_{uuid.uuid4().hex[:8]}")
                if proj_id in self._projects:
                    proj_id = f"proj_{uuid.uuid4().hex[:8]}"
                proj_name = (name or manifest.get("name") or target.name or "Projeto").strip()
                ref = ProjectRef(
                    id=proj_id,
                    name=proj_name,
                    path=target,
                    description=str(manifest.get("description") or ""),
                    created_at=float(manifest.get("created_at") or now),
                    updated_at=float(manifest.get("updated_at") or now),
                    last_opened_at=now,
                    is_managed=is_managed,
                )
                self._projects[ref.id] = ref
                self._active_project_id = ref.id
                pending = self._load_active_project()
                return ref, pending

            # Pasta ainda sem `project.json`: inicializa como workspace de projeto
            ensure_project_dirs(target)
            proj_id = f"proj_{uuid.uuid4().hex[:8]}"
            proj_name = (name or target.name or "Projeto").strip()
            ref = ProjectRef(
                id=proj_id,
                name=proj_name,
                path=target,
                description="",
                created_at=now,
                updated_at=now,
                last_opened_at=now,
                is_managed=is_managed,
            )
            self._projects[ref.id] = ref
            self._active_project_id = ref.id
            pending = self._load_active_project()

            # Se a pasta já contém áudios no nível raiz (e nenhum mix.yaml os trouxe), agenda análise
            existing_set = {r.path.resolve() for r in self._tracks.values()} | {p.resolve() for p in pending}
            for f in sorted(target.iterdir()):
                if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                    rp = f.resolve()
                    if rp in existing_set:
                        continue
                    loaded = self._try_load_track_analysis(rp, target)
                    if loaded is not None:
                        ana, jpath = loaded
                        rec = self.upsert_track(rp, ana, jpath)
                        rec.waveform = load_waveform_cache(target, rec.track_id)
                    else:
                        self.register_allowed_file(rp)
                        pending.append(rp)
                    existing_set.add(rp)

            self.pending_analysis_paths = list(pending)
            self.save_project(touch_updated=True)
            return ref, pending

    def open_or_create_project_target(self, target: str | Path) -> tuple[ProjectRef, list[Path]]:
        """Resolve `--project <nome_ou_caminho>` vindo da CLI."""
        raw = str(target).strip()
        p = Path(raw).expanduser()

        # 1. Caminho existente no disco
        if p.exists():
            return self.open_project_path(p)

        # 2. Correspondência exata por ID ou nome (case-insensitive) no registro
        with self._lock:
            if raw in self._projects:
                ref = self._projects[raw]
                return ref, self.open_project(ref.id)
            low = raw.lower()
            for ref in self._projects.values():
                if ref.name.lower() == low:
                    return ref, self.open_project(ref.id)

        # 3. Se parece caminho de pasta, cria projeto lá; senão cria projeto gerenciado com esse nome
        if "/" in raw or "\\" in raw or raw.startswith(".") or raw.startswith("~"):
            resolved = p.resolve()
            ref = self.create_project(resolved.name or "Projeto", directory=resolved, switch=True)
            return ref, []

        ref = self.create_project(raw, switch=True)
        return ref, []

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        active_model_path: str | None = _UNSET,
        ui_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if project_id not in self._projects:
                raise KeyError("Projeto não encontrado.")
            ref = self._projects[project_id]
            content_changed = False

            if name is not None:
                clean = name.strip()
                if not clean:
                    raise ValueError("O nome do projeto não pode ficar vazio.")
                if clean != ref.name:
                    ref.name = clean
                    content_changed = True
            if description is not None:
                clean_desc = description.strip()
                if clean_desc != ref.description:
                    ref.description = clean_desc
                    content_changed = True

            if project_id == self._active_project_id:
                if active_model_path is not _UNSET:
                    self.active_model_path = active_model_path
                if ui_state is not None:
                    self.ui_state.update(ui_state)
                self.save_project(touch_updated=content_changed)
            else:
                manifest_path = ref.path / PROJECT_MANIFEST
                manifest = read_json_safe(manifest_path)
                if manifest is not None:
                    manifest["name"] = ref.name
                    manifest["description"] = ref.description
                    if content_changed:
                        ref.updated_at = time.time()
                        manifest["updated_at"] = ref.updated_at
                    atomic_write_json(manifest_path, manifest)
                self._save_registry()

            return inspect_project_summary(ref, active_project_id=self._active_project_id)

    def duplicate_project(
        self,
        project_id: str,
        new_name: str | None = None,
        *,
        switch: bool = True,
    ) -> tuple[ProjectRef, list[Path]]:
        with self._lock:
            if switch and self.has_active_jobs():
                raise RuntimeError("Aguarde a tarefa atual terminar antes de trocar de projeto.")
            if project_id not in self._projects:
                raise KeyError("Projeto não encontrado.")
            if project_id == self._active_project_id:
                self.save_project(touch_updated=False)

            src_ref = self._projects[project_id]
            src_dir = src_ref.path
            if not src_dir.exists():
                raise FileNotFoundError(f"Pasta do projeto original não encontrada: {src_dir}")

            dup_name = (new_name or f"{src_ref.name} (cópia)").strip()
            new_id = f"proj_{uuid.uuid4().hex[:8]}"
            dst_dir = self._unique_managed_dir(dup_name, new_id)
            ensure_project_dirs(dst_dir)

            # Copia faixas locais e caches rápidos (omite renders grandes para duplicação leve)
            for sub in ("uploads", "demo_tracks", "cache/waveforms", "cache/analyses"):
                s = src_dir / sub
                d = dst_dir / sub
                if s.exists():
                    shutil.copytree(s, d, dirs_exist_ok=True)
            src_reviews = src_dir / "reviews"
            if src_reviews.exists():
                dst_reviews = dst_dir / "reviews"
                dst_reviews.mkdir(parents=True, exist_ok=True)
                for item in src_reviews.iterdir():
                    if item.is_file() and item.suffix.lower() in (".json", ".md"):
                        try:
                            shutil.copy2(item, dst_reviews / item.name)
                        except OSError:
                            pass

            src_manifest = read_json_safe(src_dir / PROJECT_MANIFEST) or {}
            remap_prefixes = [
                (src_dir / "uploads", dst_dir / "uploads"),
                (src_dir / "demo_tracks", dst_dir / "demo_tracks"),
                (src_dir / "cache", dst_dir / "cache"),
            ]

            # Rebase das faixas
            new_tracks: list[dict[str, Any]] = []
            for item in src_manifest.get("tracks", []):
                if not isinstance(item, dict):
                    continue
                old_audio = from_stored_path(item.get("path"), item.get("rel_path"), src_dir)
                if old_audio is None:
                    continue
                old_tid = str(item.get("track_id") or self._make_track_id(old_audio))
                new_audio = old_audio
                for src_pref, dst_pref in remap_prefixes:
                    if is_within(old_audio, src_pref):
                        new_audio = (dst_pref / old_audio.relative_to(src_pref)).resolve()
                        break
                new_tid = self._make_track_id(new_audio)
                if new_tid != old_tid:
                    old_wf = dst_dir / "cache" / "waveforms" / f"{old_tid}.json"
                    new_wf = dst_dir / "cache" / "waveforms" / f"{new_tid}.json"
                    if old_wf.exists() and not new_wf.exists():
                        shutil.copy2(old_wf, new_wf)
                    old_ac = dst_dir / "cache" / "analyses" / f"{old_tid}.analysis.json"
                    new_ac = dst_dir / "cache" / "analyses" / f"{new_tid}.analysis.json"
                    if old_ac.exists() and not new_ac.exists():
                        shutil.copy2(old_ac, new_ac)
                abs_p, rel_p = to_stored_path(new_audio, dst_dir)

                old_ana = from_stored_path(item.get("analysis_json"), item.get("analysis_rel_path"), src_dir)
                ana_abs: str | None = None
                ana_rel: str | None = None
                if old_ana is not None:
                    new_ana = old_ana
                    for src_pref, dst_pref in remap_prefixes:
                        if is_within(old_ana, src_pref):
                            new_ana = (dst_pref / old_ana.relative_to(src_pref)).resolve()
                            break
                    ana_abs, ana_rel = to_stored_path(new_ana, dst_dir)

                new_tracks.append({
                    "track_id": new_tid,
                    "path": abs_p,
                    "rel_path": rel_p,
                    "analysis_json": ana_abs,
                    "analysis_rel_path": ana_rel,
                })

            # Rebase do mix.yaml se existir
            new_plan_file: str | None = None
            src_plan_file = src_manifest.get("plan_file")
            if isinstance(src_plan_file, str) and src_plan_file:
                cand = Path(src_plan_file).expanduser()
                src_plan_path = cand.resolve() if cand.is_absolute() else (src_dir / cand).resolve()
                if src_plan_path.exists():
                    try:
                        plan = load_mixplan(src_plan_path)
                        rebased = rebase_mixplan_paths(
                            plan,
                            old_base_dir=src_plan_path.parent.resolve(),
                            new_base_dir=dst_dir,
                            remap_prefixes=remap_prefixes,
                        )
                        save_mixplan(rebased, dst_dir / "mix.yaml")
                        new_plan_file = "mix.yaml"
                    except Exception:
                        pass

            now = time.time()
            new_ref = ProjectRef(
                id=new_id,
                name=dup_name,
                path=dst_dir,
                description=src_ref.description,
                created_at=now,
                updated_at=now,
                last_opened_at=now,
                is_managed=True,
            )
            src_stats = src_manifest.get("stats") if isinstance(src_manifest.get("stats"), dict) else {}
            new_manifest = {
                "schema_version": PROJECT_SCHEMA_VERSION,
                "id": new_ref.id,
                "name": new_ref.name,
                "description": new_ref.description,
                "created_at": now,
                "updated_at": now,
                "tracks": new_tracks,
                "plan_file": new_plan_file,
                "active_model_path": src_manifest.get("active_model_path"),
                "ui": dict(src_manifest.get("ui") or {}),
                "stats": {
                    "track_count": len(new_tracks),
                    "has_plan": new_plan_file is not None,
                    "transition_count": int(src_stats.get("transition_count") or 0) if new_plan_file else 0,
                    "estimated_duration_sec": src_stats.get("estimated_duration_sec") if new_plan_file else None,
                    "has_render": False,
                    "review_score": src_stats.get("review_score"),
                },
                "last_render": None,
                "last_review": src_manifest.get("last_review"),
                "fx_preview": None,
                "transition_auditions": {},
            }
            atomic_write_json(dst_dir / PROJECT_MANIFEST, new_manifest)

            self._projects[new_ref.id] = new_ref
            if switch:
                pending = self.open_project(new_ref.id)
                return new_ref, pending
            self._save_registry()
            return new_ref, []

    def delete_project(self, project_id: str, *, delete_files: bool = False) -> tuple[ProjectRef, list[Path]]:
        with self._lock:
            if self.has_active_jobs():
                raise RuntimeError("Aguarde a tarefa atual terminar antes de remover um projeto.")
            if project_id not in self._projects:
                raise KeyError("Projeto não encontrado.")

            ref = self._projects[project_id]
            if delete_files:
                can_delete = (
                    ref.is_managed
                    and is_within(ref.path, self.projects_dir)
                    and ref.path.resolve() != self.projects_dir.resolve()
                )
                if not can_delete:
                    raise ValueError(
                        "Por segurança, pastas externas são apenas removidas da lista e não apagadas do disco."
                    )

            self._projects.pop(project_id)
            if delete_files and ref.path.exists():
                shutil.rmtree(ref.path, ignore_errors=True)

            pending: list[Path] = []
            if self._active_project_id == project_id:
                self._active_project_id = None
                self._open_fallback_or_create()
                pending = list(self.pending_analysis_paths)
            else:
                self._save_registry()
            return self.active_project, pending

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [
                inspect_project_summary(ref, active_project_id=self._active_project_id)
                for ref in self._projects.values()
            ]
            items.sort(key=lambda it: (it["is_active"], it["last_opened_at"], it["updated_at"]), reverse=True)
            return items

    def active_project_summary(self) -> dict[str, Any]:
        with self._lock:
            ref = self.active_project
            summary = inspect_project_summary(ref, active_project_id=self._active_project_id)
            # Reflete estatísticas em tempo real do estado em memória
            live = self._build_project_stats()
            summary.update(live)
            summary["name"] = ref.name
            summary["description"] = ref.description
            summary["updated_at"] = ref.updated_at
            summary["last_opened_at"] = ref.last_opened_at
            return summary

    def dismiss_missing_files(self) -> None:
        with self._lock:
            self.missing_files.clear()

    # --- Faixas, Waveforms, Arquivos permitidos e Modelos ---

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
            return is_within(resolved, self.workspace_dir)

    def upsert_track(self, path: Path, analysis: TrackAnalysis, analysis_json: Path | None = None) -> TrackRecord:
        resolved = path.resolve()
        tid = self._make_track_id(resolved)
        with self._lock:
            existing = self._tracks.get(tid)
            waveform = existing.waveform if existing else load_waveform_cache(self.workspace_dir, tid)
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

    def set_track_waveform(self, rec: TrackRecord, wf: dict[str, list[float]]) -> None:
        with self._lock:
            rec.waveform = wf
            save_waveform_cache(self.workspace_dir, rec.track_id, wf)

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
        search_dirs = [self.models_dir, self.workspace_dir / "models", Path.cwd()]
        if not self._explicit_workspace:
            search_dirs.append(Path.cwd() / ".automix-gui" / "models")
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

"""Servidor FastAPI do AutoMix Studio — REST API, streaming de áudio com Range e SPA estática."""

from __future__ import annotations

import copy
import importlib.util
import math
import random
import shutil
import time
import urllib.parse
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import librosa
import numpy as np
import torch
import yaml
from fastapi import Body, FastAPI, File, Header, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..analysis import AnalysisBackend, load_audio, strong_weak_beat_alignment_score
from ..cancellation import OperationCancelled, raise_if_cancelled
from ..domain import (
    CREATIVITY_LEVELS,
    EFFECT_KINDS,
    MIX_MODES,
    TRANSITION_STYLES,
    AutomationCurves,
    BeatCut,
    BeatGrid,
    EffectSpec,
    LoopSpec,
    MasterConfig,
    MixPlan,
    MusicalKey,
    TempoRamp,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
    harmonic_compatibility,
    tiv_beatwise_similarity,
)
from ..dsp import apply_track_effects, design_lr4_3band, extract_segment, normalize_loudness, true_peak_limiter
from ..io import dump_mixplan, load_mixplan, save_mixplan
from ..ml import (
    ReviewedTransition,
    append_reviewed_transitions,
    build_transition_context,
    evaluate_curves,
    evaluate_transition_curves,
    optimize_transition_ddsp,
    rule_style_for_window,
)
from ..ml.style_learner import FEATURES_VERSION as STYLE_FEATURES_VERSION
from ..ml.style_learner import N_FEATURES as STYLE_N_FEATURES
from ..ml.style_learner import transition_features
from ..planner import AutoMixPlanner, PlanOptions, find_best_loop_in, find_best_loop_out
from ..planner.auto import engine_style_for_window
from ..planner.cue_selector import _track_drops
from ..render import (
    TimelinePart,
    analyze_or_load,
    assemble_timeline,
    build_tracklist_and_cue,
    extract_transitions_preview_audio,
    prepare_deck,
    render_diagnostic_sheet,
    render_mix,
    render_solo_part,
    render_transition,
    resolve_tempo_scale,
    save_audio,
)
from ..reviewer import (
    ComposeFailed,
    ComposeOptions,
    ReviewOptions,
    ReviewResult,
    audit_mix_plan,
    compose_mix_plan,
    composed_transitions_for_training,
    delete_saved_gemini_key,
    delete_saved_review,
    get_llm_status,
    list_saved_reviews,
    load_saved_review,
    record_review_for_training,
    resolve_model_id,
    review_mix_plan,
    reviewed_transitions_from_result,
    save_compose_failure_archive,
    save_gemini_key,
    save_review_archive,
)
from ..reviewer.session import default_fx_for_style
from .messages import (
    AB_TEST_EXHAUSTED,
    MIX_REPLACED,
    OTHER_PLAN_CHANGES,
    PENDING_REVIEW_CONFLICT_409,
    PLAN_CHANGED_409,
    PLAN_STALE_412,
    STYLE_TITLES,
    ab_test_step,
    compose_step,
    describe_plan_changes,
    format_duration,
    plural,
    render_step,
    review_conflict,
    review_done,
    review_step,
)
from .projects import is_within, rebase_mixplan_paths
from .state import _UNSET, AUDIO_EXTS, Job, StudioState, compute_rgb_waveform, generate_demo_tracks

# Cabeçalho `If-Match` opcional nas mutações do plano (RFC 9110 §13.1.1). Sem ele a mudança é aceita como
# antes; com um ETag que não é mais o atual, a resposta é 412. O servidor não exige o cabeçalho (sem 428).
IfMatch = Annotated[str | None, Header(alias="If-Match")]


def _if_match_matches(header: str, current_etag: str | None) -> bool:
    """Avalia `If-Match` com a comparação FORTE: ETags fracos (`W/...`) nunca casam."""
    value = header.strip()
    if value == "*":
        return current_etag is not None
    if current_etag is None:
        return False
    for raw in value.split(","):
        tag = raw.strip()
        if tag and not tag.startswith("W/") and tag == current_etag:
            return True
    return False


# --- Schemas Pydantic ---


class ImportTracksRequest(BaseModel):
    paths: list[str]
    reanalyze: bool = False
    use_stems: bool = False
    no_neural: bool = True  # librosa por padrão é imediato; neural opcional
    # auto = Apple MusicUnderstanding (macOS 27+) quando disponível, senão o caminho antigo
    analysis_backend: AnalysisBackend = "auto"


class AutoPlanRequest(BaseModel):
    track_ids: list[str] | None = None
    energy_arc: str = "warmup_peak_cooldown"
    mix_mode: str = "club"
    creativity: str = "club"
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    transition_beats: int | None = None
    allow_pitch_shift: bool = True
    use_stems: bool = False
    add_track_fx: bool = True
    allow_loops: bool = True
    allow_cuts: bool = True
    allow_mashups: bool = True
    ddsp_steps: int = Field(default=100, ge=10, le=500)
    model_path: str | None = None  # ignorado: o app usa o modelo embutido (a CLI ainda aceita `--model`)
    auto_review: bool = False
    review_model: str | None = None
    review_api_key: str | None = None
    save_review_api_key: bool = False
    review_instructions: str | None = None
    review_allow_reorder: bool = True
    review_audio_audit: bool = False
    review_audio_listen: bool = False
    review_max_turns: int = Field(default=10, ge=1, le=20)
    # Quem monta o mix: o motor AutoMix ("engine") ou a IA ("llm", que usa `review_model`/`review_api_key`/
    # `review_instructions` e sempre termina com o ajuste da revisão, sem reordenar)
    planner: Literal["engine", "llm"] = "engine"
    compose_max_turns: int = Field(default=8, ge=2, le=20)


class ReviewPlanRequest(BaseModel):
    model_id: str | None = None
    api_key: str | None = None
    save_api_key: bool = False
    max_turns: int = Field(default=10, ge=1, le=20)
    ddsp_steps: int = Field(default=120, ge=30, le=300)
    allow_reorder: bool = True
    allow_audio_audit: bool = True
    include_diagnostic_image: bool = False
    include_transition_audio: bool = False
    user_instructions: str | None = None


class SaveGeminiKeyRequest(BaseModel):
    api_key: str


class LoadPlanRequest(BaseModel):
    path: str


class SavePlanRequest(BaseModel):
    path: str | None = None


class UpdateYamlRequest(BaseModel):
    yaml_text: str


class UpdateTrackEntryRequest(BaseModel):
    cue_in: int | None = None
    cue_out: int | None = None
    pitch_shift_semitones: int | None = None
    gain_db: float | None = None
    fx: list[dict[str, Any]] | None = None
    loops: list[dict[str, Any]] | None = None
    cuts: list[dict[str, Any]] | None = None


class ReorderTracksRequest(BaseModel):
    order: list[str]  # lista de TrackEntry.id na nova ordem


class UpdateTransitionRequest(BaseModel):
    style: str | None = None
    beats: int | None = Field(default=None, ge=2, le=128)
    tempo_ramp: str | None = None
    use_stems: bool | None = None
    stem_mode: str | None = None
    fx_out: dict[str, Any] | None = None
    fx_in: dict[str, Any] | None = None
    loop_a: dict[str, Any] | None = None
    loop_b: dict[str, Any] | None = None
    clear_fx_out: bool = False
    clear_fx_in: bool = False
    clear_loop_a: bool = False
    clear_loop_b: bool = False
    curves: dict[str, list[float]] | None = None
    template: str | None = None  # "equal_power" | "bass_swap"


class OptimizeTransitionRequest(BaseModel):
    steps: int = Field(default=120, ge=20, le=500)
    style: str | None = None


class RenderMixRequest(BaseModel):
    output_path: str | None = None
    format: str = "wav"  # wav | flac | mp3 | m4a
    include_preview: bool = True
    target_lufs: float | None = None
    true_peak_db: float | None = None


class FxPreviewRequest(BaseModel):
    track_id: str
    kind: str
    at_beat: float
    duration_beats: float = Field(default=8.0, gt=0.25, le=128.0)
    params: dict[str, Any] = Field(default_factory=dict)
    margin_beats: float = Field(default=6.0, ge=1.0, le=32.0)


class FxApplyToPlanRequest(BaseModel):
    track_id: str
    kind: str
    at_beat: float
    duration_beats: float = Field(default=8.0, gt=0.25, le=128.0)
    params: dict[str, Any] = Field(default_factory=dict)


class FxExportRequest(BaseModel):
    track_id: str
    kind: str
    at_beat: float
    duration_beats: float = Field(default=8.0, gt=0.25, le=128.0)
    params: dict[str, Any] = Field(default_factory=dict)
    output_path: str | None = None
    lufs: float = -14.0


class ApplyPendingReviewRequest(BaseModel):
    overwrite: bool = False  # aplica mesmo com mudanças do usuário depois do início da revisão


class AbTestStartRequest(BaseModel):
    exclude_styles: list[str] = Field(default_factory=list)


class AbVoteRequest(BaseModel):
    choice: str  # "a" | "b" | "same" | "neither"
    preferred_style: str | None = None  # com "neither": o estilo que o usuário usaria nesta transição
    # Com "neither": só revela o que era cada versão e espera o estilo que o usuário usaria (ou "pular"),
    # sem gravar ainda. O próximo voto deste teste tem de ser "neither" (com ou sem `preferred_style`).
    ask_preferred: bool = False


class CreateProjectRequest(BaseModel):
    name: str
    directory: str | None = None
    description: str = ""


class OpenProjectPathRequest(BaseModel):
    path: str
    name: str | None = None


class UpdateProjectRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    active_model_path: str | None = None
    clear_active_model: bool = False
    ui_state: dict[str, Any] | None = None


class DuplicateProjectRequest(BaseModel):
    name: str | None = None
    switch: bool = True


# --- Helpers de serialização ---


def _collect_audio_paths(raw_paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Caminho não encontrado: {p}")
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
            found.extend(files)
        elif p.suffix.lower() in AUDIO_EXTS:
            found.append(p)
    unique = list(dict.fromkeys(f.resolve() for f in found))
    if not unique:
        raise ValueError("Nenhum arquivo de áudio suportado (.wav, .mp3, .flac, .m4a, .ogg, .aiff) encontrado.")
    return unique


def _audio_url_for_track(track_id: str) -> str:
    return f"/api/audio/track/{urllib.parse.quote(track_id)}"


def _rel_artifact_path(path: Path, workspace_dir: Path) -> str:
    return path.resolve().relative_to(workspace_dir.resolve()).as_posix()


def _audio_url_for_artifact(path: Path, workspace_dir: Path, project_id: str | None = None) -> str:
    rel = _rel_artifact_path(path, workspace_dir)
    ts = int(path.stat().st_mtime * 1000) if path.exists() else int(time.time() * 1000)
    if project_id:
        return f"/api/audio/artifact/{urllib.parse.quote(rel)}?p={urllib.parse.quote(project_id)}&v={ts}"
    return f"/api/audio/artifact/{urllib.parse.quote(rel)}?v={ts}"


def _resolve_plan_file(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p.resolve()
    return (base_dir / p).resolve()


def _serialize_plan(state: StudioState) -> dict[str, Any] | None:
    plan, version = state.snapshot_plan()
    if plan is None:
        return None

    base_dir = state.plan_base_dir
    track_entries: list[dict[str, Any]] = []
    entry_map: dict[str, dict[str, Any]] = {}

    for idx, t in enumerate(plan.tracks):
        rec = state.find_track_by_path(t.file, base_dir=base_dir)
        resolved = _resolve_plan_file(t.file, base_dir)
        if resolved.exists():
            state.register_allowed_file(resolved)

        if rec is not None:
            grid = rec.analysis.grid
            cue_in_sec = grid.time(t.cue_in)
            cue_out_sec = grid.time(t.cue_out)
            cut_sec = sum(max(0.0, grid.time(c.end_beat) - grid.time(c.start_beat)) for c in t.cuts)
            loop_sec = sum(lp.extra_beats * grid.period for lp in t.loops)
            playable_sec = max(0.0, cue_out_sec - cue_in_sec - cut_sec + loop_sec)
            total_sec = rec.analysis.duration
            total_beats = len(grid)
            sections = [s.to_dict() for s in rec.analysis.sections]
            loop_candidates = [lc.to_dict() for lc in rec.analysis.loop_candidates[:6]]
            highlights = [hl.to_dict() for hl in rec.analysis.highlights[:4]]
            drop = rec.analysis.drop
            drops = _track_drops(rec.analysis)
            energy = round(rec.analysis.mean_energy, 3)
            audio_url = _audio_url_for_track(rec.track_id)
            track_id = rec.track_id
        else:
            beat_sec = 60.0 / max(1.0, t.bpm)
            cue_in_sec = t.cue_in * beat_sec
            cue_out_sec = t.cue_out * beat_sec
            playable_sec = max(0.0, t.effective_beats * beat_sec)
            total_sec = max(cue_out_sec, (t.cue_out + 8) * beat_sec)
            total_beats = t.cue_out + 8
            sections = []
            loop_candidates = []
            highlights = []
            drop = None
            drops = []
            energy = 0.65
            audio_url = f"/api/audio/path?path={urllib.parse.quote(str(resolved))}"
            track_id = None

        item = {
            "index": idx,
            "id": t.id,
            "track_id": track_id,
            "name": resolved.stem,
            "filename": resolved.name,
            "file": t.file,
            "resolved_path": str(resolved),
            "audio_url": audio_url,
            "bpm": round(t.bpm, 2),
            "key": t.key,
            "lufs": round(t.lufs, 2),
            "cue_in": t.cue_in,
            "cue_out": t.cue_out,
            "cue_in_sec": round(cue_in_sec, 3),
            "cue_out_sec": round(cue_out_sec, 3),
            "duration_sec": round(total_sec, 3),
            "playable_sec": round(playable_sec, 3),
            "total_beats": total_beats,
            "pitch_shift_semitones": t.pitch_shift_semitones,
            "gain_db": round(t.gain_db, 2),
            "fx": [fx.to_dict() for fx in t.fx],
            "loops": [lp.to_dict() for lp in t.loops],
            "cuts": [c.to_dict() for c in t.cuts],
            "sections": sections,
            "loop_candidates": loop_candidates,
            "highlights": highlights,
            "drop": drop,
            "drops": drops,
            "mean_energy": energy,
        }
        track_entries.append(item)
        entry_map[t.id] = item

    transitions: list[dict[str, Any]] = []
    for idx, tr in enumerate(plan.transitions):
        ta = entry_map[tr.from_id]
        tb = entry_map[tr.to_id]
        bpm_b_eff = float(tb["bpm"]) * resolve_tempo_scale(float(ta["bpm"]), float(tb["bpm"]))
        ramp = TempoRamp(
            bpm_start=float(ta["bpm"]),
            bpm_end=bpm_b_eff,
            beats=float(tr.beats),
            curve=tr.tempo_ramp,
        )
        try:
            ka = MusicalKey.parse(ta["key"]).transpose(int(ta["pitch_shift_semitones"]))
            kb = MusicalKey.parse(tb["key"]).transpose(int(tb["pitch_shift_semitones"]))
            hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)
            relation = hm.relation
            compat_score = hm.score
        except Exception:
            relation = "unknown"
            compat_score = float(tr.metrics.get("camelot_compat", 0.5))

        curves = tr.curves or AutomationCurves.equal_power(33)
        audition = state.transition_auditions.get(idx)
        transitions.append({
            "index": idx,
            "from_id": tr.from_id,
            "to_id": tr.to_id,
            "from_name": ta["name"],
            "to_name": tb["name"],
            "from_track_id": ta["track_id"],
            "to_track_id": tb["track_id"],
            "bpm_a": ta["bpm"],
            "bpm_b": tb["bpm"],
            "key_a": ta["key"],
            "key_b": tb["key"],
            "cue_in_a": ta["cue_in"],
            "cue_out_a": ta["cue_out"],
            "total_beats_a": ta["total_beats"],
            "cue_in_b": tb["cue_in"],
            "cue_out_b": tb["cue_out"],
            "total_beats_b": tb["total_beats"],
            "style": tr.style,
            "beats": tr.beats,
            "duration_sec": round(ramp.duration, 3),
            "tempo_ramp": tr.tempo_ramp,
            "use_stems": tr.use_stems,
            "stem_mode": tr.stem_mode,
            "fx_out": tr.fx_out.to_dict() if tr.fx_out else None,
            "fx_in": tr.fx_in.to_dict() if tr.fx_in else None,
            "loop_a": tr.loop_a.to_dict() if tr.loop_a else None,
            "loop_b": tr.loop_b.to_dict() if tr.loop_b else None,
            "curves": curves.to_dict(),
            "metrics": {k: round(float(v), 4) for k, v in tr.metrics.items()},
            "camelot_relation": relation,
            "camelot_score": round(compat_score, 3),
            "audition": audition,
        })

    # Estima duração total do set
    total_set_sec = sum(t["playable_sec"] for t in track_entries) - sum(tr["duration_sec"] for tr in transitions)

    return {
        "version": version,
        "etag": StudioState.etag_for(version),
        "plan_path": str(state.plan_path) if state.plan_path else None,
        "master": {
            "sample_rate": plan.master.sample_rate,
            "target_lufs": round(plan.master.target_lufs, 2),
            "true_peak_db": round(plan.master.true_peak_db, 2),
            "energy_arc": plan.master.energy_arc,
            "mix_mode": plan.master.mix_mode,
            "creativity": plan.master.creativity,
            "crossover_low_hz": round(plan.master.crossover_low_hz, 1),
            "crossover_high_hz": round(plan.master.crossover_high_hz, 1),
        },
        "tracks": track_entries,
        "transitions": transitions,
        "notes": list(plan.notes),
        "estimated_duration_sec": round(max(0.0, total_set_sec), 2),
        "yaml": dump_mixplan(plan),
        **state.history_status(),
    }


def _evaluate_transition_metrics(
    state: StudioState,
    plan: MixPlan,
    idx: int,
    curves: AutomationCurves,
    style: str,
    beats: int,
) -> dict[str, float]:
    """Recalcula métricas psicoacústicas DDSP em tempo real para uma transição editada."""
    tr_a = plan.tracks[idx]
    tr_b = plan.tracks[idx + 1]
    rec_a = state.find_track_by_path(tr_a.file, state.plan_base_dir)
    rec_b = state.find_track_by_path(tr_b.file, state.plan_base_dir)
    if rec_a is None or rec_b is None:
        return dict(plan.transitions[idx].metrics)

    ka = rec_a.analysis.key.transpose(tr_a.pitch_shift_semitones)
    kb = rec_b.analysis.key.transpose(tr_b.pitch_shift_semitones)
    hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)

    ctx = build_transition_context(
        rec_a.analysis.profile,
        rec_b.analysis.profile,
        cue_out_a=tr_a.cue_out,
        cue_in_b=tr_b.cue_in,
        n_beats=beats,
        bpm_a=tr_a.bpm,
        bpm_b=tr_b.bpm,
        camelot_score=hm.score,
        n_points=len(curves.u),
    )
    terms = evaluate_curves(ctx, curves, style=style)  # type: ignore[arg-type]
    base_terms = evaluate_curves(ctx, AutomationCurves.equal_power(len(curves.u)), style=style)  # type: ignore[arg-type]
    base_tot = max(1e-6, base_terms["total"])
    imp_pct = (base_tot - terms["total"]) / base_tot * 100.0
    voc_ov = float(torch.mean(ctx.vocal_a * ctx.vocal_b).item())
    harm_clash = float(torch.mean(ctx.tonnetz_dist).item())

    return {
        "camelot_compat": round(hm.score, 4),
        "vocal_overlap": round(voc_ov, 4),
        "harmonic_clash": round(harm_clash, 4),
        "ddsp_loss": round(terms["total"], 4),
        "ddsp_bass_clash": round(terms["bass_clash"], 4),
        "ddsp_loudness": round(terms.get("loudness", 0.0), 4),
        "ddsp_vocal_clash": round(terms.get("vocal_clash", 0.0), 4),
        "ddsp_improvement_pct": round(imp_pct, 2),
    }


def _compute_mel_matrix(audio: np.ndarray, sr: int, n_mels: int = 56, max_cols: int = 160) -> list[list[float]]:
    """Calcula espectrograma Mel normalizado [0, 1] compacto para renderização fluida em Canvas."""
    mono = 0.5 * (audio[0] + audio[1])
    if mono.shape[0] < 512:
        return []
    hop = max(256, int(math.ceil(mono.shape[0] / float(max_cols))))
    mel = librosa.feature.melspectrogram(y=mono, sr=sr, n_fft=2048, hop_length=hop, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Normaliza de [-72 dB, 0 dB] para [0, 1]
    norm = np.clip((mel_db + 72.0) / 72.0, 0.0, 1.0)
    return [[round(float(v), 3) for v in row] for row in norm]


def create_app(state: StudioState | None = None) -> FastAPI:
    studio = state or StudioState()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        # Encerramento: pede o cancelamento das tarefas e espera cada uma chegar a um ponto seguro
        studio.jobs.shutdown(timeout=10.0)

    app = FastAPI(
        title="AutoMix Studio API",
        version=__version__,
        docs_url="/api/docs",
        lifespan=_lifespan,
    )
    app.state.studio = studio

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _analyze_paths_job(
        job: Job,
        paths: list[Path],
        *,
        reanalyze: bool = False,
        use_stems: bool = False,
        prefer_neural: bool = False,
        analysis_backend: AnalysisBackend = "auto",
    ) -> dict[str, Any]:
        added: list[dict[str, Any]] = []
        total = len(paths)
        for idx, p in enumerate(paths):
            if job.should_cancel():
                studio.save_project()  # as músicas já analisadas ficam gravadas no projeto
                raise_if_cancelled(job.should_cancel)
            studio.jobs.update(
                job,
                progress=idx / max(1, total) * 0.92,
                message=f"Analisando música {idx + 1} de {total}: {p.name}…",
                log=f"[{idx + 1}/{total}] Analisando espectro, batidas e harmonia de {p.name}",
            )
            ana, jpath = analyze_or_load(
                p,
                cache_json=not reanalyze,
                prefer_neural_beats=prefer_neural,
                use_stems=use_stems,
                analysis_backend=analysis_backend,
            )
            if job.should_cancel():
                studio.save_project()
                raise_if_cancelled(job.should_cancel)
            rec = studio.upsert_track(p, ana, jpath)
            if rec.waveform is None:
                studio.set_track_waveform(rec, compute_rgb_waveform(p, n_bins=420))
            added.append(rec.summary_dict())
            studio.jobs.update(
                job,
                progress=(idx + 1) / max(1, total) * 0.95,
                log=(
                    f"  ✓ {p.name}: {ana.bpm:.1f} BPM | {ana.key.camelot} ({ana.key.short_name}) | "
                    f"{ana.lufs:.1f} LUFS | drop={ana.drop}"
                ),
            )
        if job.should_cancel():
            studio.save_project()
            raise_if_cancelled(job.should_cancel)
        studio.pending_analysis_paths = []
        studio.save_project()
        studio.jobs.update(job, message=plural(len(added), "música analisada", "músicas analisadas"))
        return {"tracks": added}

    # --- Concorrência: validador do plano (ETag / If-Match) e compare-and-set ---

    def _require_if_match(if_match: str | None) -> None:
        """412 quando o cliente manda `If-Match` com um ETag do plano que não é mais o atual."""
        if if_match is not None and not _if_match_matches(if_match, studio.plan_etag()):
            raise HTTPException(status_code=412, detail={"message": PLAN_STALE_412, "etag": studio.plan_etag()})

    def _begin_plan_edit(if_match: str | None) -> tuple[MixPlan | None, int]:
        """Confere `If-Match` e lê `(plano, versão)` juntos, sob o lock."""
        with studio._lock:
            _require_if_match(if_match)
            return studio.snapshot_plan()

    def _commit_plan_edit(
        candidate: MixPlan,
        base_version: int,
        *,
        clear_auditions: Iterable[int] | None = None,
        undo_label: str = "Edição no mix",
    ) -> None:
        """Grava `candidate` só se o plano ainda está na versão lida (senão 409, nada é gravado).

        Conferir e gravar acontecem na mesma seção crítica: é o que torna o compare-and-set válido.
        `clear_auditions=None` apaga todas as prévias de transição.
        """
        with studio._lock:
            if studio.plan_version != base_version:
                raise HTTPException(
                    status_code=409, detail={"message": PLAN_CHANGED_409, "etag": studio.plan_etag()},
                )
            if studio.plan is not None:
                studio.push_undo(studio.plan, undo_label)
            studio.plan = candidate
            if clear_auditions is None:
                studio.transition_auditions.clear()
            else:
                for i in clear_auditions:
                    studio.transition_auditions.pop(i, None)
            dest = studio.plan_path or (studio.workspace_dir / "mix.yaml")
            save_mixplan(candidate, dest)
            studio.plan_path = dest
            studio.save_project()

    def _pending_review_summary() -> dict[str, Any] | None:
        with studio._lock:
            pending = studio.pending_review
            if pending is None:
                return None
            current, version = studio.snapshot_plan()
            if current is None:
                changes = ["O mix atual foi removido."]
            elif pending.get("base_version") == version or dump_mixplan(current) == dump_mixplan(pending["base_plan"]):
                changes = []
            else:
                changes = describe_plan_changes(pending["base_plan"], current) or [OTHER_PLAN_CHANGES]
            return {"review": pending["review"], "created_at": pending.get("created_at"), "user_changes": changes}

    def _finish_review(
        job: Job,
        rev: ReviewResult,
        *,
        base_plan: MixPlan,
        base_version: int,
        base_dir: Path,
        lead: str = "Revisão pronta",
        training_examples: list[ReviewedTransition] | None = None,
        composition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Aplica a revisão só se ninguém mudou o plano desde que ela começou; senão guarda como pendente.

        Optimistic Offline Lock: a versão lida no início é conferida e o plano é trocado na mesma seção
        crítica. A revisão trabalhou numa cópia; aplicar por cima de um plano mudado perderia as edições.

        `training_examples` substitui os exemplos de treino tirados da revisão (modo "Criar com IA": a
        comparação é a escolha final da IA × o que o AutoMix escolheria). `composition` vai junto no arquivo.
        """
        with studio._lock:
            raise_if_cancelled(job.should_cancel)  # obrigatório antes de aplicar qualquer resultado
            is_conflict = studio.plan_version != base_version
            dest = studio.plan_path or (studio.workspace_dir / "mix.yaml")
            try:
                json_path, _ = save_review_archive(
                    rev,
                    studio.workspace_dir / "reviews",
                    extra_meta={
                        "conflict": is_conflict,
                        "project_id": studio.active_project.id,
                        "project_name": studio.active_project.name,
                        "plan_path": str(dest),
                        **({"composition": composition} if composition is not None else {}),
                    },
                )
                studio.jobs.update(job, log=f"✓ Output completo do LLM salvo em {json_path}")
            except Exception as exc:
                studio.jobs.update(job, log=f"! Não foi possível salvar o output completo da revisão: {exc}")

            review_data = rev.to_dict()
            if composition is not None:
                review_data["composition"] = {
                    k: v for k, v in composition.items() if k not in ("transcript", "progress_logs")
                }
            if not is_conflict:
                review_data["training_examples_saved"] = _record_for_training(job, rev, base_dir, training_examples)
                if studio.plan is not None:
                    studio.push_undo(studio.plan, "Revisão por IA")
                studio.plan = rev.plan
                studio.transition_auditions.clear()
                studio.clear_pending_review()
                save_mixplan(rev.plan, dest)
                studio.plan_path = dest
                studio.last_review = review_data
                studio.save_project()
                studio.jobs.update(
                    job,
                    progress=0.99,
                    message=review_done(rev.verdict, rev.score_before, rev.score_after, len(rev.changes), lead=lead),
                    log=f"✓ Roteiro atualizado salvo em {dest}",
                )
                return {"review": review_data, "plan": _serialize_plan(studio), "conflict": False}

            try:
                examples = (
                    training_examples
                    if training_examples is not None
                    else reviewed_transitions_from_result(rev, base_dir=base_dir)
                )
                deferred = [asdict(ex) for ex in examples]
            except Exception as exc:
                studio.jobs.update(job, log=f"! Não foi possível preparar os exemplos de treino: {exc}")
                deferred = []
            review_data["training_examples_saved"] = 0
            current = studio.plan
            changes = (
                (describe_plan_changes(base_plan, current) or [OTHER_PLAN_CHANGES])
                if current is not None
                else [MIX_REPLACED]
            )
            studio.pending_review = {
                "review": review_data,
                "plan": rev.plan,
                "base_plan": base_plan,
                "base_version": base_version,
                "created_at": time.time(),
                "training_examples": deferred,
            }
            studio.save_project()
            studio.jobs.update(
                job,
                progress=0.99,
                message=review_conflict(len(changes)),
                log="! O mix mudou durante a revisão: resultado guardado como revisão pendente, nada sobrescrito.",
            )
            return {"review": review_data, "conflict": True, "user_changes": changes, "plan": _serialize_plan(studio)}

    def _build_state_snapshot() -> dict[str, Any]:
        return {
            "version": __version__,
            "studio_root": str(studio.studio_root),
            "workspace": str(studio.workspace_dir),
            "project": studio.active_project_summary(),
            "projects": studio.list_projects(),
            "ui_state": dict(studio.ui_state),
            "missing_files": list(studio.missing_files),
            "tracks": [r.summary_dict() for r in studio.list_tracks()],
            "plan": _serialize_plan(studio),
            "last_render": studio.last_render,
            "last_review": studio.last_review,
            "pending_review": _pending_review_summary(),
            "fx_preview": studio.fx_preview,
            "jobs": studio.jobs.list_recent(8),
            # Modelo de estilo embutido (sem treino manual): o que já aprendeu com votos, trocas e revisões
            "learning": _learning_summary(),
        }

    # --- Endpoints de Status, Estado & Projetos ---

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        return {
            "status": "ok",
            "version": __version__,
            "device": device,
            "studio_root": str(studio.studio_root),
            "workspace": str(studio.workspace_dir),
            "active_project_id": studio.active_project.id,
            "has_ffmpeg": _has_ffmpeg(),
            "styles": list(TRANSITION_STYLES),
            "effects": list(EFFECT_KINDS),
            "mix_modes": list(MIX_MODES),
            "creativity_levels": list(CREATIVITY_LEVELS),
            "llm_review": get_llm_status(studio_root=studio.studio_root),
        }

    @app.put("/api/settings/gemini-key")
    def put_gemini_key(req: SaveGeminiKeyRequest) -> dict[str, Any]:
        try:
            save_gemini_key(req.api_key, studio_root=studio.studio_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"llm_review": get_llm_status(studio_root=studio.studio_root)}

    @app.delete("/api/settings/gemini-key")
    def remove_gemini_key() -> dict[str, Any]:
        delete_saved_gemini_key(studio_root=studio.studio_root)
        return {"llm_review": get_llm_status(studio_root=studio.studio_root)}

    @app.get("/api/reviews")
    def list_project_reviews() -> dict[str, Any]:
        reviews_dir = studio.workspace_dir / "reviews"
        return {
            "reviews_dir": str(reviews_dir),
            "reviews": list_saved_reviews(reviews_dir),
        }

    @app.get("/api/reviews/{review_id}")
    def get_project_review(review_id: str) -> dict[str, Any]:
        data = load_saved_review(studio.workspace_dir / "reviews", review_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Output de revisão não encontrado.")
        return data

    @app.delete("/api/reviews/{review_id}")
    def remove_project_review(review_id: str) -> dict[str, Any]:
        if not delete_saved_review(studio.workspace_dir / "reviews", review_id):
            raise HTTPException(status_code=404, detail="Output de revisão não encontrado.")
        return {"deleted": review_id}

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return _build_state_snapshot()

    @app.get("/api/projects")
    def list_projects_endpoint() -> dict[str, Any]:
        return {
            "studio_root": str(studio.studio_root),
            "active_project_id": studio.active_project.id,
            "projects": studio.list_projects(),
        }

    @app.post("/api/projects")
    def create_project_endpoint(req: CreateProjectRequest) -> dict[str, Any]:
        try:
            directory = Path(req.directory).expanduser() if req.directory and req.directory.strip() else None
            studio.create_project(req.name, directory=directory, description=req.description, switch=True)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**_build_state_snapshot(), "job_id": None}

    @app.post("/api/projects/open-path")
    def open_project_path_endpoint(req: OpenProjectPathRequest) -> dict[str, Any]:
        try:
            _, pending = studio.open_project_path(Path(req.path), name=req.name)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job_id = None
        if pending:
            job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, pending))
            job_id = job.id
        return {**_build_state_snapshot(), "job_id": job_id}

    @app.post("/api/projects/active/dismiss-missing")
    def dismiss_missing_files_endpoint() -> dict[str, Any]:
        studio.dismiss_missing_files()
        return {"missing_files": []}

    @app.post("/api/projects/{project_id}/open")
    def open_project_endpoint(project_id: str) -> dict[str, Any]:
        try:
            pending = studio.open_project(project_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        job_id = None
        if pending:
            job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, pending))
            job_id = job.id
        return {**_build_state_snapshot(), "job_id": job_id}

    @app.patch("/api/projects/{project_id}")
    def update_project_endpoint(project_id: str, req: UpdateProjectRequest) -> dict[str, Any]:
        model_arg: Any = _UNSET
        if req.clear_active_model:
            model_arg = None
        elif req.active_model_path is not None:
            model_arg = req.active_model_path
        try:
            summary = studio.update_project(
                project_id,
                name=req.name,
                description=req.description,
                active_model_path=model_arg,
                ui_state=req.ui_state,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"project": summary, "projects": studio.list_projects()}

    @app.post("/api/projects/{project_id}/duplicate")
    def duplicate_project_endpoint(project_id: str, req: DuplicateProjectRequest) -> dict[str, Any]:
        try:
            _, pending = studio.duplicate_project(project_id, new_name=req.name, switch=req.switch)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job_id = None
        if pending:
            job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, pending))
            job_id = job.id
        return {**_build_state_snapshot(), "job_id": job_id}

    @app.delete("/api/projects/{project_id}")
    def delete_project_endpoint(project_id: str, delete_files: bool = Query(default=False)) -> dict[str, Any]:
        try:
            _, pending = studio.delete_project(project_id, delete_files=delete_files)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job_id = None
        if pending:
            job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, pending))
            job_id = job.id
        return {**_build_state_snapshot(), "job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        snap = studio.jobs.get_dict(job_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada.")
        return snap

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Pede o cancelamento cooperativo: a tarefa para no próximo ponto de checagem, sem gravar nada.

        Sob o lock do estúdio: ou o pedido chega antes da tarefa aplicar o resultado (e ela desiste),
        ou depois de aplicado (e ela termina como concluída).
        """
        with studio._lock:
            res = studio.jobs.cancel_snapshot(job_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Tarefa não encontrada.")
        cancelled_now, snap = res
        if not cancelled_now:
            raise HTTPException(status_code=409, detail="Esta tarefa já terminou.")
        return snap

    # --- Endpoints de Biblioteca & Análise ---

    @app.post("/api/tracks/import")
    def import_tracks(req: ImportTracksRequest) -> dict[str, Any]:
        try:
            paths = _collect_audio_paths(req.paths)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = studio.jobs.submit(
            "analyze",
            lambda j: _analyze_paths_job(
                j, paths, reanalyze=req.reanalyze, use_stems=req.use_stems, prefer_neural=not req.no_neural,
                analysis_backend=req.analysis_backend,
            ),
        )
        return {"job_id": job.id, "count": len(paths)}

    @app.post("/api/tracks/upload")
    async def upload_tracks(files: Annotated[list[UploadFile], File()]) -> dict[str, Any]:
        saved_paths: list[Path] = []
        up_dir = studio.workspace_dir / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        for uf in files:
            raw_name = Path(uf.filename or "audio.wav").name
            ext = Path(raw_name).suffix.lower()
            if ext not in AUDIO_EXTS:
                continue
            dest = (up_dir / raw_name).resolve()
            content = await uf.read()
            dest.write_bytes(content)
            saved_paths.append(dest)
        if not saved_paths:
            raise HTTPException(
                status_code=400,
                detail="Nenhum desses arquivos é de áudio. Use .wav, .mp3, .flac, .m4a, .ogg ou .aiff.",
            )
        job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, saved_paths))
        return {"job_id": job.id, "count": len(saved_paths)}

    @app.post("/api/tracks/demo")
    def load_demo_pack() -> dict[str, Any]:
        def _run(job: Job) -> dict[str, Any]:
            studio.jobs.update(
                job,
                progress=0.08,
                message="Criando 4 músicas de exemplo…",
                log="Gerando 4 faixas eletrônicas estéreo 44.1kHz (8A, 9A, 10A, 8A)...",
            )
            paths = generate_demo_tracks(studio.workspace_dir / "demo_tracks", should_cancel=job.should_cancel)
            res = _analyze_paths_job(job, paths, reanalyze=False, use_stems=False, prefer_neural=False)
            n_demo = len(res["tracks"])
            studio.jobs.update(job, message=plural(n_demo, "música de exemplo pronta", "músicas de exemplo prontas"))
            return res

        job = studio.jobs.submit("demo", _run)
        return {"job_id": job.id}

    @app.delete("/api/tracks/{track_id}")
    def delete_track(track_id: str) -> dict[str, Any]:
        if not studio.remove_track(track_id):
            raise HTTPException(status_code=404, detail="Música não encontrada na biblioteca.")
        studio.save_project()
        return {"removed": track_id}

    @app.get("/api/tracks/{track_id}/waveform")
    def get_track_waveform(track_id: str) -> dict[str, Any]:
        rec = studio.get_track(track_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Música não encontrada na biblioteca.")
        if rec.waveform is None:
            studio.set_track_waveform(rec, compute_rgb_waveform(rec.path, n_bins=420))
        a = rec.analysis
        p = a.profile
        return {
            "track_id": rec.track_id,
            "name": rec.name,
            "duration": round(a.duration, 3),
            "bpm": round(a.bpm, 2),
            "key": a.key.camelot,
            "key_name": a.key.name,
            "lufs": round(a.lufs, 2),
            "audio_url": _audio_url_for_track(rec.track_id),
            "waveform": rec.waveform,
            "beats": [round(t, 4) for t in a.grid.times],
            "downbeats": list(a.grid.downbeats),
            "drop": a.drop,
            "drops": _track_drops(a),
            "hits": list(a.hits),
            "risers": [list(r) for r in a.risers],
            "sections": [s.to_dict() for s in a.sections],
            "cue_in_candidates": list(a.cue_in_candidates),
            "cue_out_candidates": list(a.cue_out_candidates),
            "loop_candidates": [lc.to_dict() for lc in a.loop_candidates],
            "highlights": [hl.to_dict() for hl in a.highlights],
            "spectral": {
                "energy": [round(float(x), 3) for x in p.energy_normalized()],
                "vocal": [round(float(x), 3) for x in p.vocal_activity],
                "percussive": [round(float(x), 3) for x in p.percussive_ratio],
                "low_db": [round(float(x), 1) for x in p.low_db],
                "mid_db": [round(float(x), 1) for x in p.mid_db],
                "high_db": [round(float(x), 1) for x in p.high_db],
            },
            # Camada Apple MusicUnderstanding (listas vazias em análises antigas / outros backends)
            "analysis_backend": a.analysis_backend,
            "instruments": {
                "vocal": [round(float(x), 3) for x in p.vocal_activity] if a.drum_activity else [],
                "drum": [round(float(x), 3) for x in a.drum_activity],
                "bass": [round(float(x), 3) for x in a.bass_activity],
                "other": [round(float(x), 3) for x in a.other_activity],
            },
            "pace": [round(float(x), 2) for x in a.pace_by_beat],
            "key_segments": [ks.to_dict() for ks in a.key_segments],
            "phrase_boundaries": list(a.phrase_boundaries),
            "loudness_short_term": [round(float(x), 2) for x in a.loudness_short_term],
        }

    # --- Streaming de Áudio (Range Requests via FileResponse) ---

    @app.get("/api/audio/track/{track_id}")
    def stream_track_audio(track_id: str) -> FileResponse:
        rec = studio.get_track(track_id)
        if rec is None or not rec.path.exists():
            raise HTTPException(
                status_code=404,
                detail="O arquivo desta música não foi encontrado. Ele pode ter sido movido ou apagado.",
            )
        return FileResponse(path=str(rec.path), filename=rec.filename)

    @app.get("/api/audio/artifact/{rel_path:path}")
    def stream_artifact(rel_path: str) -> FileResponse:
        target = (studio.workspace_dir / rel_path).resolve()
        try:
            target.relative_to(studio.workspace_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Acesso negado") from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Arquivo não encontrado.")
        return FileResponse(path=str(target), filename=target.name)

    @app.get("/api/audio/path")
    def stream_allowed_path(path: str = Query(...)) -> FileResponse:
        target = Path(path).resolve()
        if not studio.is_file_allowed(target) or not target.exists():
            raise HTTPException(status_code=403, detail="Este arquivo não existe ou o app não pode abri-lo.")
        return FileResponse(path=str(target), filename=target.name)

    # --- Endpoints de Planejamento AutoMix & MixPlan ---

    def _record_for_training(
        job: Job, rev: ReviewResult, base_dir: Path, examples: list[ReviewedTransition] | None = None,
    ) -> int:
        """Guarda as transições aprovadas da revisão para o treino. Uma falha aqui nunca derruba a revisão.

        Com `examples`, grava esses (modo "Criar com IA") no lugar dos tirados da revisão.
        """
        try:
            if examples is None:
                saved = record_review_for_training(rev, studio.reviewed_dataset_path, base_dir=base_dir)
            else:
                append_reviewed_transitions(studio.reviewed_dataset_path, examples)
                saved = examples
        except Exception as exc:
            studio.jobs.update(job, log=f"! Não foi possível guardar as transições revisadas para o treino: {exc}")
            return 0
        if saved:
            studio.jobs.update(
                job,
                log=(
                    f"✓ {len(saved)} transição(ões) aprovada(s) guardada(s) para o treino "
                    f"em {studio.reviewed_dataset_path}"
                ),
            )
        return len(saved)

    @app.post("/api/plan/auto")
    def create_auto_plan(req: AutoPlanRequest) -> dict[str, Any]:
        records = studio.list_tracks()
        if req.track_ids:
            by_id = {r.track_id: r for r in records}
            selected = [by_id[tid] for tid in req.track_ids if tid in by_id]
        else:
            selected = records

        if len(selected) < 2:
            raise HTTPException(
                status_code=400,
                detail="Adicione pelo menos 2 músicas para criar um mix.",
            )

        uses_llm = req.auto_review or req.planner == "llm"
        if uses_llm and req.review_model:
            try:
                resolve_model_id(req.review_model)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if uses_llm and req.review_api_key and req.review_api_key.strip() and req.save_review_api_key:
            save_gemini_key(req.review_api_key, studio_root=studio.studio_root)

        analyses = [r.analysis for r in selected]
        ana_paths = {r.analysis.file: str(r.analysis_json) for r in selected if r.analysis_json}

        def _plan_options() -> PlanOptions:
            return PlanOptions(
                energy_arc=req.energy_arc,  # type: ignore[arg-type]
                mix_mode=req.mix_mode,  # type: ignore[arg-type]
                creativity=req.creativity,  # type: ignore[arg-type]
                target_lufs=req.target_lufs,
                true_peak_db=req.true_peak_db,
                transition_beats=req.transition_beats,
                allow_pitch_shift=req.allow_pitch_shift,
                use_stems=req.use_stems,
                add_track_fx=req.add_track_fx,
                allow_loops=req.allow_loops,
                allow_cuts=req.allow_cuts,
                allow_mashups=req.allow_mashups,
                ddsp_steps=req.ddsp_steps,
                base_dir=studio.workspace_dir,
                # Modelo embutido (sem treino manual): igual à regra até o usuário mostrar preferir outro estilo
                style_model=studio.style_learner.ensure_fitted(_library_analyses()),
            )

        def _commit_new_plan(job: Job, plan: MixPlan, undo_label: str) -> int:
            default_yaml = studio.workspace_dir / "mix.yaml"
            # "Criar mix" troca o plano de propósito; a versão sobe e qualquer leitura antiga fica inválida
            with studio._lock:
                raise_if_cancelled(job.should_cancel)
                save_mixplan(plan, default_yaml)
                if studio.plan is not None:
                    studio.push_undo(studio.plan, undo_label)
                studio.plan = plan
                plan_version = studio.plan_version
                studio.plan_path = default_yaml
                studio.plan_base_dir = studio.workspace_dir
                studio.last_review = None
                studio.transition_auditions.clear()
                # Mix novo: trocas à mão feitas no mix anterior não valem para ele
                studio.pending_style_edits.clear()
                studio.clear_pending_review()
                studio.save_project()
            studio.jobs.update(job, extra={"plan_created": True})
            for note in plan.notes:
                studio.jobs.update(job, log=f"  • {note}")
            return plan_version

        def _review(job: Job, plan: MixPlan, *, allow_reorder: bool, **origin: Any) -> tuple[MixPlan, ReviewResult]:
            analyses_map = {r.analysis.file: r.analysis for r in selected}
            rev_step = [0]

            def _rev_log(msg: str) -> None:
                rev_step[0] += 1
                frac = min(0.96, 0.60 + 0.04 * rev_step[0])
                studio.jobs.update(job, progress=frac, message=review_step(msg), log=msg)

            base_plan = copy.deepcopy(plan)
            rev_res = review_mix_plan(
                base_plan,
                analyses_map,
                options=ReviewOptions(
                    model_id=req.review_model,
                    api_key=req.review_api_key,
                    max_turns=req.review_max_turns,
                    ddsp_steps=req.ddsp_steps,
                    allow_reorder=allow_reorder,
                    allow_audio_audit=req.review_audio_audit,
                    include_transition_audio=req.review_audio_listen,
                    user_instructions=req.review_instructions,
                    base_dir=studio.workspace_dir,
                    studio_root=studio.studio_root,
                    **origin,
                ),
                progress=_rev_log,
                stem_cache_dir=studio.stem_cache_dir,
                should_cancel=job.should_cancel,
            )
            return base_plan, rev_res

        def _run(job: Job) -> dict[str, Any]:
            studio.jobs.update(
                job,
                progress=0.12,
                message=f"Escolhendo a ordem das {len(selected)} músicas e montando as transições…",
                log=(
                    f"AutoMixPlanner iniciado: {len(selected)} faixas | "
                    f"arco={req.energy_arc} | DDSP={req.ddsp_steps} passos"
                ),
            )
            opts = _plan_options()
            plan = AutoMixPlanner(opts).plan(analyses, analysis_paths=ana_paths, should_cancel=job.should_cancel)
            plan_version = _commit_new_plan(job, plan, "Novo mix gerado")

            review_dict: dict[str, Any] | None = None
            if req.auto_review:
                studio.jobs.update(
                    job,
                    progress=0.58,
                    message="A IA está revisando o mix…",
                    log="Iniciando revisão automática LLM sobre o MixPlan gerado...",
                )
                base_plan, rev_res = _review(job, plan, allow_reorder=req.review_allow_reorder)
                outcome = _finish_review(
                    job, rev_res, base_plan=base_plan, base_version=plan_version, base_dir=studio.workspace_dir,
                    lead="Mix pronto e revisado pela IA",
                )
                review_dict = outcome["review"]
                if outcome["conflict"]:
                    return outcome
            else:
                studio.jobs.update(
                    job,
                    progress=0.98,
                    message=(
                        f"Mix pronto: {plural(len(plan.tracks), 'música', 'músicas')} e "
                        f"{plural(len(plan.transitions), 'transição', 'transições')}"
                    ),
                )
            return {"plan": _serialize_plan(studio), "review": review_dict}

        def _compose_examples(job: Job, rev: ReviewResult, opts: PlanOptions) -> list[ReviewedTransition]:
            """Sinal fraco do modo IA: escolha final da IA × o que o AutoMix escolheria na mesma janela."""

            def _engine_style(ea: TrackEntry, eb: TrackEntry, tr: TransitionSpec) -> tuple[str, bool] | None:
                rec_a = studio.find_track_by_path(ea.file, studio.workspace_dir)
                rec_b = studio.find_track_by_path(eb.file, studio.workspace_dir)
                if rec_a is None or rec_b is None:
                    return None
                return engine_style_for_window(
                    rec_a.analysis, rec_b.analysis, ea.cue_out, eb.cue_in, tr.beats, options=opts,
                    shift_a=ea.pitch_shift_semitones, shift_b=eb.pitch_shift_semitones,
                )

            try:
                return composed_transitions_for_training(
                    rev, engine_style=_engine_style, base_dir=studio.workspace_dir,
                )
            except Exception as exc:
                studio.jobs.update(job, log=f"! Não foi possível preparar os exemplos de treino da composição: {exc}")
                return []

        def _archive_composition(job: Job, details: dict[str, Any]) -> None:
            try:
                path = save_compose_failure_archive(details, studio.workspace_dir / "reviews")
                studio.jobs.update(job, log=f"✓ Composição da IA salva em {path}")
            except Exception as exc:
                studio.jobs.update(job, log=f"! Não foi possível salvar a composição da IA: {exc}")

        def _run_llm(job: Job) -> dict[str, Any]:
            studio.jobs.update(
                job,
                progress=0.04,
                message="Preparando as músicas para a IA…",
                log=(
                    f"Compositor IA iniciado: {len(selected)} faixas | arco={req.energy_arc} | "
                    f"modo={req.mix_mode} | modelo={req.review_model or 'padrão'}"
                ),
                extra={"planner": "llm"},
            )
            opts = _plan_options()
            comp_step = [0]

            def _compose_log(msg: str) -> None:
                comp_step[0] += 1
                frac = min(0.42, 0.06 + 0.03 * comp_step[0])
                studio.jobs.update(job, progress=frac, message=compose_step(msg), log=msg)

            try:
                comp = compose_mix_plan(
                    analyses,
                    options=ComposeOptions(
                        model_id=req.review_model,
                        api_key=req.review_api_key,
                        max_turns=req.compose_max_turns,
                        include_audio_listen=req.review_audio_listen,
                        user_instructions=req.review_instructions,
                        studio_root=studio.studio_root,
                    ),
                    plan_options=opts,
                    progress=_compose_log,
                    should_cancel=job.should_cancel,
                    analysis_paths=ana_paths,
                    stem_cache_dir=studio.stem_cache_dir,
                )
            except ComposeFailed as exc:
                details = getattr(exc, "details", None)
                if isinstance(details, dict):
                    _archive_composition(job, details)
                raise

            plan = comp.plan
            plan_version = _commit_new_plan(job, plan, "Novo mix criado pela IA")
            composition = comp.to_dict(include_transcript=True)
            studio.jobs.update(
                job,
                progress=0.58,
                message="A IA está ajustando o mix…",
                log="Iniciando o ajuste final (revisão LLM) do mix composto pela IA...",
            )
            try:
                # Sem reordenar: `reorder_setlist` refaria os pares pela regra e manteria os cues antigos
                base_plan, rev_res = _review(
                    job, plan, allow_reorder=False, plan_origin="llm", composer_summary=comp.summary,
                )
            except Exception:
                _archive_composition(job, composition)
                raise
            outcome = _finish_review(
                job, rev_res, base_plan=base_plan, base_version=plan_version, base_dir=studio.workspace_dir,
                lead="Mix criado e ajustado pela IA",
                training_examples=_compose_examples(job, rev_res, opts),
                composition=composition,
            )
            if outcome["conflict"]:
                return outcome
            return {"plan": _serialize_plan(studio), "review": outcome["review"], "composition": comp.to_dict()}

        job = studio.jobs.submit("auto_plan", _run_llm if req.planner == "llm" else _run)
        return {"job_id": job.id}

    def _collect_plan_analyses_from_studio() -> dict[str, Any]:
        analyses_map: dict[str, Any] = {}
        if studio.plan is None:
            return analyses_map
        for entry in studio.plan.tracks:
            rec = studio.find_track_by_path(entry.file, studio.plan_base_dir)
            if rec is not None:
                analyses_map[entry.id] = rec.analysis
                analyses_map[str(rec.path)] = rec.analysis
        return analyses_map

    @app.get("/api/plan")
    def get_plan(response: Response) -> dict[str, Any]:
        """Plano ativo com o validador no cabeçalho `ETag` (usado em `If-Match` nas mutações)."""
        data = _serialize_plan(studio)
        if data is None:
            raise HTTPException(status_code=404, detail="Ainda não há um mix.")
        response.headers["ETag"] = data["etag"]
        return {"plan": data}

    @app.get("/api/plan/audit")
    def audit_active_plan() -> dict[str, Any]:
        """Executa auditoria determinística instantânea do roteiro ativo (sem chamar LLM)."""
        if studio.plan is None:
            raise HTTPException(status_code=400, detail="Ainda não há um mix para conferir.")
        analyses_map = _collect_plan_analyses_from_studio()
        audit = audit_mix_plan(studio.plan, analyses_map, base_dir=studio.plan_base_dir)
        return audit.model_dump()

    @app.post("/api/plan/review")
    def review_active_plan(req: ReviewPlanRequest, if_match: IfMatch = None) -> dict[str, Any]:
        """Executa revisão e correção automática do MixPlan ativo via Google Gemini (Antigravity SDK).

        A revisão trabalha sobre uma cópia do plano na versão lida agora; no fim, só aplica se o plano
        ainda está nessa versão (`_finish_review`).
        """
        if req.model_id:
            try:
                resolve_model_id(req.model_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        with studio._lock:
            _require_if_match(if_match)
            plan, base_version = studio.snapshot_plan()
            if plan is None:
                raise HTTPException(status_code=400, detail="Crie um mix antes de pedir a revisão da IA.")
            if req.api_key and req.api_key.strip() and req.save_api_key:
                save_gemini_key(req.api_key, studio_root=studio.studio_root)
            plan_snapshot = copy.deepcopy(plan)
            analyses_map = _collect_plan_analyses_from_studio()
            base_dir = studio.plan_base_dir

        def _run(job: Job) -> dict[str, Any]:
            step_counter = [0]

            def _progress(msg: str) -> None:
                step_counter[0] += 1
                frac = min(0.94, 0.08 + 0.06 * step_counter[0])
                studio.jobs.update(job, progress=frac, message=review_step(msg), log=msg)

            studio.jobs.update(
                job,
                progress=0.05,
                message="Preparando a revisão com IA…",
                log="Preparando auditoria espectral e ferramentas DJ para o agente LLM...",
            )
            rev = review_mix_plan(
                plan_snapshot,
                analyses_map,
                options=ReviewOptions(
                    model_id=req.model_id,
                    api_key=req.api_key,
                    max_turns=req.max_turns,
                    ddsp_steps=req.ddsp_steps,
                    allow_reorder=req.allow_reorder,
                    allow_audio_audit=req.allow_audio_audit,
                    include_diagnostic_image=req.include_diagnostic_image,
                    include_transition_audio=req.include_transition_audio,
                    user_instructions=req.user_instructions,
                    base_dir=base_dir,
                    studio_root=studio.studio_root,
                ),
                progress=_progress,
                stem_cache_dir=studio.stem_cache_dir,
                should_cancel=job.should_cancel,
            )
            return _finish_review(job, rev, base_plan=plan_snapshot, base_version=base_version, base_dir=base_dir)

        job = studio.jobs.submit("review", _run)
        return {"job_id": job.id}

    @app.post("/api/plan/review/pending/apply")
    def apply_pending_review(req: ApplyPendingReviewRequest, if_match: IfMatch = None) -> dict[str, Any]:
        """Aplica a revisão guardada por conflito.

        Se o plano mudou desde o início da revisão e `overwrite` não foi pedido, responde 409 com a lista
        do que mudou (RFC 9110 §15.5.10: o corpo ajuda a resolver o conflito e reenviar).
        """
        with studio._lock:
            pending = studio.pending_review
            if pending is None:
                raise HTTPException(status_code=404, detail="Não há revisão pendente.")
            _require_if_match(if_match)
            current, version = studio.snapshot_plan()
            unchanged = pending.get("base_version") == version or (
                current is not None and dump_mixplan(current) == dump_mixplan(pending["base_plan"])
            )
            if not unchanged and not req.overwrite:
                changes = (
                    (describe_plan_changes(pending["base_plan"], current) or [OTHER_PLAN_CHANGES])
                    if current is not None
                    else [MIX_REPLACED]
                )
                raise HTTPException(
                    status_code=409,
                    detail={
                        "message": PENDING_REVIEW_CONFLICT_409, "user_changes": changes, "etag": studio.plan_etag(),
                    },
                )
            review_copy = dict(pending["review"])
            raw_examples = pending.get("training_examples") or []
            if raw_examples:
                try:
                    exs = [ReviewedTransition.from_dict(ex) for ex in raw_examples if isinstance(ex, dict)]
                    review_copy["training_examples_saved"] = append_reviewed_transitions(
                        studio.reviewed_dataset_path, exs,
                    )
                except Exception:
                    pass
            if studio.plan is not None:
                studio.push_undo(studio.plan, "Revisão por IA")
            studio.plan = pending["plan"]
            studio.transition_auditions.clear()
            dest = studio.plan_path or (studio.workspace_dir / "mix.yaml")
            save_mixplan(pending["plan"], dest)
            studio.plan_path = dest
            studio.last_review = review_copy
            studio.clear_pending_review()
            studio.save_project()
            return {"plan": _serialize_plan(studio), "review": studio.last_review, "pending_review": None}

    @app.post("/api/plan/review/pending/discard")
    def discard_pending_review() -> dict[str, Any]:
        """Descarta a revisão guardada por conflito; o mix atual fica como está."""
        with studio._lock:
            if studio.pending_review is None:
                raise HTTPException(status_code=404, detail="Não há revisão pendente.")
            studio.clear_pending_review()
            studio.save_project()
        return {"pending_review": None}

    @app.post("/api/plan/load")
    def load_plan_endpoint(req: LoadPlanRequest) -> dict[str, Any]:
        p = Path(req.path).expanduser().resolve()
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Arquivo não encontrado: {p}")
        try:
            plan = load_mixplan(p)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Não foi possível ler o arquivo: {exc}") from exc

        # Se veio de fora do projeto, importa uma cópia com caminhos normalizados para o mix.yaml do projeto
        if is_within(p, studio.workspace_dir):
            base_dir = p.parent.resolve()
            dest_path = p
        else:
            plan = rebase_mixplan_paths(plan, old_base_dir=p.parent.resolve(), new_base_dir=studio.workspace_dir)
            dest_path = studio.workspace_dir / "mix.yaml"
            save_mixplan(plan, dest_path)
            base_dir = studio.workspace_dir

        with studio._lock:
            if studio.plan is not None:
                studio.push_undo(studio.plan, "Plano carregado")
            studio.plan = plan
            studio.plan_path = dest_path
            studio.plan_base_dir = base_dir
            studio.last_review = None
            studio.transition_auditions.clear()
            studio.clear_pending_review()
            studio.pending_style_edits.clear()  # outro plano: as trocas à mão do anterior não valem para ele

        # Importa automaticamente as faixas referenciadas no plano se existirem no disco
        missing_paths: list[Path] = []
        for entry in plan.tracks:
            resolved = _resolve_plan_file(entry.file, base_dir)
            if resolved.exists():
                studio.register_allowed_file(resolved)
                if studio.find_track_by_path(str(resolved)) is None:
                    missing_paths.append(resolved)

        studio.save_project()
        job_id = None
        if missing_paths:
            job = studio.jobs.submit("analyze", lambda j: _analyze_paths_job(j, missing_paths))
            job_id = job.id

        return {"plan": _serialize_plan(studio), "job_id": job_id}

    @app.post("/api/plan/save")
    def save_plan_endpoint(req: SavePlanRequest) -> dict[str, Any]:
        with studio._lock:  # mesmo lock dos commits: nunca grava o arquivo no meio de uma troca de plano
            plan = studio.plan
            if plan is None:
                raise HTTPException(status_code=400, detail="Ainda não há um mix para salvar.")
            dest = (
                Path(req.path).expanduser().resolve()
                if req.path
                else (studio.plan_path or (studio.workspace_dir / "mix.yaml"))
            )
            save_mixplan(plan, dest)
            # Mantém o mix.yaml interno do projeto sincronizado mesmo ao exportar uma cópia externa
            project_yaml = studio.workspace_dir / "mix.yaml"
            if dest != project_yaml:
                save_mixplan(plan, project_yaml)
                studio.plan_path = project_yaml
            else:
                studio.plan_path = dest
            studio.save_project()
            return {"saved_path": str(dest), "yaml": dump_mixplan(plan)}

    @app.put("/api/plan/yaml")
    def update_plan_from_yaml(req: UpdateYamlRequest, if_match: IfMatch = None) -> dict[str, Any]:
        _, base_version = _begin_plan_edit(if_match)
        try:
            raw = yaml.safe_load(req.yaml_text)
            if not isinstance(raw, dict):
                raise ValueError("Conteúdo YAML inválido")
            tmp_path = studio.workspace_dir / f"_validate_{uuid.uuid4().hex[:8]}.yaml"
            tmp_path.write_text(req.yaml_text, encoding="utf-8")
            try:
                plan = load_mixplan(tmp_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"O mix.yaml tem um erro: {exc}") from exc

        _commit_plan_edit(plan, base_version, undo_label="Edição do YAML")
        with studio._lock:
            studio.pending_style_edits.clear()  # o YAML trocou o plano inteiro
            studio.save_project(touch_updated=False)
        return {"plan": _serialize_plan(studio)}

    @app.post("/api/plan/undo")
    def undo_plan_endpoint(if_match: IfMatch = None) -> dict[str, Any]:
        with studio._lock:
            _require_if_match(if_match)
            res = studio.undo_plan()
            if res is None:
                raise HTTPException(status_code=400, detail="Não há alterações para desfazer.")
            restored, label = res
            studio.transition_auditions.clear()
            dest = studio.plan_path or (studio.workspace_dir / "mix.yaml")
            save_mixplan(restored, dest)
            studio.plan_path = dest
            studio.save_project()
            return {"plan": _serialize_plan(studio), "label": label}

    @app.post("/api/plan/redo")
    def redo_plan_endpoint(if_match: IfMatch = None) -> dict[str, Any]:
        with studio._lock:
            _require_if_match(if_match)
            res = studio.redo_plan()
            if res is None:
                raise HTTPException(status_code=400, detail="Não há alterações para refazer.")
            restored, label = res
            studio.transition_auditions.clear()
            dest = studio.plan_path or (studio.workspace_dir / "mix.yaml")
            save_mixplan(restored, dest)
            studio.plan_path = dest
            studio.save_project()
            return {"plan": _serialize_plan(studio), "label": label}

    @app.put("/api/plan/tracks/{track_index}")
    def update_plan_track(
        track_index: int, req: UpdateTrackEntryRequest, if_match: IfMatch = None,
    ) -> dict[str, Any]:
        plan, base_version = _begin_plan_edit(if_match)
        if plan is None or not (0 <= track_index < len(plan.tracks)):
            raise HTTPException(status_code=404, detail="Essa música não está mais no mix.")

        old = plan.tracks[track_index]
        new_cue_in = int(req.cue_in) if req.cue_in is not None else old.cue_in
        new_cue_out = int(req.cue_out) if req.cue_out is not None else old.cue_out
        new_fx = tuple(EffectSpec.from_dict(f) for f in req.fx) if req.fx is not None else old.fx
        new_loops = tuple(LoopSpec.from_dict(lp) for lp in req.loops) if req.loops is not None else old.loops

        # Ajusta transições adjacentes se a nova duração útil ficar menor que beats
        new_transitions = list(plan.transitions)
        usable = new_cue_out - new_cue_in
        for t_idx in (track_index - 1, track_index):
            if 0 <= t_idx < len(new_transitions):
                tr = new_transitions[t_idx]
                if tr.beats > usable:
                    clamped = max(2, usable)
                    new_transitions[t_idx] = TransitionSpec(
                        from_id=tr.from_id, to_id=tr.to_id, style=tr.style, beats=clamped,
                        tempo_ramp=tr.tempo_ramp, use_stems=tr.use_stems, stem_mode=tr.stem_mode,
                        fx_out=tr.fx_out, fx_in=tr.fx_in, loop_a=tr.loop_a, loop_b=tr.loop_b,
                        curves=tr.curves, metrics=tr.metrics,
                    )

        tr_in_b = new_transitions[track_index - 1].beats if track_index > 0 else 0
        tr_out_b = new_transitions[track_index].beats if track_index < len(plan.tracks) - 1 else 0
        solo_lo, solo_hi = new_cue_in + tr_in_b, new_cue_out - tr_out_b
        if req.cuts is not None:
            new_cuts = tuple(sorted((BeatCut.from_dict(c) for c in req.cuts), key=lambda c: c.start_beat))
        else:
            new_cuts = tuple(c for c in old.cuts if c.start_beat >= solo_lo and c.end_beat <= solo_hi)

        try:
            updated = TrackEntry(
                id=old.id,
                file=old.file,
                bpm=old.bpm,
                key=old.key,
                lufs=old.lufs,
                cue_in=new_cue_in,
                cue_out=new_cue_out,
                analysis=old.analysis,
                pitch_shift_semitones=(
                    int(req.pitch_shift_semitones)
                    if req.pitch_shift_semitones is not None
                    else old.pitch_shift_semitones
                ),
                gain_db=float(req.gain_db) if req.gain_db is not None else old.gain_db,
                fx=new_fx,
                loops=new_loops,
                cuts=new_cuts,
            )
            new_tracks = list(plan.tracks)
            new_tracks[track_index] = updated
            candidate = MixPlan(tracks=new_tracks, transitions=new_transitions, master=plan.master, notes=plan.notes)
            candidate.validate()
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Essa mudança deixaria o mix inválido. Detalhe: {exc}",
            ) from exc

        _commit_plan_edit(
            candidate, base_version, clear_auditions=(track_index, track_index - 1), undo_label="Ajuste na música",
        )
        return {"plan": _serialize_plan(studio)}

    @app.post("/api/plan/reorder")
    def reorder_plan_tracks(req: ReorderTracksRequest, if_match: IfMatch = None) -> dict[str, Any]:
        plan, base_version = _begin_plan_edit(if_match)
        if plan is None:
            raise HTTPException(status_code=400, detail="Ainda não há um mix.")
        by_id = {t.id: t for t in plan.tracks}
        if set(req.order) != set(by_id.keys()) or len(req.order) != len(plan.tracks):
            raise HTTPException(
                status_code=400,
                detail="A nova ordem não bate com as músicas do mix. Recarregue a página e tente de novo.",
            )

        reordered_tracks = [by_id[tid] for tid in req.order]
        # Preserva transições existentes para pares consecutivos mantidos; cria bass_swap para novos pares
        old_pairs = {(tr.from_id, tr.to_id): tr for tr in plan.transitions}
        new_transitions: list[TransitionSpec] = []
        for i in range(len(reordered_tracks) - 1):
            a, b = reordered_tracks[i], reordered_tracks[i + 1]
            if (a.id, b.id) in old_pairs:
                tr = old_pairs[(a.id, b.id)]
                beats = min(tr.beats, a.cue_out - a.cue_in, b.cue_out - b.cue_in)
                new_transitions.append(TransitionSpec(
                    from_id=a.id, to_id=b.id, style=tr.style, beats=max(2, beats),
                    tempo_ramp=tr.tempo_ramp, use_stems=tr.use_stems, stem_mode=tr.stem_mode,
                    fx_out=tr.fx_out, fx_in=tr.fx_in, loop_a=tr.loop_a, loop_b=tr.loop_b,
                    curves=tr.curves, metrics=tr.metrics,
                ))
            else:
                beats = min(16, a.cue_out - a.cue_in, b.cue_out - b.cue_in)
                curves = AutomationCurves.bass_swap_template(33)
                new_transitions.append(TransitionSpec(
                    from_id=a.id, to_id=b.id, style="bass_swap", beats=max(4, beats),
                    tempo_ramp="s_curve", curves=curves,
                ))

        # Remove cortes internos que eventualmente colidiriam com novas durações de transição após reordenar
        for t_idx, tk in enumerate(reordered_tracks):
            if not tk.cuts:
                continue
            b_in = new_transitions[t_idx - 1].beats if t_idx > 0 else 0
            b_out = new_transitions[t_idx].beats if t_idx < len(reordered_tracks) - 1 else 0
            kept = tuple(c for c in tk.cuts if c.start_beat >= tk.cue_in + b_in and c.end_beat <= tk.cue_out - b_out)
            if kept != tk.cuts:
                reordered_tracks[t_idx] = TrackEntry(
                    id=tk.id, file=tk.file, bpm=tk.bpm, key=tk.key, lufs=tk.lufs,
                    cue_in=tk.cue_in, cue_out=tk.cue_out, analysis=tk.analysis,
                    pitch_shift_semitones=tk.pitch_shift_semitones, gain_db=tk.gain_db,
                    fx=tk.fx, loops=tk.loops, cuts=kept,
                )

        candidate = MixPlan(tracks=reordered_tracks, transitions=new_transitions, master=plan.master, notes=plan.notes)
        candidate.validate()
        # Reavalia métricas para novos pares
        for i, tr in enumerate(candidate.transitions):
            if not tr.metrics and tr.curves:
                metrics = _evaluate_transition_metrics(studio, candidate, i, tr.curves, tr.style, tr.beats)
                candidate.transitions[i] = TransitionSpec(
                    from_id=tr.from_id, to_id=tr.to_id, style=tr.style, beats=tr.beats,
                    tempo_ramp=tr.tempo_ramp, use_stems=tr.use_stems, stem_mode=tr.stem_mode,
                    fx_out=tr.fx_out, fx_in=tr.fx_in, loop_a=tr.loop_a, loop_b=tr.loop_b,
                    curves=tr.curves, metrics=metrics,
                )

        _commit_plan_edit(candidate, base_version, undo_label="Reordenar músicas")
        return {"plan": _serialize_plan(studio)}

    # --- Endpoints de Edição, Otimização & Audição de Transições ---

    @app.put("/api/plan/transitions/{idx}")
    def update_transition(idx: int, req: UpdateTransitionRequest, if_match: IfMatch = None) -> dict[str, Any]:
        plan, base_version = _begin_plan_edit(if_match)
        if plan is None or not (0 <= idx < len(plan.transitions)):
            raise HTTPException(status_code=404, detail="Essa transição não existe mais no mix.")

        old = plan.transitions[idx]
        a, b = plan.tracks[idx], plan.tracks[idx + 1]
        style = req.style if req.style is not None else old.style
        beats = req.beats if req.beats is not None else old.beats
        tempo_ramp = req.tempo_ramp if req.tempo_ramp is not None else old.tempo_ramp
        use_stems = req.use_stems if req.use_stems is not None else old.use_stems
        stem_mode = req.stem_mode if req.stem_mode is not None else old.stem_mode
        if req.stem_mode is not None and req.stem_mode != "none" and req.use_stems is None:
            use_stems = True
        if not use_stems:
            stem_mode = "none"

        # Auto-coerência de stems ao mudar para crossfade ou stem_vocal_bridge sem explicitar use_stems/stem_mode
        if (
            req.style is not None
            and req.style != old.style
            and style == "crossfade"
            and req.use_stems is None
            and req.stem_mode is None
        ):
            use_stems = False
            stem_mode = "none"
        elif (
            req.style is not None
            and req.style != old.style
            and style == "stem_vocal_bridge"
            and not use_stems
            and req.use_stems is None
        ):
            use_stems = True
            stem_mode = "vocal_bridge_a"
            rec_b = studio.find_track_by_path(b.file, studio.plan_base_dir)
            if rec_b is not None:
                voc = rec_b.analysis.profile.vocal_activity
                i0 = max(0, min(len(voc), b.cue_in))
                i1 = max(i0, min(len(voc), b.cue_in + beats))
                voc_b_mean = float(np.mean(voc[i0:i1])) if i1 > i0 else 0.0
                if voc_b_mean >= 0.20:
                    stem_mode = "vocal_duck_a"

        fx_out = None if req.clear_fx_out else (EffectSpec.from_dict(req.fx_out) if req.fx_out else old.fx_out)
        fx_in = None if req.clear_fx_in else (EffectSpec.from_dict(req.fx_in) if req.fx_in else old.fx_in)

        loop_a_raw = req.loop_a
        if loop_a_raw is not None and loop_a_raw.get("at_beat") is None:
            loop_a_raw = {**loop_a_raw, "at_beat": float(max(a.cue_in, a.cue_out - beats))}
        loop_b_raw = req.loop_b
        if loop_b_raw is not None and loop_b_raw.get("at_beat") is None:
            loop_b_raw = {**loop_b_raw, "at_beat": float(b.cue_in)}

        loop_a = None if req.clear_loop_a else (LoopSpec.from_dict(loop_a_raw) if loop_a_raw else old.loop_a)
        loop_b = None if req.clear_loop_b else (LoopSpec.from_dict(loop_b_raw) if loop_b_raw else old.loop_b)

        # Auto-coerência de FX e Loops ao trocar de estilo pela interface sem especificar manualmente
        if req.style is not None and req.style != old.style:
            if style == "crossfade":
                if req.fx_out is None and not req.clear_fx_out:
                    fx_out = None
                if req.fx_in is None and not req.clear_fx_in:
                    fx_in = None
                if req.loop_a is None and not req.clear_loop_a:
                    loop_a = None
                if req.loop_b is None and not req.clear_loop_b:
                    loop_b = None
            elif req.fx_out is None and not req.clear_fx_out:
                if style in ("echo_out", "vinyl_brake_cut", "backspin_cut", "riser_drop_swap"):
                    fx_out = default_fx_for_style(style, beats)  # type: ignore[arg-type]
                elif style in (
                    "bass_swap", "eq_blend", "filter_sweep", "drop_swap", "stem_vocal_bridge", "loop_out_blend",
                ):
                    if fx_out is not None and fx_out.kind in (
                        "vinyl_brake", "backspin", "echo_out", "spiral_echo", "reverb_wash", "noise_riser",
                        "filter_sweep",
                    ):
                        fx_out = None
            if style == "loop_out_blend" and loop_a is None and not req.clear_loop_a:
                rec_a = studio.find_track_by_path(a.file, studio.plan_base_dir)
                if rec_a is not None:
                    loop_a = find_best_loop_out(rec_a.analysis, a.cue_out, beats, creativity=plan.master.creativity)
                if loop_a is None:
                    l_len = float(min(4, beats))
                    loop_a = LoopSpec(
                        at_beat=float(max(a.cue_in, a.cue_out - beats)),
                        length_beats=l_len, repeats=max(2, int(beats // l_len)), mode="repeat", role="loop_out",
                    )
                if plan.master.creativity != "subtle" and beats >= 12 and loop_b is None and not req.clear_loop_b:
                    rec_b = studio.find_track_by_path(b.file, studio.plan_base_dir)
                    if rec_b is not None:
                        loop_b = find_best_loop_in(rec_b.analysis, b.cue_in, beats, creativity=plan.master.creativity)

        # Garante que FX existentes não ultrapassem a transição quando `beats` diminuir
        if fx_out is not None and req.fx_out is None and fx_out.at_beat + fx_out.duration_beats > beats:
            dur = min(fx_out.duration_beats, float(max(2, beats // 2)))
            fx_out = EffectSpec(
                kind=fx_out.kind, at_beat=max(0.0, float(beats) - dur), duration_beats=dur, params=dict(fx_out.params),
            )
        if fx_in is not None and req.fx_in is None and fx_in.at_beat + fx_in.duration_beats > beats:
            dur = min(fx_in.duration_beats, float(max(2, beats // 2)))
            fx_in = EffectSpec(kind=fx_in.kind, at_beat=0.0, duration_beats=dur, params=dict(fx_in.params))

        if req.curves is not None:
            curves = AutomationCurves.from_dict(req.curves)
        elif req.template == "equal_power":
            curves = AutomationCurves.equal_power(33)
        elif req.template == "bass_swap":
            curves = AutomationCurves.bass_swap_template(33)
        elif req.style is not None and req.style != old.style and style == "crossfade":
            # Crossfade limpo: substitui curvas anteriores de EQ/filtro por equal-power puro
            curves = AutomationCurves.equal_power(33)
        elif stem_mode == "vocal_mashup_a" and old.stem_mode != "vocal_mashup_a":
            # No mashup os stems fazem a virada; com as curvas antigas o fader de B entraria devagar demais
            curves = AutomationCurves.stem_mashup_template(33)
        elif old.stem_mode == "vocal_mashup_a" and stem_mode != "vocal_mashup_a":
            # As curvas abertas do mashup não fazem crossfade nenhum sem os stems do mashup
            curves = AutomationCurves.equal_power(33)
        else:
            curves = old.curves or AutomationCurves.equal_power(33)

        # Valida limites de duração
        max_beats = min(a.cue_out - a.cue_in, b.cue_out - b.cue_in)
        if beats > max_beats:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Uma transição de {beats} batidas não cabe nessas músicas. "
                    f"O máximo aqui é {max_beats} batidas."
                ),
            )

        metrics = _evaluate_transition_metrics(studio, plan, idx, curves, style, beats)
        updated = TransitionSpec(
            from_id=old.from_id,
            to_id=old.to_id,
            style=style,  # type: ignore[arg-type]
            beats=beats,
            tempo_ramp=tempo_ramp,  # type: ignore[arg-type]
            use_stems=use_stems,
            stem_mode=stem_mode,  # type: ignore[arg-type]
            fx_out=fx_out,
            fx_in=fx_in,
            loop_a=loop_a,
            loop_b=loop_b,
            curves=curves,
            metrics=metrics,
        )

        new_tracks = list(plan.tracks)
        new_trs = list(plan.transitions)
        new_trs[idx] = updated
        # Remove cortes internos que colidiriam com uma transição ampliada
        for t_idx in (idx, idx + 1):
            tk = new_tracks[t_idx]
            if not tk.cuts:
                continue
            b_in = new_trs[t_idx - 1].beats if t_idx > 0 else 0
            b_out = new_trs[t_idx].beats if t_idx < len(new_tracks) - 1 else 0
            kept_cuts = tuple(
                c for c in tk.cuts if c.start_beat >= tk.cue_in + b_in and c.end_beat <= tk.cue_out - b_out
            )
            if kept_cuts != tk.cuts:
                new_tracks[t_idx] = TrackEntry(
                    id=tk.id, file=tk.file, bpm=tk.bpm, key=tk.key, lufs=tk.lufs,
                    cue_in=tk.cue_in, cue_out=tk.cue_out, analysis=tk.analysis,
                    pitch_shift_semitones=tk.pitch_shift_semitones, gain_db=tk.gain_db,
                    fx=tk.fx, loops=tk.loops, cuts=kept_cuts,
                )
        candidate = MixPlan(tracks=new_tracks, transitions=new_trs, master=plan.master, notes=list(plan.notes))
        try:
            candidate.validate()
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Essa mudança deixaria o mix inválido. Detalhe: {exc}",
            ) from exc

        _commit_plan_edit(candidate, base_version, clear_auditions=(idx,), undo_label="Ajuste na transição")
        if req.style is not None and style != old.style:
            # Só vira preferência do modelo embutido se chegar até a exportação (`take_exported_style_edits`)
            base_dir = studio.plan_base_dir
            studio.note_manual_style_edit(a.file, b.file, old.style, style, base_dir=base_dir)
        return {"plan": _serialize_plan(studio)}

    @app.post("/api/plan/transitions/{idx}/optimize")
    def optimize_single_transition(
        idx: int, req: OptimizeTransitionRequest, if_match: IfMatch = None,
    ) -> dict[str, Any]:
        plan, base_version = _begin_plan_edit(if_match)
        if plan is None or not (0 <= idx < len(plan.transitions)):
            raise HTTPException(status_code=404, detail="Essa transição não existe mais no mix.")

        old = plan.transitions[idx]
        tr_a = plan.tracks[idx]
        tr_b = plan.tracks[idx + 1]
        rec_a = studio.find_track_by_path(tr_a.file, studio.plan_base_dir)
        rec_b = studio.find_track_by_path(tr_b.file, studio.plan_base_dir)
        if rec_a is None or rec_b is None:
            raise HTTPException(
                status_code=400,
                detail="As análises dessas duas músicas não foram encontradas. Analise as músicas de novo.",
            )

        style = req.style or old.style
        ka = rec_a.analysis.key.transpose(tr_a.pitch_shift_semitones)
        kb = rec_b.analysis.key.transpose(tr_b.pitch_shift_semitones)
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)

        use_stems = old.use_stems
        stem_mode = old.stem_mode
        fx_out = old.fx_out
        fx_in = old.fx_in
        loop_a = old.loop_a
        loop_b = old.loop_b
        if style == "crossfade" and style != old.style:
            use_stems = False
            stem_mode = "none"
            fx_out = None
            fx_in = None
            loop_a = None
            loop_b = None

        if style != "crossfade" and use_stems and stem_mode == "vocal_mashup_a":
            # Mashup: os stems fazem a virada; otimizar os faders faria B entrar devagar sob a voz de A
            curves = AutomationCurves.stem_mashup_template(33)
            ddsp_metrics = evaluate_transition_curves(
                rec_a.analysis.profile,
                rec_b.analysis.profile,
                cue_out_a=tr_a.cue_out,
                cue_in_b=tr_b.cue_in,
                n_beats=old.beats,
                curves=curves,
                style=style,  # type: ignore[arg-type]
                bpm_a=tr_a.bpm,
                bpm_b=tr_b.bpm,
                camelot_score=hm.score,
                stem_mode=stem_mode,
            )
        else:
            curves, ddsp_metrics = optimize_transition_ddsp(
                rec_a.analysis.profile,
                rec_b.analysis.profile,
                cue_out_a=tr_a.cue_out,
                cue_in_b=tr_b.cue_in,
                n_beats=old.beats,
                style=style,  # type: ignore[arg-type]
                bpm_a=tr_a.bpm,
                bpm_b=tr_b.bpm,
                camelot_score=hm.score,
                steps=req.steps,
                loop_a=loop_a,
                loop_b=loop_b,
                stem_mode=stem_mode,
                fx_out=fx_out,
                fx_in=fx_in,
            )

        full_metrics = _evaluate_transition_metrics(studio, plan, idx, curves, style, old.beats)
        full_metrics["ddsp_improvement_pct"] = round(float(ddsp_metrics["improvement_pct"]), 2)

        updated = TransitionSpec(
            from_id=old.from_id,
            to_id=old.to_id,
            style=style,  # type: ignore[arg-type]
            beats=old.beats,
            tempo_ramp=old.tempo_ramp,
            use_stems=use_stems,
            stem_mode=stem_mode,
            fx_out=fx_out,
            fx_in=fx_in,
            loop_a=loop_a,
            loop_b=loop_b,
            curves=curves,
            metrics=full_metrics,
        )
        # Plano novo (nada de mutar no lugar): a troca passa pelo compare-and-set como qualquer edição
        new_trs = list(plan.transitions)
        new_trs[idx] = updated
        candidate = MixPlan(tracks=list(plan.tracks), transitions=new_trs, master=plan.master, notes=list(plan.notes))
        _commit_plan_edit(candidate, base_version, clear_auditions=(idx,), undo_label="Otimização DDSP")
        if style != old.style:
            # Otimizar com outro estilo também é uma troca feita à mão (conta só se chegar à exportação)
            studio.note_manual_style_edit(
                tr_a.file, tr_b.file, old.style, style, base_dir=studio.plan_base_dir,
            )
        return {"plan": _serialize_plan(studio), "ddsp_metrics": ddsp_metrics}

    def _render_transition_clip(
        plan: MixPlan,
        idx: int,
        tr: TransitionSpec,
        out_wav: Path,
        *,
        base_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Renderiza a transição `tr` no lugar da `idx` do plano, com ~3 s de contexto antes e depois.

        Grava o WAV em `out_wav` e devolve tempos, sincronia do kick e o espectrograma Mel da virada.
        """
        bdir = base_dir or studio.plan_base_dir
        sr = plan.master.sample_rate
        target_lufs = plan.master.target_lufs
        entry_a = plan.tracks[idx]
        entry_b = plan.tracks[idx + 1]

        path_a = _resolve_plan_file(entry_a.file, bdir)
        path_b = _resolve_plan_file(entry_b.file, bdir)
        audio_a, _ = load_audio(path_a, sr=sr)
        audio_b, _ = load_audio(path_b, sr=sr)
        audio_a, _ = normalize_loudness(audio_a, sr, target_lufs=target_lufs)
        audio_b, _ = normalize_loudness(audio_b, sr, target_lufs=target_lufs)

        rec_a = studio.find_track_by_path(entry_a.file, bdir)
        rec_b = studio.find_track_by_path(entry_b.file, bdir)
        grid_a = rec_a.analysis.grid if rec_a else BeatGrid.regular(entry_a.bpm, entry_a.cue_out + 16)
        grid_b = rec_b.analysis.grid if rec_b else BeatGrid.regular(entry_b.bpm, entry_b.cue_out + 16)
        # Mesmo preparo do render completo: tom transposto + grade regularizada e ancorada nos kicks.
        # Só a região ouvida (lead-in/virada/lead-out + margens) é transposta, para a audição ser rápida.
        b_scale = resolve_tempo_scale(grid_a.bpm, grid_b.bpm)
        if b_scale == 0.5 and (len(grid_b) < 4 or entry_b.cue_in + 2 * tr.beats > entry_b.cue_out):
            b_scale = 1.0
        b_span = tr.beats / b_scale
        margin_a = 4.0 + 10.0 * grid_a.period
        margin_b = 4.0 + 10.0 * grid_b.period
        region_a = (grid_a.time(entry_a.cue_out - tr.beats) - margin_a, grid_a.time(entry_a.cue_out) + margin_a)
        region_b = (grid_b.time(entry_b.cue_in) - margin_b, grid_b.time(entry_b.cue_in + b_span) + margin_b)
        audio_a, grid_a = prepare_deck(audio_a, sr, entry_a, grid_a, region=region_a)
        audio_b, grid_b = prepare_deck(audio_b, sr, entry_b, grid_b, region=region_b)

        rtr = render_transition(
            audio_a=audio_a,
            grid_a=grid_a,
            entry_a=entry_a,
            audio_b=audio_b,
            grid_b=grid_b,
            entry_b=entry_b,
            spec=tr,
            sr=sr,
            low_hz=plan.master.crossover_low_hz,
            high_hz=plan.master.crossover_high_hz,
            stem_cache_dir=studio.stem_cache_dir,
        )

        # Adiciona 3s de lead-in (A) e 3s de lead-out (B) para ouvir a virada em contexto musical real,
        # cortando os solos exatamente onde a transição assume (emendas sem salto nem repetição)
        lead_sec = 3.0
        xf = int(round(0.015 * sr))
        crossover = design_lr4_3band(sr, plan.master.crossover_low_hz, plan.master.crossover_high_hz)
        tr_start_a = grid_a.time(entry_a.cue_out - tr.beats)
        if rtr.a_handoff_seconds is not None:
            tr_start_a = rtr.a_handoff_seconds
        tr_end_b = grid_b.time(entry_b.cue_in + b_span)
        if rtr.b_resume_seconds is not None:
            tr_end_b = rtr.b_resume_seconds
        lead_in_t0 = max(grid_a.time(entry_a.cue_in), tr_start_a - lead_sec)
        lead_out_t1 = min(grid_b.time(entry_b.cue_out), tr_end_b + lead_sec)

        timeline: list[TimelinePart] = []
        if tr_start_a > lead_in_t0 + 0.05:
            timeline.append(render_solo_part(
                audio_a, sr, grid_a, lead_in_t0, tr_start_a, crossover, tail=xf, tail_coherence=rtr.a_seam_coherence,
            ))
        tr_index = len(timeline)
        timeline.append(TimelinePart(audio=rtr.audio))
        if lead_out_t1 > tr_end_b + 0.05:
            timeline.append(render_solo_part(
                audio_b, sr, grid_b, tr_end_b, lead_out_t1, crossover, lead=xf, lead_coherence=rtr.b_seam_coherence,
            ))

        full, spans = assemble_timeline(timeline, sr)
        # Micro fade-in/out nas pontas da prévia
        f = min(int(0.08 * sr), full.shape[1] // 6)
        if f > 1:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
            full[:, :f] *= w
            full[:, -f:] *= w[:, ::-1]
        full = true_peak_limiter(full, sr=sr, ceiling_db=plan.master.true_peak_db)

        save_audio(full, sr, out_wav)

        lead_in_dur = spans[tr_index][0] / float(sr)
        tr_audio = rtr.audio[:, : rtr.audio.shape[1] - rtr.tail_samples]
        tr_dur = tr_audio.shape[1] / float(sr)
        total_dur = full.shape[1] / float(sr)

        return {
            "total_duration_sec": round(total_dur, 3),
            "transition_start_sec": round(lead_in_dur, 3),
            "transition_end_sec": round(lead_in_dur + tr_dur, 3),
            "transition_duration_sec": round(tr_dur, 3),
            "kick_shift_samples": int(rtr.kick_shift_samples),
            "kick_shift_ms": round(rtr.kick_shift_samples / float(sr) * 1000.0, 2),
            "kick_confidence": round(float(rtr.kick_confidence), 3),
            "mel_spectrogram": _compute_mel_matrix(tr_audio, sr, n_mels=56, max_cols=160),
        }

    @app.post("/api/plan/transitions/{idx}/audition")
    def audition_transition(idx: int) -> dict[str, Any]:
        """Renderiza apenas 1 transição com margem de entrada/saída (~3s) + espectrograma Mel para audição imediata."""
        with studio._lock:
            plan, version = studio.snapshot_plan()
            if plan is None or not (0 <= idx < len(plan.transitions)):
                raise HTTPException(status_code=404, detail="Essa transição não existe mais no mix.")
            plan_copy = copy.deepcopy(plan)
            base_dir = studio.plan_base_dir
            pid = studio.active_project.id

        out_wav = studio.workspace_dir / "previews" / f"transition_{idx}_{int(time.time() * 1000)}.wav"
        clip = _render_transition_clip(plan_copy, idx, plan_copy.transitions[idx], out_wav, base_dir=base_dir)
        audition_data = {
            "artifact_rel_path": _rel_artifact_path(out_wav, studio.workspace_dir),
            "audio_url": _audio_url_for_artifact(out_wav, studio.workspace_dir, pid),
            **clip,
        }
        with studio._lock:
            if studio.plan_version == version:
                studio.transition_auditions[idx] = audition_data
                studio.save_project(touch_updated=False)
        return audition_data

    # --- Teste de escuta às cegas: regra fixa × modelo treinado ---

    def _style_variant(
        plan: MixPlan,
        idx: int,
        style: str,
        curves: AutomationCurves,
        camelot: float,
        *,
        base_dir: Path | None = None,
    ) -> TransitionSpec:
        """A transição `idx` com outro estilo e o efeito/loop/stems que o planner usaria para ele.

        As duas versões do teste saem daqui, com a mesma janela, duração e rampa: só o estilo (e o que
        vem com ele) muda.
        """
        bdir = base_dir or studio.plan_base_dir
        old = plan.transitions[idx]
        a_entry, b_entry = plan.tracks[idx], plan.tracks[idx + 1]
        creativity = plan.master.creativity
        rec_a = studio.find_track_by_path(a_entry.file, bdir)
        rec_b = studio.find_track_by_path(b_entry.file, bdir)

        loop_a: LoopSpec | None = None
        loop_b: LoopSpec | None = None
        if style == "loop_out_blend":
            if rec_a is not None:
                loop_a = find_best_loop_out(rec_a.analysis, a_entry.cue_out, old.beats, creativity=creativity)
            if loop_a is None:
                l_len = float(min(4, old.beats))
                loop_a = LoopSpec(
                    at_beat=float(max(a_entry.cue_in, a_entry.cue_out - old.beats)),
                    length_beats=l_len, repeats=max(2, int(old.beats // l_len)), mode="repeat", role="loop_out",
                )
            if creativity != "subtle" and old.beats >= 12 and rec_b is not None:
                loop_b = find_best_loop_in(rec_b.analysis, b_entry.cue_in, old.beats, creativity=creativity)
        elif style in ("bass_swap", "eq_blend", "filter_sweep", "stem_vocal_bridge") and creativity != "subtle":
            if old.beats >= 32 or (creativity == "festival" and old.beats >= 16):
                if rec_b is not None:
                    loop_b = find_best_loop_in(rec_b.analysis, b_entry.cue_in, old.beats, creativity=creativity)
                if loop_b is not None and rec_a is not None:
                    loop_a = find_best_loop_out(rec_a.analysis, a_entry.cue_out, old.beats, creativity=creativity)

        use_stems, stem_mode = False, "none"
        if style == "stem_vocal_bridge":
            vb = 0.0
            if rec_b is not None:
                win = rec_b.analysis.profile.slice_beats(b_entry.cue_in, b_entry.cue_in + old.beats)
                vb = float(np.mean(win.vocal_activity))
            use_stems, stem_mode = True, ("vocal_bridge_a" if vb < 0.20 else "vocal_duck_a")
        elif style in ("bass_swap", "eq_blend", "filter_sweep", "loop_out_blend", "drop_swap"):
            stems_ready = (
                old.use_stems
                or importlib.util.find_spec("demucs_mlx") is not None
                or importlib.util.find_spec("demucs") is not None
            )
            if stems_ready and creativity != "subtle" and rec_a is not None and rec_b is not None:
                pa_v = rec_a.analysis.profile.slice_beats(a_entry.cue_out - old.beats, a_entry.cue_out)
                pb_v = rec_b.analysis.profile.slice_beats(b_entry.cue_in, b_entry.cue_in + old.beats)
                tiv_sim = float(np.mean(tiv_beatwise_similarity(pa_v.chroma, pb_v.chroma)))
                rhythm_align = strong_weak_beat_alignment_score(
                    rec_a.analysis.profile, rec_b.analysis.profile, a_entry.cue_out, b_entry.cue_in, old.beats,
                )
                if tiv_sim < 0.68 or camelot < 0.72 or rhythm_align < 0.62:
                    use_stems, stem_mode = True, "drum_swap"

        fx_in: EffectSpec | None = None
        if style == "riser_drop_swap" and creativity != "subtle" and old.beats >= 8:
            fx_in = EffectSpec(
                kind="sub_drop",
                at_beat=float(old.beats // 2),
                duration_beats=min(2.0, float(old.beats - old.beats // 2)),
                params={"start_hz": 90.0, "end_hz": 35.0, "level": 0.34, "decay_beats": 2.0},
            )
        return TransitionSpec(
            from_id=old.from_id, to_id=old.to_id, style=style, beats=old.beats,  # type: ignore[arg-type]
            tempo_ramp=old.tempo_ramp, use_stems=use_stems, stem_mode=stem_mode,  # type: ignore[arg-type]
            fx_out=default_fx_for_style(style, old.beats, camelot),  # type: ignore[arg-type]
            fx_in=fx_in,
            loop_a=loop_a, loop_b=loop_b, curves=curves,
        )

    def _abs_plan_file(file: str, base_dir: Path) -> str:
        p = Path(file).expanduser()
        return str((p if p.is_absolute() else (base_dir / p)).resolve())

    def _window_record(plan: MixPlan, idx: int, base_dir: Path) -> dict[str, Any] | None:
        """Referências e traços da virada `idx`, no formato que o modelo embutido guarda (None sem análises)."""
        entry_a, entry_b = plan.tracks[idx], plan.tracks[idx + 1]
        tr = plan.transitions[idx]
        rec_a = studio.find_track_by_path(entry_a.file, base_dir)
        rec_b = studio.find_track_by_path(entry_b.file, base_dir)
        if rec_a is None or rec_b is None:
            return None
        fits = (
            entry_a.cue_out - tr.beats >= 0
            and entry_a.cue_out <= len(rec_a.analysis.profile)
            and entry_b.cue_in >= 0
            and entry_b.cue_in + tr.beats <= len(rec_b.analysis.profile)
        )
        # A mesma função que o planner usa ao decidir o estilo: o voto cai na faixa de traços que ele consulta
        z, camelot = transition_features(
            rec_a.analysis, rec_b.analysis, entry_a.cue_out, entry_b.cue_in, tr.beats,
            bpm_a=entry_a.bpm, bpm_b=entry_b.bpm,
            shift_a=entry_a.pitch_shift_semitones, shift_b=entry_b.pitch_shift_semitones,
        )
        features = z.tolist() if fits else None
        return {
            "file_a": str(rec_a.path),
            "file_b": str(rec_b.path),
            "analysis_a": str(rec_a.analysis_json) if rec_a.analysis_json else None,
            "analysis_b": str(rec_b.analysis_json) if rec_b.analysis_json else None,
            "cue_out_a": int(entry_a.cue_out),
            "cue_in_b": int(entry_b.cue_in),
            "beats": int(tr.beats),
            "bpm_a": float(entry_a.bpm),
            "bpm_b": float(entry_b.bpm),
            "camelot_score": round(camelot, 4),
            "features": features,
            "features_version": STYLE_FEATURES_VERSION if features is not None else None,
        }

    def _library_analyses() -> list[TrackAnalysis]:
        return [r.analysis for r in studio.list_tracks()]

    def _learning_summary() -> dict[str, Any]:
        """O que o modelo embutido aprendeu, com os nomes dos estilos em pt-BR para a tela."""
        out = studio.style_learner.summary()
        out["recent"] = [
            {
                **item,
                "winner_title": STYLE_TITLES.get(item["winner"], item["winner"]),
                "loser_title": STYLE_TITLES.get(item["loser"], item["loser"]),
            }
            for item in out.get("recent", [])
        ]
        return out

    @app.get("/api/learning")
    def get_learning() -> dict[str, Any]:
        studio.style_learner.ensure_fitted(_library_analyses())
        return _learning_summary()

    @app.post("/api/learning/reset")
    def reset_learning() -> dict[str, Any]:
        """Recomeçar do zero: o modelo volta a ser a regra. Nada é apagado; o que já foi gravado deixa de contar."""
        studio.style_learner.reset()
        return _learning_summary()

    @app.post("/api/plan/transitions/{idx}/ab-test")
    def start_ab_test(idx: int, req: Annotated[AbTestStartRequest | None, Body()] = None) -> dict[str, Any]:
        """Compara às cegas o estilo desta transição com outra opção, para o modelo embutido aprender com o voto.

        - Lado 1: o estilo que está no mix (ou, se você já o rejeitou aqui, o melhor que sobrou).
        - Lado 2: o que o AutoMix escolheria hoje no lugar dele, quando o que aprendeu manda trocar. Senão, a
          alternativa mais forte segundo o modelo, sorteada entre as empatadas (no começo todas empatam).
        - As duas versões são renderizadas do zero pelo mesmo caminho (curvas DDSP + render), e a ordem (qual é
          A, qual é B) é sorteada e fica só no servidor até o voto.
        """
        excluded = {s for s in (req.exclude_styles if req is not None else []) if s in TRANSITION_STYLES}
        with studio._lock:
            plan, _ = studio.snapshot_plan()
            if plan is None or not (0 <= idx < len(plan.transitions)):
                raise HTTPException(status_code=404, detail="Essa transição não existe mais no mix.")
            base_dir = studio.plan_base_dir
            plan = copy.deepcopy(plan)
        entry_a, entry_b = plan.tracks[idx], plan.tracks[idx + 1]
        rec_a = studio.find_track_by_path(entry_a.file, base_dir)
        rec_b = studio.find_track_by_path(entry_b.file, base_dir)
        if rec_a is None or rec_b is None:
            raise HTTPException(
                status_code=400,
                detail="As análises dessas duas músicas não foram encontradas. Analise as músicas de novo.",
            )

        def _run(job: Job) -> dict[str, Any]:
            tr = plan.transitions[idx]
            window = _window_record(plan, idx, base_dir) or {}
            camelot = float(window.get("camelot_score", 0.0))
            b_scale = resolve_tempo_scale(entry_a.bpm, entry_b.bpm)
            if b_scale == 0.5 and (
                len(rec_b.analysis.profile) < 4 or entry_b.cue_in + 2 * tr.beats > len(rec_b.analysis.profile)
            ):
                b_scale = 1.0
            studio.jobs.update(job, progress=0.08, message=ab_test_step(0))
            model = studio.style_learner.ensure_fitted(_library_analyses())
            z = np.asarray(window["features"]) if window.get("features") is not None else np.zeros(STYLE_N_FEATURES)
            rule_style = rule_style_for_window(
                rec_a.analysis, rec_b.analysis, entry_a.cue_out, entry_b.cue_in, tr.beats,
                bpm_a=entry_a.bpm, bpm_b=entry_b.bpm,
            )
            current = tr.style
            # O que o AutoMix escolheria hoje no lugar do estilo do mix (= o que ele aprendeu contra esse estilo)
            choice_now = model.decide(z, current)

            if current not in excluded:
                first, first_role = current, "mix"
            elif choice_now not in excluded:
                first, first_role = choice_now, "model"
            else:
                first, first_role = model.challenger(z, "", exclude=excluded), "alternative"
            if first is not None and choice_now != first and choice_now not in excluded:
                second, second_role = choice_now, "model"
            else:
                second = model.challenger(z, first or "", exclude=excluded) if first is not None else None
                second_role = "alternative"
            if first is None or second is None:
                studio.jobs.update(job, message=AB_TEST_EXHAUSTED)
                fallback = first or current
                return {
                    "same_style": True,
                    "exhausted": True,
                    "style": fallback,
                    "style_title": STYLE_TITLES.get(fallback, fallback),
                    "message": AB_TEST_EXHAUSTED,
                }

            variants: dict[str, TransitionSpec] = {}
            for side, style in (("first", first), ("second", second)):
                stub = _style_variant(plan, idx, style, AutomationCurves.equal_power(33), camelot, base_dir=base_dir)
                curves, _ = optimize_transition_ddsp(
                    rec_a.analysis.profile, rec_b.analysis.profile,
                    cue_out_a=entry_a.cue_out, cue_in_b=entry_b.cue_in, n_beats=tr.beats,
                    style=style, bpm_a=entry_a.bpm, bpm_b=entry_b.bpm, camelot_score=camelot,
                    steps=120, init_curves=None, should_cancel=job.should_cancel,
                    loop_a=stub.loop_a, loop_b=stub.loop_b, stem_mode=stub.stem_mode, b_scale=b_scale,
                    fx_out=stub.fx_out, fx_in=stub.fx_in,
                )
                variants[side] = _style_variant(plan, idx, style, curves, camelot, base_dir=base_dir)
            studio.jobs.update(job, progress=0.45, message=ab_test_step(1))

            order = [("first", first, first_role), ("second", second, second_role)]
            random.SystemRandom().shuffle(order)
            test_id = uuid.uuid4().hex[:12]
            pid = studio.active_project.id
            clips: dict[str, dict[str, Any]] = {}
            for n, (slot, (side, _, _)) in enumerate(zip(("a", "b"), order, strict=True)):
                raise_if_cancelled(job.should_cancel)
                out_wav = studio.workspace_dir / "previews" / f"abtest_{test_id}_{slot}.wav"
                clip = _render_transition_clip(plan, idx, variants[side], out_wav, base_dir=base_dir)
                clips[slot] = {
                    "audio_url": _audio_url_for_artifact(out_wav, studio.workspace_dir, pid),
                    "total_duration_sec": clip["total_duration_sec"],
                    "transition_start_sec": clip["transition_start_sec"],
                    "transition_end_sec": clip["transition_end_sec"],
                }
                studio.jobs.update(job, progress=0.55 + 0.2 * (n + 1), message=ab_test_step(2 + n))

            now_ts = time.time()
            with studio._lock:
                raise_if_cancelled(job.should_cancel)
                stale_ids = [
                    tid for tid, item in studio.ab_tests.items()
                    if now_ts - float(item.get("created_at", 0.0)) > 21600.0
                ]
                for tid in stale_ids:
                    studio.ab_tests.pop(tid, None)
                while len(studio.ab_tests) >= 32:
                    oldest_tid = min(
                        studio.ab_tests,
                        key=lambda tid: float(studio.ab_tests[tid].get("created_at", 0.0)),
                    )
                    studio.ab_tests.pop(oldest_tid, None)
                studio.ab_tests[test_id] = {
                    "test_id": test_id,
                    "created_at": now_ts,
                    **window,
                    "rule_style": rule_style,
                    "current_style": current,
                    "model_style": choice_now,
                    "styles": {"a": order[0][1], "b": order[1][1]},
                    "roles": {"a": order[0][2], "b": order[1][2]},
                }
            return {
                "same_style": False,
                "test_id": test_id,
                "transition_index": idx,
                "from_name": rec_a.name,
                "to_name": rec_b.name,
                "a": clips["a"],
                "b": clips["b"],
            }

        job = studio.jobs.submit("ab_test", _run)
        return {"job_id": job.id}

    @app.post("/api/ab-tests/{test_id}/vote")
    def vote_ab_test(test_id: str, req: AbVoteRequest) -> dict[str, Any]:
        """Grava o voto, ensina o modelo embutido na hora e só então revela o que era cada versão.

        - A ou B: o estilo escolhido ganha do outro.
        - "Nenhuma" + `preferred_style` (o estilo que você usaria): ele ganha dos dois que tocaram.
        - Empate, ou "Nenhuma" sem estilo: fica registrado, mas não muda o modelo.
        - "Nenhuma" com `ask_preferred`: revela as duas versões e espera o estilo que você usaria (os dois que
          tocaram ficam de fora da escolha). Nada é gravado até esse segundo passo.
        """
        if req.choice not in ("a", "b", "same", "neither"):
            raise HTTPException(status_code=400, detail="Voto inválido: escolha A, B, empate ou nenhuma.")
        preferred_style: str | None = None
        if req.preferred_style is not None:
            clean_pref = req.preferred_style.strip()
            if clean_pref:
                if clean_pref not in TRANSITION_STYLES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Estilo preferido inválido: {clean_pref!r}.",
                    )
                preferred_style = clean_pref
        reveal_only = req.choice == "neither" and req.ask_preferred and preferred_style is None
        with studio._lock:
            test = studio.ab_tests.get(test_id)
            if test is not None and test.get("awaiting_preferred") and req.choice != "neither":
                raise HTTPException(
                    status_code=400,
                    detail="Você já marcou Nenhuma: escolha o estilo que usaria ou pule.",
                )
            if test is not None and reveal_only:
                test["awaiting_preferred"] = True
            else:
                test = studio.ab_tests.pop(test_id, None)
        if test is None:
            raise HTTPException(status_code=404, detail="Esse teste de escuta não existe mais. Prepare outro.")
        styles, roles = test["styles"], test["roles"]

        def _title(style: str | None) -> str | None:
            return None if style is None else STYLE_TITLES.get(style, style)

        reveal = {
            "a_role": roles["a"],
            "b_role": roles["b"],
            "a_style": styles["a"],
            "b_style": styles["b"],
            "a_style_title": _title(styles["a"]),
            "b_style_title": _title(styles["b"]),
            "current_style": test["current_style"],
            "current_style_title": _title(test["current_style"]),
        }
        if reveal_only:
            return {
                "winner": "neither", "choice": "neither", **reveal, "needs_preferred": True,
                "preferred_style": None, "preferred_style_title": None, "learned": [],
                "learning": _learning_summary(),
            }
        positive: str | None
        if req.choice == "same":
            winner, positive, rejected = "tie", None, []
        elif req.choice == "neither":
            winner, positive = "neither", preferred_style
            rejected = [s for s in dict.fromkeys([styles["a"], styles["b"]]) if s != positive]
        else:
            other = "b" if req.choice == "a" else "a"
            winner, positive, rejected = roles[req.choice], styles[req.choice], [styles[other]]
            preferred_style = None  # só vale junto com "Nenhuma"
        window_keys = (
            "file_a", "file_b", "analysis_a", "analysis_b", "cue_out_a", "cue_in_b", "beats",
            "bpm_a", "bpm_b", "camelot_score", "features", "features_version",
        )
        studio.append_listening_result({
            "v": 3,
            "test_id": test["test_id"],
            "created_at": test["created_at"],
            "voted_at": time.time(),
            **{k: test.get(k) for k in window_keys},
            "rule_style": test["rule_style"],
            "current_style": test["current_style"],
            "model_style": test["model_style"],
            "style_a": styles["a"],
            "style_b": styles["b"],
            "role_a": roles["a"],
            "role_b": roles["b"],
            "choice": req.choice,
            "winner": winner,
            "positive_style": positive,
            "rejected_styles": rejected,
            "preferred_style": preferred_style,
        })
        studio.style_learner.refit(_library_analyses())
        return {
            "winner": winner,
            "choice": req.choice,
            **reveal,
            "needs_preferred": False,
            "preferred_style": preferred_style,
            "preferred_style_title": _title(preferred_style),
            "learned": [
                {"winner": positive, "winner_title": _title(positive), "loser": r, "loser_title": _title(r)}
                for r in rejected
            ] if positive is not None else [],
            "learning": _learning_summary(),
        }

    # --- Endpoints de Renderização Master & Prévia ---

    @app.post("/api/render")
    def render_full_mix(req: RenderMixRequest, if_match: IfMatch = None) -> dict[str, Any]:
        with studio._lock:
            _require_if_match(if_match)
            plan, base_version = studio.snapshot_plan()
            base_dir = studio.plan_base_dir
        if plan is None:
            raise HTTPException(status_code=400, detail="Crie um mix antes de exportar.")

        plan_changed = False
        if req.target_lufs is not None or req.true_peak_db is not None:
            # Novo volume-alvo/pico: plano novo gravado agora, pelo compare-and-set (nada de mutar no lugar)
            master = MasterConfig(
                sample_rate=plan.master.sample_rate,
                target_lufs=req.target_lufs if req.target_lufs is not None else plan.master.target_lufs,
                true_peak_db=req.true_peak_db if req.true_peak_db is not None else plan.master.true_peak_db,
                energy_arc=plan.master.energy_arc,
                mix_mode=plan.master.mix_mode,
                creativity=plan.master.creativity,
                crossover_low_hz=plan.master.crossover_low_hz,
                crossover_high_hz=plan.master.crossover_high_hz,
            )
            if master != plan.master:
                candidate = MixPlan(
                    tracks=list(plan.tracks), transitions=list(plan.transitions), master=master, notes=list(plan.notes),
                )
                _commit_plan_edit(candidate, base_version, clear_auditions=(), undo_label="Ajuste de volume-alvo")
                plan = candidate
                plan_changed = True
        # O render trabalha numa cópia: edições feitas durante o export não mudam o áudio nem são sobrescritas
        plan = copy.deepcopy(plan)

        def _run(job: Job) -> dict[str, Any]:
            step_counter = [0]
            est_steps = len(plan.tracks) + len(plan.transitions) + 2
            track_ids = [t.id for t in plan.tracks]
            created_files: list[Path] = []

            def _progress(msg: str) -> None:
                raise_if_cancelled(job.should_cancel)  # ponto de checagem entre faixas/transições
                step_counter[0] += 1
                frac = min(0.88, step_counter[0] / max(1, est_steps))
                studio.jobs.update(job, progress=frac, message=render_step(msg, track_ids), log=msg)

            try:
                res = render_mix(
                    plan,
                    base_dir=base_dir,
                    stem_cache_dir=studio.stem_cache_dir,
                    progress=_progress,
                )

                raise_if_cancelled(job.should_cancel)
                ts = int(time.time())
                ext = req.format.lower().lstrip(".")
                if ext not in ("wav", "flac", "mp3", "m4a", "ogg"):
                    ext = "wav"

                pid = studio.active_project.id
                # Sempre salva uma cópia WAV/formato escolhido no workspace para player imediato
                internal_out = studio.workspace_dir / "renders" / f"automix_set_{ts}.{ext}"
                save_audio(res.audio, res.sr, internal_out)
                created_files.append(internal_out)

                preview_url = None
                preview_rel = None
                diagnostic_url = None
                diagnostic_rel = None
                if req.include_preview:
                    raise_if_cancelled(job.should_cancel)
                    studio.jobs.update(job, progress=0.92, message="Preparando a prévia das transições…")
                    prev_audio = extract_transitions_preview_audio(res, margin_seconds=3.5)
                    raise_if_cancelled(job.should_cancel)
                    prev_wav = studio.workspace_dir / "previews" / f"set_preview_{ts}.wav"
                    save_audio(prev_audio, res.sr, prev_wav)
                    created_files.append(prev_wav)
                    preview_rel = _rel_artifact_path(prev_wav, studio.workspace_dir)
                    preview_url = _audio_url_for_artifact(prev_wav, studio.workspace_dir, pid)

                    raise_if_cancelled(job.should_cancel)
                    diag_png = studio.workspace_dir / "previews" / f"set_diagnostic_{ts}.png"
                    render_diagnostic_sheet(plan, res, diag_png)
                    created_files.append(diag_png)
                    diagnostic_rel = _rel_artifact_path(diag_png, studio.workspace_dir)
                    diagnostic_url = _audio_url_for_artifact(diag_png, studio.workspace_dir, pid)

                # Gera waveform resumida do mix final para o player
                raise_if_cancelled(job.should_cancel)
                mix_waveform = compute_rgb_waveform(internal_out, n_bins=360)

                # Gera tracklist e CUE sheet junto ao arquivo exportado
                tracklist, cue_text = build_tracklist_and_cue(
                    plan, res, internal_out.name, title=studio.active_project.name,
                )
                cue_path = internal_out.with_suffix(".cue")
                cue_path.write_text(cue_text, encoding="utf-8")
                created_files.append(cue_path)

                exported_path = str(internal_out)
                if req.output_path:
                    raise_if_cancelled(job.should_cancel)
                    user_dest = Path(req.output_path).expanduser().resolve()
                    save_audio(res.audio, res.sr, user_dest)
                    created_files.append(user_dest)
                    _, user_cue_text = build_tracklist_and_cue(
                        plan, res, user_dest.name, title=studio.active_project.name,
                    )
                    user_cue = user_dest.with_suffix(".cue")
                    user_cue.write_text(user_cue_text, encoding="utf-8")
                    created_files.append(user_cue)
                    exported_path = str(user_dest)

                render_info = {
                    "filename": internal_out.name,
                    "artifact_rel_path": _rel_artifact_path(internal_out, studio.workspace_dir),
                    "preview_rel_path": preview_rel,
                    "diagnostic_rel_path": diagnostic_rel,
                    "cue_rel_path": _rel_artifact_path(cue_path, studio.workspace_dir),
                    "audio_url": _audio_url_for_artifact(internal_out, studio.workspace_dir, pid),
                    "preview_url": preview_url,
                    "diagnostic_url": diagnostic_url,
                    "cue_url": _audio_url_for_artifact(cue_path, studio.workspace_dir, pid),
                    "cue_filename": cue_path.name,
                    "exported_path": exported_path,
                    "duration_seconds": round(res.duration_seconds, 2),
                    "lufs": round(res.lufs, 2),
                    "true_peak_db": round(res.true_peak_db, 2),
                    "sr": res.sr,
                    "transition_spans_sec": [
                        [round(s0 / float(res.sr), 3), round(s1 / float(res.sr), 3)]
                        for s0, s1 in res.transition_offsets
                    ],
                    "tracklist": tracklist,
                    "waveform": mix_waveform,
                }
                # Não grava o plano aqui: esta cópia pode estar velha (o volume-alvo já foi gravado no pedido)
                with studio._lock:
                    raise_if_cancelled(job.should_cancel)
                    studio.last_render = render_info
                    studio.save_project()
                # Trocas de estilo feitas à mão que chegaram até esta exportação ensinam o modelo embutido
                exported_edits = studio.take_exported_style_edits(plan, base_dir)
                for edit in exported_edits:
                    window = _window_record(plan, int(edit["index"]), base_dir)
                    if window is not None:
                        studio.style_learner.record_edit({
                            **window,
                            "from_style": edit["from_style"],
                            "to_style": edit["to_style"],
                            "edited_at": edit.get("edited_at"),
                            "exported_at": time.time(),
                        })
                if exported_edits:
                    studio.style_learner.refit(_library_analyses())
            except OperationCancelled:
                for created in created_files:
                    try:
                        created.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise

            studio.jobs.update(
                job,
                progress=1.0,
                message=f"Mix exportado ({format_duration(res.duration_seconds)})",
                log=f"✓ Exportado em {exported_path} | {res.lufs:.1f} LUFS | {res.true_peak_db:.1f} dBTP",
            )
            return render_info

        job = studio.jobs.submit("render", _run)
        out: dict[str, Any] = {"job_id": job.id}
        if plan_changed:
            out["plan"] = _serialize_plan(studio)
        return out

    # --- Endpoints do FX Lab (Efeitos DJ sincronizados ao BPM) ---

    @app.post("/api/fx/preview")
    def fx_preview(req: FxPreviewRequest) -> dict[str, Any]:
        rec = studio.get_track(req.track_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Música não encontrada na biblioteca.")
        if req.kind not in EFFECT_KINDS:
            raise HTTPException(status_code=400, detail=f"Efeito desconhecido: {req.kind}")

        sr = 44100
        audio, _ = load_audio(rec.path, sr=sr)
        grid = rec.analysis.grid
        spec = EffectSpec(
            kind=req.kind,  # type: ignore[arg-type]
            at_beat=float(req.at_beat),
            duration_beats=float(req.duration_beats),
            params=dict(req.params),
        )

        win_start_beat = max(0.0, req.at_beat - req.margin_beats)
        win_end_beat = min(float(len(grid) - 1), req.at_beat + req.duration_beats + req.margin_beats)
        t0 = grid.time(win_start_beat)
        t1 = max(t0 + 1.0, grid.time(win_end_beat))

        dry_seg = extract_segment(audio, sr, t0, t1)
        dry_seg, _ = normalize_loudness(dry_seg, sr, target_lufs=-14.0)
        wet_seg = apply_track_effects(dry_seg, sr, grid, (spec,), offset_seconds=t0)
        wet_seg = true_peak_limiter(wet_seg, sr, ceiling_db=-1.0)
        dry_seg = true_peak_limiter(dry_seg, sr, ceiling_db=-1.0)

        ts = int(time.time() * 1000)
        wet_path = studio.workspace_dir / "fx" / f"fx_wet_{req.track_id}_{ts}.wav"
        dry_path = studio.workspace_dir / "fx" / f"fx_dry_{req.track_id}_{ts}.wav"
        save_audio(wet_seg, sr, wet_path)
        save_audio(dry_seg, sr, dry_path)

        fx_start_sec = max(0.0, grid.time(req.at_beat) - t0)
        fx_end_sec = max(fx_start_sec + 0.1, grid.time(req.at_beat + req.duration_beats) - t0)

        pid = studio.active_project.id
        data = {
            "track_id": req.track_id,
            "track_name": rec.name,
            "kind": req.kind,
            "at_beat": req.at_beat,
            "duration_beats": req.duration_beats,
            "params": req.params,
            "wet_rel_path": _rel_artifact_path(wet_path, studio.workspace_dir),
            "dry_rel_path": _rel_artifact_path(dry_path, studio.workspace_dir),
            "wet_url": _audio_url_for_artifact(wet_path, studio.workspace_dir, pid),
            "dry_url": _audio_url_for_artifact(dry_path, studio.workspace_dir, pid),
            "window_start_beat": win_start_beat,
            "window_end_beat": win_end_beat,
            "fx_start_sec": round(fx_start_sec, 3),
            "fx_end_sec": round(fx_end_sec, 3),
            "duration_sec": round(wet_seg.shape[1] / float(sr), 3),
            "mel_spectrogram": _compute_mel_matrix(wet_seg, sr, n_mels=48, max_cols=140),
        }
        studio.fx_preview = data
        studio.save_project(touch_updated=False)
        return data

    @app.post("/api/fx/apply-to-plan")
    def fx_apply_to_plan(req: FxApplyToPlanRequest, if_match: IfMatch = None) -> dict[str, Any]:
        plan, base_version = _begin_plan_edit(if_match)
        if plan is None:
            raise HTTPException(status_code=400, detail="Crie um mix antes de adicionar efeitos a ele.")
        rec = studio.get_track(req.track_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Música não encontrada na biblioteca.")

        spec = EffectSpec(
            kind=req.kind,  # type: ignore[arg-type]
            at_beat=float(req.at_beat),
            duration_beats=float(req.duration_beats),
            params=dict(req.params),
        )
        matched_idx = None
        for idx, entry in enumerate(plan.tracks):
            resolved = _resolve_plan_file(entry.file, studio.plan_base_dir)
            if resolved == rec.path.resolve():
                matched_idx = idx
                break
        if matched_idx is None:
            raise HTTPException(status_code=400, detail="Esta música não faz parte do mix atual.")

        old = plan.tracks[matched_idx]
        new_tracks = list(plan.tracks)
        new_tracks[matched_idx] = TrackEntry(
            id=old.id, file=old.file, bpm=old.bpm, key=old.key, lufs=old.lufs,
            cue_in=old.cue_in, cue_out=old.cue_out, analysis=old.analysis,
            pitch_shift_semitones=old.pitch_shift_semitones, gain_db=old.gain_db,
            fx=old.fx + (spec,), loops=old.loops, cuts=old.cuts,
        )
        candidate = MixPlan(
            tracks=new_tracks, transitions=list(plan.transitions), master=plan.master, notes=list(plan.notes),
        )
        _commit_plan_edit(candidate, base_version, clear_auditions=(), undo_label="Efeito aplicado à faixa")
        return {"plan": _serialize_plan(studio)}

    @app.post("/api/fx/export")
    def fx_export(req: FxExportRequest) -> dict[str, Any]:
        rec = studio.get_track(req.track_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Música não encontrada na biblioteca.")

        sr = 44100
        audio, _ = load_audio(rec.path, sr=sr)
        spec = EffectSpec(
            kind=req.kind,  # type: ignore[arg-type]
            at_beat=float(req.at_beat),
            duration_beats=float(req.duration_beats),
            params=dict(req.params),
        )
        processed = apply_track_effects(audio, sr, rec.analysis.grid, (spec,))
        processed, _ = normalize_loudness(processed, sr, target_lufs=req.lufs)
        processed = true_peak_limiter(processed, sr, ceiling_db=-1.0)

        dest = (
            Path(req.output_path).expanduser().resolve()
            if req.output_path
            else (studio.workspace_dir / "fx" / f"{rec.name}_{req.kind}.wav").resolve()
        )
        save_audio(processed, sr, dest)
        studio.register_allowed_file(dest)
        return {"exported_path": str(dest)}

    # --- Endpoints de Roda de Camelot & Compatibilidade Harmônica ---

    @app.get("/api/camelot/matrix")
    def camelot_matrix() -> dict[str, Any]:
        records = studio.list_tracks()
        items = []
        for r in records:
            items.append({
                "track_id": r.track_id,
                "name": r.name,
                "bpm": round(r.analysis.bpm, 1),
                "key": r.analysis.key.camelot,
                "key_short": r.analysis.key.short_name,
                "camelot_num": r.analysis.key.camelot_number,
                "camelot_letter": r.analysis.key.camelot_letter,
                "energy": round(r.analysis.mean_energy, 3),
            })

        pairs: list[dict[str, Any]] = []
        for i in range(len(records)):
            for j in range(len(records)):
                if i == j:
                    continue
                hm = harmonic_compatibility(records[i].analysis.key, records[j].analysis.key, allow_pitch_shift=True)
                if hm.score >= 0.72:
                    pairs.append({
                        "from_id": records[i].track_id,
                        "to_id": records[j].track_id,
                        "score": round(hm.score, 3),
                        "relation": hm.relation,
                        "pitch_shift": hm.pitch_shift,
                    })

        return {"tracks": items, "compatible_pairs": pairs}

    @app.get("/")
    def api_root() -> dict[str, Any]:
        return {
            "name": "AutoMix Studio API",
            "version": __version__,
            "status": "ok",
            "ui": "macos-native",
            "docs": "/api/docs",
        }

    return app


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

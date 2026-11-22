"""Workspace de projetos persistentes do AutoMix Studio.

Cada projeto é uma pasta autocontida contendo:
- `project.json`: metadados, lista de músicas, estado da interface, último render/revisão/FX;
- `mix.yaml`: roteiro ativo salvo automaticamente;
- `uploads/`, `renders/`, `previews/`, `fx/`, `demo_tracks/`: artefatos próprios do projeto;
- `cache/waveforms/`, `cache/analyses/`: caches rápidos para reabrir o projeto instantaneamente.

Recursos compartilhados entre projetos (modelos `.pt`, dataset de transições revisadas pela IA,
cache de stems e registro `studio.json`) ficam na raiz do estúdio (`~/.automix` por padrão).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import unicodedata
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..domain import MixPlan, TrackEntry
from ..io import load_mixplan, save_mixplan

PROJECT_MANIFEST = "project.json"
STUDIO_REGISTRY = "studio.json"
TRAINING_STATE_FILE = "last_train.json"
PROJECT_SCHEMA_VERSION = 1

PROJECT_SUBDIRS = (
    "uploads",
    "renders",
    "previews",
    "fx",
    "reviews",
    "demo_tracks",
    "cache/waveforms",
    "cache/analyses",
)


def default_studio_root() -> Path:
    """Diretório raiz do AutoMix Studio (`$AUTOMIX_HOME` ou `~/.automix`)."""
    override = os.environ.get("AUTOMIX_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".automix").resolve()


def slugify_project_name(name: str) -> str:
    """Converte o nome do projeto em um slug seguro para nome de pasta."""
    norm = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", norm.lower()).strip("-")
    return (slug[:40].rstrip("-") or "projeto")


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def ensure_project_dirs(project_dir: Path) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    for sub in PROJECT_SUBDIRS:
        (project_dir / sub).mkdir(parents=True, exist_ok=True)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Grava JSON de forma atômica (arquivo temporário + `os.replace`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def to_stored_path(target: Path, project_dir: Path) -> tuple[str, str | None]:
    """Armazena caminho absoluto e, quando dentro da pasta do projeto, também o caminho relativo."""
    resolved = target.resolve()
    try:
        rel = resolved.relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        rel = None
    return str(resolved), rel


def from_stored_path(path_str: str | None, rel_path: str | None, project_dir: Path) -> Path | None:
    """Resolve um arquivo salvo no manifesto priorizando o caminho relativo (portabilidade)."""
    if rel_path:
        rel_candidate = (project_dir / rel_path).resolve()
        if rel_candidate.exists():
            return rel_candidate
    if path_str:
        abs_candidate = Path(path_str).expanduser().resolve()
        if abs_candidate.exists():
            return abs_candidate
        if rel_path:
            return (project_dir / rel_path).resolve()
        return abs_candidate
    if rel_path:
        return (project_dir / rel_path).resolve()
    return None


def build_artifact_url(rel_path: str, project_dir: Path, project_id: str) -> str | None:
    """Gera URL `/api/audio/artifact/...` verificando existência e isolamento dentro do projeto."""
    clean_rel = Path(rel_path).as_posix().lstrip("/")
    target = (project_dir / clean_rel).resolve()
    if not is_within(target, project_dir) or not target.exists() or not target.is_file():
        return None
    ts = int(target.stat().st_mtime * 1000)
    return (
        f"/api/audio/artifact/{urllib.parse.quote(clean_rel)}"
        f"?p={urllib.parse.quote(project_id)}&v={ts}"
    )


def extract_artifact_rel_path(url: str | None) -> str | None:
    if not url or not url.startswith("/api/audio/artifact/"):
        return None
    rest = url[len("/api/audio/artifact/") :]
    path_part = rest.split("?", 1)[0]
    return urllib.parse.unquote(path_part) if path_part else None


def waveform_cache_path(project_dir: Path, track_id: str) -> Path:
    return project_dir / "cache" / "waveforms" / f"{track_id}.json"


def analysis_cache_path(project_dir: Path, track_id: str) -> Path:
    return project_dir / "cache" / "analyses" / f"{track_id}.analysis.json"


def save_waveform_cache(project_dir: Path, track_id: str, wf: dict[str, list[float]]) -> None:
    try:
        atomic_write_json(waveform_cache_path(project_dir, track_id), wf)
    except OSError:
        pass


def load_waveform_cache(project_dir: Path, track_id: str) -> dict[str, list[float]] | None:
    data = read_json_safe(waveform_cache_path(project_dir, track_id))
    if not data:
        return None
    if all(isinstance(data.get(k), list) for k in ("amp", "low", "mid", "high")):
        return {k: data[k] for k in ("amp", "low", "mid", "high")}
    return None


def _resolve_plan_ref(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def _format_plan_ref(resolved: Path, new_base_dir: Path) -> str:
    try:
        return resolved.resolve().relative_to(new_base_dir.resolve()).as_posix()
    except ValueError:
        return resolved.resolve().as_posix()


def rebase_mixplan_paths(
    plan: MixPlan,
    old_base_dir: Path,
    new_base_dir: Path,
    *,
    remap_prefixes: list[tuple[Path, Path]] | None = None,
) -> MixPlan:
    """Reescreve caminhos de faixas/análises de um MixPlan para o novo diretório base.

    Arquivos internos do projeto ficam relativos; arquivos externos ficam absolutos para que mover
    ou duplicar o projeto nunca quebre referências.
    """
    prefixes = [(src.resolve(), dst.resolve()) for src, dst in (remap_prefixes or [])]

    def _remap(path_str: str) -> str:
        resolved = _resolve_plan_ref(path_str, old_base_dir)
        for src_prefix, dst_prefix in prefixes:
            if is_within(resolved, src_prefix):
                rel = resolved.relative_to(src_prefix)
                resolved = (dst_prefix / rel).resolve()
                break
        return _format_plan_ref(resolved, new_base_dir)

    new_tracks: list[TrackEntry] = []
    for entry in plan.tracks:
        new_file = _remap(entry.file)
        new_ana = _remap(entry.analysis) if entry.analysis else None
        new_tracks.append(
            TrackEntry(
                id=entry.id,
                file=new_file,
                bpm=entry.bpm,
                key=entry.key,
                lufs=entry.lufs,
                cue_in=entry.cue_in,
                cue_out=entry.cue_out,
                analysis=new_ana,
                pitch_shift_semitones=entry.pitch_shift_semitones,
                gain_db=entry.gain_db,
                fx=entry.fx,
                loops=entry.loops,
                cuts=entry.cuts,
            )
        )
    return MixPlan(
        tracks=new_tracks,
        transitions=list(plan.transitions),
        master=plan.master,
        notes=list(plan.notes),
    )


@dataclass
class ProjectRef:
    """Entrada de um projeto no registro global `studio.json`."""

    id: str
    name: str
    path: Path
    description: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_opened_at: float = field(default_factory=time.time)
    is_managed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "path": str(self.path.resolve()),
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_opened_at": self.last_opened_at,
            "is_managed": self.is_managed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, projects_dir: Path) -> ProjectRef:
        p = Path(str(data["path"])).expanduser().resolve()
        now = time.time()
        return cls(
            id=str(data.get("id") or f"proj_{uuid.uuid4().hex[:8]}"),
            name=str(data.get("name") or p.name or "Projeto"),
            path=p,
            description=str(data.get("description") or ""),
            created_at=float(data.get("created_at") or now),
            updated_at=float(data.get("updated_at") or now),
            last_opened_at=float(data.get("last_opened_at") or now),
            is_managed=bool(data.get("is_managed", is_within(p, projects_dir))),
        )


def inspect_project_summary(ref: ProjectRef, *, active_project_id: str | None) -> dict[str, Any]:
    """Lê resumo leve de um projeto (sem carregar áudio nem YAML)."""
    exists = ref.path.exists() and ref.path.is_dir()
    manifest = read_json_safe(ref.path / PROJECT_MANIFEST) if exists else None

    name = ref.name
    description = ref.description
    updated_at = ref.updated_at
    track_count = 0
    has_plan = False
    transition_count = 0
    estimated_duration_sec: float | None = None
    has_render = False
    review_score: float | None = None

    if manifest:
        if isinstance(manifest.get("name"), str) and manifest["name"].strip():
            name = manifest["name"].strip()
        if isinstance(manifest.get("description"), str):
            description = manifest["description"]
        if isinstance(manifest.get("updated_at"), (int, float)):
            updated_at = max(updated_at, float(manifest["updated_at"]))

        stats = manifest.get("stats")
        if isinstance(stats, dict):
            track_count = int(stats.get("track_count") or 0)
            has_plan = bool(stats.get("has_plan", False))
            transition_count = int(stats.get("transition_count") or 0)
            dur = stats.get("estimated_duration_sec")
            estimated_duration_sec = float(dur) if isinstance(dur, (int, float)) else None
            has_render = bool(stats.get("has_render", False))
            rev = stats.get("review_score")
            review_score = float(rev) if isinstance(rev, (int, float)) else None
        else:
            raw_tracks = manifest.get("tracks")
            if isinstance(raw_tracks, list):
                track_count = len(raw_tracks)
            plan_file = manifest.get("plan_file")
            if isinstance(plan_file, str) and plan_file:
                has_plan = (ref.path / plan_file).exists()
            has_render = isinstance(manifest.get("last_render"), dict)
            last_rev = manifest.get("last_review")
            if isinstance(last_rev, dict) and isinstance(last_rev.get("score_after"), (int, float)):
                review_score = float(last_rev["score_after"])

    return {
        "id": ref.id,
        "name": name,
        "description": description,
        "path": str(ref.path.resolve()),
        "is_managed": ref.is_managed,
        "exists": exists,
        "is_active": ref.id == active_project_id,
        "track_count": track_count,
        "has_plan": has_plan,
        "transition_count": transition_count,
        "estimated_duration_sec": estimated_duration_sec,
        "has_render": has_render,
        "review_score": review_score,
        "created_at": ref.created_at,
        "updated_at": updated_at,
        "last_opened_at": ref.last_opened_at,
    }


def _copy_dir_files(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists() or not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            target = dst_dir / item.name
            if not target.exists():
                try:
                    shutil.copy2(item, target)
                except OSError:
                    pass


def migrate_legacy_gui_dir(studio_root: Path, legacy_dir: Path, audio_exts: set[str]) -> ProjectRef | None:
    """Importa dados legados de `.automix-gui/` na primeira abertura do novo workspace de projetos.

    Não remove nem altera arquivos originais em `.automix-gui/`.
    """
    if not legacy_dir.exists() or not legacy_dir.is_dir():
        return None

    # 1. Modelos treinados e dataset de revisões (compartilhados entre projetos)
    _copy_dir_files(legacy_dir / "models", studio_root / "models")
    legacy_reviewed = legacy_dir / "training" / "reviewed_transitions.jsonl"
    new_reviewed = studio_root / "training" / "reviewed_transitions.jsonl"
    if legacy_reviewed.exists() and not new_reviewed.exists():
        new_reviewed.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(legacy_reviewed, new_reviewed)
        except OSError:
            pass

    legacy_yaml = legacy_dir / "mix.yaml"
    legacy_uploads = [
        p for p in (legacy_dir / "uploads").glob("*") if p.is_file() and p.suffix.lower() in audio_exts
    ] if (legacy_dir / "uploads").exists() else []
    if not legacy_yaml.exists() and not legacy_uploads:
        return None

    # 2. Cria um projeto inicial preservando o mix.yaml e uploads existentes
    proj_id = f"proj_{uuid.uuid4().hex[:8]}"
    proj_dir = (studio_root / "projects" / f"projeto-inicial-{proj_id[-6:]}").resolve()
    ensure_project_dirs(proj_dir)

    _copy_dir_files(legacy_dir / "uploads", proj_dir / "uploads")
    _copy_dir_files(legacy_dir / "demo_tracks", proj_dir / "demo_tracks")

    tracks_manifest: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    plan_file: str | None = None
    has_plan = False
    transition_count = 0

    if legacy_yaml.exists():
        try:
            plan = load_mixplan(legacy_yaml)
            rebased = rebase_mixplan_paths(
                plan,
                old_base_dir=legacy_dir.resolve(),
                new_base_dir=proj_dir,
                remap_prefixes=[
                    (legacy_dir / "uploads", proj_dir / "uploads"),
                    (legacy_dir / "demo_tracks", proj_dir / "demo_tracks"),
                ],
            )
            save_mixplan(rebased, proj_dir / "mix.yaml")
            plan_file = "mix.yaml"
            has_plan = True
            transition_count = len(rebased.transitions)

            for entry in rebased.tracks:
                resolved = _resolve_plan_ref(entry.file, proj_dir)
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                abs_p, rel_p = to_stored_path(resolved, proj_dir)
                ana_abs: str | None = None
                ana_rel: str | None = None
                if entry.analysis:
                    ana_resolved = _resolve_plan_ref(entry.analysis, proj_dir)
                    ana_abs, ana_rel = to_stored_path(ana_resolved, proj_dir)
                tracks_manifest.append({
                    "path": abs_p,
                    "rel_path": rel_p,
                    "analysis_json": ana_abs,
                    "analysis_rel_path": ana_rel,
                })
        except Exception:
            pass

    for up in sorted((proj_dir / "uploads").glob("*")):
        if up.is_file() and up.suffix.lower() in audio_exts:
            rp = up.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                abs_p, rel_p = to_stored_path(rp, proj_dir)
                tracks_manifest.append({"path": abs_p, "rel_path": rel_p, "analysis_json": None})

    now = time.time()
    ref = ProjectRef(
        id=proj_id,
        name="Projeto Inicial",
        path=proj_dir,
        description="Importado automaticamente da sessão anterior.",
        created_at=now,
        updated_at=now,
        last_opened_at=now,
        is_managed=True,
    )
    manifest = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "id": ref.id,
        "name": ref.name,
        "description": ref.description,
        "created_at": ref.created_at,
        "updated_at": ref.updated_at,
        "tracks": tracks_manifest,
        "plan_file": plan_file,
        "active_model_path": None,
        "ui": {"active_tab": "mix" if has_plan else "library"},
        "stats": {
            "track_count": len(tracks_manifest),
            "has_plan": has_plan,
            "transition_count": transition_count,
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
    return ref

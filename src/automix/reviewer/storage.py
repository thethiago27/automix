"""Armazenamento seguro da chave do AI Gateway e arquivo completo de outputs das revisões LLM."""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import ai
import pydantic

if TYPE_CHECKING:
    from .models import ReviewResult

SECRETS_FILENAME = "secrets.json"
SAFE_REVIEW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")


def default_automix_home() -> Path:
    """Diretório raiz compartilhado do AutoMix (`$AUTOMIX_HOME` ou `~/.automix`)."""
    override = os.environ.get("AUTOMIX_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".automix").resolve()


def secrets_file_path(studio_root: Path | None = None) -> Path:
    root = Path(studio_root).expanduser().resolve() if studio_root is not None else default_automix_home()
    return root / SECRETS_FILENAME


def mask_api_key(api_key: str | None) -> str | None:
    """Mascara uma chave de API para exibição segura na interface e `/api/health`."""
    if not api_key:
        return None
    clean = api_key.strip()
    if not clean:
        return None
    if len(clean) >= 10:
        return f"{clean[:4]}••••{clean[-4:]}"
    return "••••"


def _read_secrets_dict(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if mode is not None:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            try:
                os.chmod(tmp, mode)
            except OSError:
                pass
        else:
            tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_saved_gateway_key(studio_root: Path | None = None) -> str | None:
    """Carrega a chave salva em `secrets.json` (se existir e não estiver vazia)."""
    data = _read_secrets_dict(secrets_file_path(studio_root))
    raw = data.get("ai_gateway_api_key")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def save_gateway_key(api_key: str, studio_root: Path | None = None) -> Path:
    """Salva a chave do Vercel AI Gateway com permissão `0o600` e gravação atômica."""
    clean = (api_key or "").strip()
    if not clean:
        raise ValueError("A chave AI_GATEWAY_API_KEY não pode ficar vazia.")
    path = secrets_file_path(studio_root)
    data = _read_secrets_dict(path)
    data["ai_gateway_api_key"] = clean
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, payload, mode=0o600)
    return path


def delete_saved_gateway_key(studio_root: Path | None = None) -> bool:
    """Remove a chave salva de `secrets.json` (e apaga o arquivo se ficar vazio)."""
    path = secrets_file_path(studio_root)
    if not path.exists():
        return False
    data = _read_secrets_dict(path)
    if "ai_gateway_api_key" not in data:
        return False
    data.pop("ai_gateway_api_key", None)
    if not data:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            return False
    else:
        payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(path, payload, mode=0o600)
    return True


def resolve_gateway_api_key(
    api_key: str | None = None,
    *,
    studio_root: Path | None = None,
) -> tuple[str | None, Literal["explicit", "saved", "env", "oidc", "none"]]:
    """Resolve a chave ativa na ordem: explícita > salva no app > variável de ambiente > OIDC."""
    if api_key and api_key.strip():
        return api_key.strip(), "explicit"
    saved = load_saved_gateway_key(studio_root=studio_root)
    if saved:
        return saved, "saved"
    env_key = os.environ.get("AI_GATEWAY_API_KEY", "").strip()
    if env_key:
        return env_key, "env"
    if os.environ.get("VERCEL") == "1" or os.environ.get("VERCEL_OIDC_TOKEN", "").strip():
        return None, "oidc"
    return None, "none"


def make_review_id(created_at: float | None = None) -> str:
    """Gera identificador estável e seguro para arquivos de revisão (`YYYYMMDD_HHMMSS_<hex>`)."""
    ts = time.time() if created_at is None else float(created_at)
    dt = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S")
    return f"{dt}_{uuid.uuid4().hex[:6]}"


def _to_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes: {len(value)}>"
    if isinstance(value, pydantic.BaseModel):
        return _to_json_safe(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _to_json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _serialize_usage(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    out = {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    for key in ("reasoning_tokens", "cache_read_tokens", "cache_write_tokens"):
        val = getattr(usage, key, None)
        if val is not None:
            out[key] = int(val)
    return out


def serialize_ai_messages(
    messages: Sequence[ai.messages.Message],
    *,
    phase: str = "agent",
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Serializa todas as mensagens do SDK `ai` (raciocínio, texto, tool calls e retornos) para JSON."""
    serialized: list[dict[str, Any]] = []
    assistant_turn = 0

    for offset, msg in enumerate(messages):
        if msg.role == "assistant":
            assistant_turn += 1
        turn = assistant_turn if msg.role in ("assistant", "tool") else 0

        parts_out: list[dict[str, Any]] = []
        for part in msg.parts:
            kind = getattr(part, "kind", "unknown")
            if kind in ("text", "reasoning"):
                parts_out.append({"kind": kind, "text": str(getattr(part, "text", ""))})
            elif kind in ("tool_call", "builtin_tool_call"):
                raw_args = str(getattr(part, "tool_args", "") or "")
                parsed_args: Any = raw_args
                if raw_args.strip():
                    try:
                        parsed_args = _to_json_safe(json.loads(raw_args))
                    except Exception:
                        parsed_args = raw_args
                parts_out.append({
                    "kind": kind,
                    "tool_call_id": str(getattr(part, "tool_call_id", "")),
                    "tool_name": str(getattr(part, "tool_name", "")),
                    "tool_args": parsed_args,
                    "tool_args_raw": raw_args,
                })
            elif kind in ("tool_result", "builtin_tool_return"):
                parts_out.append({
                    "kind": kind,
                    "tool_call_id": str(getattr(part, "tool_call_id", "")),
                    "tool_name": str(getattr(part, "tool_name", "")),
                    "is_error": bool(getattr(part, "is_error", False)),
                    "result": _to_json_safe(getattr(part, "result", None)),
                })
            elif kind == "file":
                raw_data = getattr(part, "data", b"")
                size_bytes = len(raw_data) if isinstance(raw_data, (bytes, bytearray, str)) else 0
                parts_out.append({
                    "kind": "file",
                    "media_type": str(getattr(part, "media_type", "")),
                    "filename": getattr(part, "filename", None),
                    "size_bytes": size_bytes,
                })
            else:
                parts_out.append({"kind": str(kind), "data": _to_json_safe(part)})

        entry: dict[str, Any] = {
            "index": start_index + offset,
            "id": str(getattr(msg, "id", "")),
            "role": str(msg.role),
            "phase": phase,
            "turn": turn,
            "parts": parts_out,
        }
        usage_dict = _serialize_usage(getattr(msg, "usage", None))
        if usage_dict is not None:
            entry["usage"] = usage_dict
        serialized.append(entry)

    return serialized


def _format_timestamp(ts: Any) -> str:
    if not isinstance(ts, (int, float)):
        return "—"
    return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")


def render_review_markdown(archive: dict[str, Any]) -> str:
    """Gera relatório Markdown legível com todo o output e transcrição do LLM."""
    review_id = str(archive.get("review_id") or "revisao")
    usage = archive.get("usage") or {}
    lines: list[str] = [
        f"# Revisão LLM — {review_id}",
        "",
        f"- **Data:** {_format_timestamp(archive.get('created_at'))}",
        f"- **Modelo:** `{archive.get('model_id', '')}`",
        f"- **Veredito:** `{archive.get('verdict', '')}`",
        (
            f"- **Nota:** {float(archive.get('score_before', 0.0)):.1f} → "
            f"{float(archive.get('score_after', 0.0)):.1f}/100 "
            f"({float(archive.get('score_delta', 0.0)):+.1f})"
        ),
        (
            f"- **Problemas:** {archive.get('critical_before', 0)}→{archive.get('critical_after', 0)} críticos · "
            f"{archive.get('warning_before', 0)}→{archive.get('warning_after', 0)} avisos"
        ),
        (
            f"- **Turnos:** {archive.get('turns_used', 0)} · "
            f"**Duração:** {float(archive.get('duration_seconds', 0.0)):.2f}s"
        ),
    ]
    if archive.get("project_name"):
        lines.append(f"- **Projeto:** {archive['project_name']}")
    if archive.get("conflict"):
        lines.append("- **Estado:** Guardada como pendente (o mix mudou durante a revisão)")
    if archive.get("user_instructions"):
        lines.append(f"- **Pedido do usuário:** {archive['user_instructions']}")
    if usage.get("total_tokens"):
        tok = (
            f"{usage.get('input_tokens', 0)} in / {usage.get('output_tokens', 0)} out "
            f"({usage.get('total_tokens', 0)} total"
        )
        if usage.get("reasoning_tokens"):
            tok += f", {usage['reasoning_tokens']} reasoning"
        if usage.get("cache_read_tokens"):
            tok += f", {usage['cache_read_tokens']} cache"
        tok += ")"
        lines.append(f"- **Tokens:** {tok}")

    lines.extend(["", "## Resumo", "", str(archive.get("summary") or "(sem resumo)")])

    composition = archive.get("composition")
    if isinstance(composition, dict):
        lines.extend(_render_composition_markdown(composition))

    highlights = archive.get("highlights") or []
    if highlights:
        lines.extend(["", "## Destaques", ""])
        for item in highlights:
            lines.append(f"- {item}")

    changes = archive.get("changes") or []
    if changes:
        lines.extend(["", "## Correções aplicadas", ""])
        for ch in changes:
            lines.append(
                f"{ch.get('step', '?')}. **[{ch.get('target', '')}]** {ch.get('summary', '')} "
                f"({float(ch.get('score_before', 0.0)):.1f}→{float(ch.get('score_after', 0.0)):.1f}) — "
                f"{ch.get('reason', '')}"
            )

    recs = archive.get("remaining_recommendations") or []
    if recs:
        lines.extend(["", "## Recomendações opcionais", ""])
        for rec in recs:
            lines.append(f"- {rec}")

    transcript = archive.get("transcript") or []
    lines.extend(["", "## Transcrição completa do LLM", ""])
    if not transcript:
        lines.append("_(nenhuma mensagem registrada)_")
    for msg in transcript:
        idx = msg.get("index", 0)
        role = msg.get("role", "unknown")
        phase = msg.get("phase", "agent")
        turn = msg.get("turn", 0)
        lines.append(f"### [{idx}] {role} (fase={phase}, turno={turn})")
        lines.append("")
        for part in msg.get("parts") or []:
            kind = part.get("kind")
            if kind == "reasoning":
                text = str(part.get("text") or "").strip()
                if text:
                    lines.extend(["#### Raciocínio (Thinking)", "", text, ""])
            elif kind == "text":
                text = str(part.get("text") or "").strip()
                if text:
                    lines.extend(["#### Texto", "", text, ""])
            elif kind in ("tool_call", "builtin_tool_call"):
                tname = part.get("tool_name", "")
                args_str = json.dumps(part.get("tool_args"), ensure_ascii=False, indent=2)
                lines.extend([f"#### Chamada de ferramenta: `{tname}`", "", "```json", args_str, "```", ""])
            elif kind in ("tool_result", "builtin_tool_return"):
                tname = part.get("tool_name", "")
                err_tag = " (ERRO)" if part.get("is_error") else ""
                res_str = json.dumps(part.get("result"), ensure_ascii=False, indent=2)
                lines.extend([f"#### Retorno da ferramenta: `{tname}`{err_tag}", "", "```json", res_str, "```", ""])
            elif kind == "file":
                fname = part.get("filename") or "anexo"
                mtype = part.get("media_type") or "application/octet-stream"
                lines.extend([f"- _Arquivo anexado:_ `{fname}` ({mtype}, {part.get('size_bytes', 0)} bytes)", ""])
        if msg.get("usage"):
            u = msg["usage"]
            lines.extend([
                f"_Uso do turno: {u.get('input_tokens', 0)} in / {u.get('output_tokens', 0)} out "
                f"({u.get('total_tokens', 0)} total)_",
                "",
            ])

    logs = archive.get("progress_logs") or []
    if logs:
        lines.extend(["## Logs de progresso", ""])
        for entry in logs:
            lines.append(f"- `{entry}`")

    lines.append("")
    return "\n".join(lines)


def _render_composition_markdown(composition: dict[str, Any]) -> list[str]:
    """Seção "Como a IA montou o mix" (modo "Criar com IA"): resumo, escolhas e a transcrição da composição."""
    usage = composition.get("usage") or {}
    lines = [
        "",
        "## Como a IA montou o mix",
        "",
        f"- **Modelo:** `{composition.get('model_id', '')}`",
        (
            f"- **Turnos:** {composition.get('turns_used', 0)} · **Envios:** {composition.get('submissions', 0)} · "
            f"**Duração:** {float(composition.get('duration_seconds', 0.0)):.2f}s"
        ),
    ]
    if usage.get("total_tokens"):
        lines.append(
            f"- **Tokens:** {usage.get('input_tokens', 0)} in / {usage.get('output_tokens', 0)} out "
            f"({usage.get('total_tokens', 0)} total)"
        )
    lines.extend(["", str(composition.get("summary") or "(sem resumo)")])
    for item in composition.get("highlights") or []:
        lines.append(f"- {item}")
    choices = composition.get("choices") or []
    if choices:
        lines.extend(["", "### Escolhas por transição", ""])
        for ch in choices:
            mash = " (mashup)" if ch.get("mashup") else ""
            ref = ch.get("automix_style")
            ref_txt = f" — o AutoMix escolheria `{ref}`" if ref and ref != ch.get("style") else ""
            lines.append(
                f"{int(ch.get('index', 0)) + 1}. {ch.get('from', '')} → {ch.get('to', '')}: `{ch.get('style', '')}`"
                f"{mash}, {ch.get('beats', 0)} batidas (saída {ch.get('cue_out_a', 0)}, entrada "
                f"{ch.get('cue_in_b', 0)}){ref_txt}. {ch.get('reason', '')}".rstrip()
            )
    filled = composition.get("engine_filled") or []
    if filled:
        lines.extend(["", "### Completadas pelo motor", ""])
        for f in filled:
            lines.append(f"- Transição #{int(f.get('index', 0)) + 1}: {f.get('reason', '')}")
    transcript = composition.get("transcript") or []
    if transcript:
        lines.extend(["", "### Transcrição da composição", ""])
        for msg in transcript:
            lines.append(f"#### [{msg.get('index', 0)}] {msg.get('role', 'unknown')}")
            for part in msg.get("parts") or []:
                kind = part.get("kind")
                if kind in ("text", "reasoning") and str(part.get("text") or "").strip():
                    lines.extend(["", str(part.get("text")).strip()])
                elif kind in ("tool_call", "builtin_tool_call"):
                    args = json.dumps(part.get("tool_args"), ensure_ascii=False)
                    lines.extend(["", f"- chamada `{part.get('tool_name', '')}`: `{args[:400]}`"])
                elif kind in ("tool_result", "builtin_tool_return"):
                    res = json.dumps(part.get("result"), ensure_ascii=False)
                    err = " (ERRO)" if part.get("is_error") else ""
                    lines.extend(["", f"- retorno `{part.get('tool_name', '')}`{err}: `{res[:400]}`"])
            lines.append("")
    return lines


def save_compose_failure_archive(details: dict[str, Any], reviews_dir: Path) -> Path:
    """Guarda a composição que não chegou a montar um mix (`<id>_composicao.json`), para conferência.

    Sem `verdict`, o arquivo não aparece na lista de revisões: é só para quem for investigar.
    """
    raw_id = str(details.get("compose_id") or "")
    compose_id = raw_id if SAFE_REVIEW_ID_RE.match(raw_id) else make_review_id(details.get("created_at"))
    target_dir = reviews_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = (target_dir / f"{compose_id}_composicao.json").resolve()
    _atomic_write_text(path, json.dumps(_to_json_safe(details), ensure_ascii=False, indent=2) + "\n")
    return path


def save_review_archive(
    result: ReviewResult,
    reviews_dir: Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Salva o output completo da revisão (`<review_id>.json` e `.md`) para conferência posterior.

    No modo "Criar com IA", `extra_meta["composition"]` traz a composição (escolhas e transcrição), que vai
    no `.json` e numa seção própria do `.md`.
    """
    review_id = (
        result.review_id
        if SAFE_REVIEW_ID_RE.match(result.review_id or "")
        else make_review_id(result.created_at)
    )
    result.review_id = review_id

    target_dir = reviews_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = (target_dir / f"{review_id}.json").resolve()
    md_path = (target_dir / f"{review_id}.md").resolve()

    result.saved_log_path = str(json_path)
    result.saved_markdown_path = str(md_path)

    archive = result.to_dict(include_transcript=True)
    if extra_meta:
        for key, val in extra_meta.items():
            archive[str(key)] = _to_json_safe(val)

    json_text = json.dumps(_to_json_safe(archive), ensure_ascii=False, indent=2) + "\n"
    md_text = render_review_markdown(archive)

    _atomic_write_text(json_path, json_text)
    _atomic_write_text(md_path, md_text)
    return json_path, md_path


def _resolve_safe_review_paths(reviews_dir: Path, review_id: str) -> tuple[Path, Path] | None:
    if not isinstance(review_id, str) or not SAFE_REVIEW_ID_RE.match(review_id):
        return None
    base = reviews_dir.resolve()
    json_path = (base / f"{review_id}.json").resolve()
    md_path = (base / f"{review_id}.md").resolve()
    try:
        json_path.relative_to(base)
        md_path.relative_to(base)
    except ValueError:
        return None
    return json_path, md_path


def list_saved_reviews(reviews_dir: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Lista resumos das revisões salvas no diretório `reviews_dir` (mais recente primeiro)."""
    if not reviews_dir.exists() or not reviews_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for item in reviews_dir.glob("*.json"):
        if item.name.startswith(".") or not SAFE_REVIEW_ID_RE.match(item.stem):
            continue
        try:
            raw = json.loads(item.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict) or "verdict" not in raw or "model_id" not in raw:
            continue

        rid = str(raw.get("review_id") or item.stem)
        md_cand = item.with_suffix(".md")
        transcript = raw.get("transcript") if isinstance(raw.get("transcript"), list) else []
        assistant_count = raw.get("assistant_messages_count")
        if assistant_count is None:
            assistant_count = sum(1 for m in transcript if isinstance(m, dict) and m.get("role") == "assistant")
        tool_count = raw.get("tool_calls_count")
        if tool_count is None:
            tool_count = sum(
                1
                for m in transcript
                if isinstance(m, dict)
                for p in (m.get("parts") or [])
                if isinstance(p, dict) and p.get("kind") in ("tool_call", "builtin_tool_call")
            )
        has_reasoning = raw.get("has_reasoning")
        if has_reasoning is None:
            has_reasoning = any(
                isinstance(p, dict) and p.get("kind") == "reasoning" and str(p.get("text") or "").strip()
                for m in transcript
                if isinstance(m, dict)
                for p in (m.get("parts") or [])
            )

        summaries.append({
            "review_id": rid,
            "created_at": float(raw.get("created_at") or item.stat().st_mtime),
            "duration_seconds": float(raw.get("duration_seconds") or 0.0),
            "model_id": str(raw.get("model_id") or ""),
            "verdict": str(raw.get("verdict") or "approved"),
            "summary": str(raw.get("summary") or ""),
            "score_before": float(raw.get("score_before") or 0.0),
            "score_after": float(raw.get("score_after") or 0.0),
            "score_delta": float(raw.get("score_delta") or 0.0),
            "critical_before": int(raw.get("critical_before") or 0),
            "critical_after": int(raw.get("critical_after") or 0),
            "warning_before": int(raw.get("warning_before") or 0),
            "warning_after": int(raw.get("warning_after") or 0),
            "changes_count": len(raw.get("changes") or []),
            "turns_used": int(raw.get("turns_used") or 0),
            "usage": dict(raw.get("usage") or {}),
            "user_instructions": raw.get("user_instructions"),
            "assistant_messages_count": int(assistant_count),
            "tool_calls_count": int(tool_count),
            "has_reasoning": bool(has_reasoning),
            "conflict": bool(raw.get("conflict", False)),
            "saved_log_path": raw.get("saved_log_path") or str(item.resolve()),
            "saved_markdown_path": raw.get("saved_markdown_path") or (
                str(md_cand.resolve()) if md_cand.exists() else None
            ),
        })

    summaries.sort(key=lambda r: (r["created_at"], r["review_id"]), reverse=True)
    return summaries[: max(1, int(limit))]


def load_saved_review(reviews_dir: Path, review_id: str) -> dict[str, Any] | None:
    """Carrega o arquivo completo de uma revisão salva (incluindo `transcript` e `progress_logs`)."""
    paths = _resolve_safe_review_paths(reviews_dir, review_id)
    if paths is None:
        return None
    json_path, md_path = paths
    if not json_path.exists() or not json_path.is_file():
        return None
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    raw.setdefault("review_id", review_id)
    raw.setdefault("saved_log_path", str(json_path))
    if md_path.exists():
        raw.setdefault("saved_markdown_path", str(md_path))
    return raw


def delete_saved_review(reviews_dir: Path, review_id: str) -> bool:
    """Remove os arquivos `.json` e `.md` de uma revisão salva."""
    paths = _resolve_safe_review_paths(reviews_dir, review_id)
    if paths is None:
        return False
    json_path, md_path = paths
    removed = False
    for path in (json_path, md_path):
        if path.exists() and path.is_file():
            try:
                path.unlink()
                removed = True
            except OSError:
                pass
    return removed

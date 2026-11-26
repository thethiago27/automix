"""Armazenamento seguro da chave Gemini e arquivo completo de outputs das revisões LLM."""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pydantic

if TYPE_CHECKING:
    from .models import ReviewResult

SECRETS_FILENAME = "secrets.json"
GEMINI_SECRET_FIELD = "gemini_api_key"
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


def load_saved_gemini_key(studio_root: Path | None = None) -> str | None:
    """Carrega a chave Gemini salva em `secrets.json` (se existir e não estiver vazia)."""
    data = _read_secrets_dict(secrets_file_path(studio_root))
    raw = data.get(GEMINI_SECRET_FIELD)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def save_gemini_key(api_key: str, studio_root: Path | None = None) -> Path:
    """Salva a chave `GEMINI_API_KEY` com permissão `0o600` e gravação atômica."""
    clean = (api_key or "").strip()
    if not clean:
        raise ValueError("A chave GEMINI_API_KEY não pode ficar vazia.")
    path = secrets_file_path(studio_root)
    data = _read_secrets_dict(path)
    data[GEMINI_SECRET_FIELD] = clean
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, payload, mode=0o600)
    return path


def delete_saved_gemini_key(studio_root: Path | None = None) -> bool:
    """Remove a chave Gemini salva de `secrets.json` (e apaga o arquivo se ficar vazio)."""
    path = secrets_file_path(studio_root)
    if not path.exists():
        return False
    data = _read_secrets_dict(path)
    if GEMINI_SECRET_FIELD not in data:
        return False
    data.pop(GEMINI_SECRET_FIELD, None)
    if not data:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            return False
    else:
        payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(path, payload, mode=0o600)
    return True


def resolve_gemini_api_key(
    api_key: str | None = None,
    *,
    studio_root: Path | None = None,
) -> tuple[str | None, Literal["explicit", "saved", "env", "vertex", "none"]]:
    """Resolve a credencial ativa na ordem: explícita > salva no app > variável de ambiente > Vertex ADC."""
    if api_key and api_key.strip():
        return api_key.strip(), "explicit"
    saved = load_saved_gemini_key(studio_root=studio_root)
    if saved:
        return saved, "saved"
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key:
            return env_key, "env"
    if (
        os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("true", "1")
        or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().lower() in ("true", "1")
    ):
        return None, "vertex"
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


def serialize_usage_metadata(usage: Any) -> dict[str, int]:
    """Normaliza `UsageMetadata` do Google Antigravity SDK para o formato padrão do AutoMix."""
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or usage.get("prompt_token_count") or 0)
        cand = int(usage.get("candidates_token_count") or 0)
        thoughts = usage.get("thoughts_token_count", usage.get("reasoning_tokens"))
        out = int(usage.get("output_tokens") or (cand + int(thoughts or 0)))
        tot = int(usage.get("total_tokens") or usage.get("total_token_count") or (inp + out))
        cached = usage.get("cached_content_token_count", usage.get("cache_read_tokens"))
    else:
        inp = int(getattr(usage, "prompt_token_count", None) or getattr(usage, "input_tokens", None) or 0)
        cand = int(getattr(usage, "candidates_token_count", None) or 0)
        thoughts = getattr(usage, "thoughts_token_count", None)
        if thoughts is None:
            thoughts = getattr(usage, "reasoning_tokens", None)
        raw_out = getattr(usage, "output_tokens", None)
        out = int(raw_out) if raw_out is not None else int(cand + int(thoughts or 0))
        raw_tot = getattr(usage, "total_token_count", None) or getattr(usage, "total_tokens", None)
        tot = int(raw_tot) if raw_tot is not None else (inp + out)
        cached = getattr(usage, "cached_content_token_count", None)
        if cached is None:
            cached = getattr(usage, "cache_read_tokens", None)

    result: dict[str, int] = {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
    }
    if thoughts is not None:
        result["reasoning_tokens"] = int(thoughts)
    if cached is not None:
        result["cache_read_tokens"] = int(cached)
    return result


def serialize_file_attachment(
    data: bytes | bytearray | str,
    *,
    media_type: str,
    filename: str | None = None,
) -> dict[str, Any]:
    """Serializa apenas os metadados de um anexo multimodal (nunca grava bytes crus na transcrição)."""
    size_bytes = len(data) if isinstance(data, (bytes, bytearray, str)) else 0
    return {
        "kind": "file",
        "media_type": str(media_type),
        "filename": filename,
        "size_bytes": size_bytes,
    }


class TranscriptRecorder:
    """Constrói a transcrição estruturada do Google Antigravity SDK no formato JSON/Markdown do estúdio."""

    def __init__(self, *, phase: str = "agent", start_index: int = 0) -> None:
        self.phase = phase
        self.start_index = int(start_index)
        self._messages: list[dict[str, Any]] = []
        self._current_assistant: dict[str, Any] | None = None
        self._current_tool: dict[str, Any] | None = None
        self._current_step_key: str | None = None
        self._assistant_turn = 0
        self._pending_call_ids: dict[str, list[str]] = {}
        self._recorded_result_ids: set[str] = set()
        self._call_seq = 0

    @property
    def turns_used(self) -> int:
        return self._assistant_turn

    @property
    def has_pending_calls(self) -> bool:
        return any(bool(q) for q in self._pending_call_ids.values())

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def _flush_tool(self) -> None:
        if self._current_tool is not None:
            if self._current_tool["parts"]:
                self._messages.append(self._current_tool)
            self._current_tool = None

    def _flush_assistant(self) -> None:
        if self._current_assistant is not None:
            if self._current_assistant["parts"]:
                self._messages.append(self._current_assistant)
            self._current_assistant = None

    def _ensure_assistant(self, step_key: str | None = None) -> dict[str, Any]:
        # Se vier continuação do mesmo passo do modelo (ex.: chamadas paralelas de ferramentas),
        # mantém o mesmo número de turno sem inflar `turns_used`.
        same_step = step_key is not None and step_key == self._current_step_key
        if self._current_tool is not None:
            self._flush_tool()
        if self._current_assistant is None:
            if not same_step or self._assistant_turn == 0:
                self._assistant_turn += 1
            if step_key is not None:
                self._current_step_key = step_key
            self._current_assistant = {
                "id": self._new_id("ast"),
                "role": "assistant",
                "phase": self.phase,
                "turn": self._assistant_turn,
                "parts": [],
            }
        elif step_key is not None and self._current_step_key is None:
            self._current_step_key = step_key
        return self._current_assistant

    def add_system(self, text: str) -> None:
        self._flush_assistant()
        self._flush_tool()
        self._current_step_key = None
        self._messages.append({
            "id": self._new_id("sys"),
            "role": "system",
            "phase": self.phase,
            "turn": 0,
            "parts": [{"kind": "text", "text": str(text)}],
        })

    def add_user(self, text: str, *, attachments: list[dict[str, Any]] | None = None) -> None:
        self._flush_assistant()
        self._flush_tool()
        self._current_step_key = None
        parts: list[dict[str, Any]] = [{"kind": "text", "text": str(text)}]
        if attachments:
            parts.extend(dict(a) for a in attachments)
        self._messages.append({
            "id": self._new_id("usr"),
            "role": "user",
            "phase": self.phase,
            "turn": 0,
            "parts": parts,
        })

    def add_thought(self, text: str, *, step_key: str | None = None) -> None:
        if not text:
            return
        msg = self._ensure_assistant(step_key=step_key)
        parts = msg["parts"]
        if parts and parts[-1].get("kind") == "reasoning":
            parts[-1]["text"] += str(text)
        else:
            parts.append({"kind": "reasoning", "text": str(text)})

    def add_text(self, text: str, *, step_key: str | None = None) -> None:
        if not text:
            return
        msg = self._ensure_assistant(step_key=step_key)
        parts = msg["parts"]
        if parts and parts[-1].get("kind") == "text":
            parts[-1]["text"] += str(text)
        else:
            parts.append({"kind": "text", "text": str(text)})

    def add_tool_call(
        self,
        tool_name: str,
        tool_args: Any,
        *,
        tool_call_id: str | None = None,
        step_key: str | None = None,
    ) -> str:
        msg = self._ensure_assistant(step_key=step_key)
        self._call_seq += 1
        call_id = (tool_call_id or "").strip() or f"call_{self._call_seq}_{tool_name}"
        safe_args = _to_json_safe(tool_args if tool_args is not None else {})
        raw_args = json.dumps(safe_args, ensure_ascii=False)
        msg["parts"].append({
            "kind": "tool_call",
            "tool_call_id": call_id,
            "tool_name": str(tool_name),
            "tool_args": safe_args,
            "tool_args_raw": raw_args,
        })
        self._pending_call_ids.setdefault(str(tool_name), []).append(call_id)
        return call_id

    def add_tool_result(
        self,
        tool_name: str,
        result: Any,
        *,
        tool_call_id: str | None = None,
        is_error: bool = False,
    ) -> None:
        self._flush_assistant()
        name = str(tool_name)
        resolved_id = (tool_call_id or "").strip()
        if not resolved_id:
            queue = self._pending_call_ids.get(name)
            if queue:
                resolved_id = queue.pop(0)
            else:
                self._call_seq += 1
                resolved_id = f"call_{self._call_seq}_{name}"
        elif resolved_id in self._recorded_result_ids:
            return
        else:
            queue = self._pending_call_ids.get(name)
            if queue and resolved_id in queue:
                queue.remove(resolved_id)

        self._recorded_result_ids.add(resolved_id)
        if self._current_tool is None:
            self._current_tool = {
                "id": self._new_id("tol"),
                "role": "tool",
                "phase": self.phase,
                "turn": self._assistant_turn,
                "parts": [],
            }
        self._current_tool["parts"].append({
            "kind": "tool_result",
            "tool_call_id": resolved_id,
            "tool_name": name,
            "is_error": bool(is_error),
            "result": _to_json_safe(result),
        })

    def last_assistant_text(self) -> str:
        candidates = list(self._messages)
        if self._current_assistant is not None:
            candidates.append(self._current_assistant)
        for msg in reversed(candidates):
            if msg.get("role") != "assistant":
                continue
            chunks = [
                str(p.get("text") or "")
                for p in (msg.get("parts") or [])
                if p.get("kind") == "text"
            ]
            joined = "".join(chunks).strip()
            if joined:
                return joined
        return ""

    def finalize(self, *, usage: dict[str, int] | None = None) -> list[dict[str, Any]]:
        self._flush_assistant()
        self._flush_tool()
        if usage and usage.get("total_tokens"):
            for msg in reversed(self._messages):
                if msg.get("role") == "assistant":
                    msg["usage"] = dict(usage)
                    break
        out: list[dict[str, Any]] = []
        for offset, msg in enumerate(self._messages):
            entry = dict(msg)
            entry["index"] = self.start_index + offset
            out.append(entry)
        return out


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

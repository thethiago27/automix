"""Persistência JSON de análises musicais (`.analysis.json`).

O cache guarda uma impressão digital do áudio que o gerou (`source`: nome, tamanho, data e SHA-1) e só
é devolvido para esse áudio. Sem isso, `track.flac` recebia a análise de `track.wav` e um arquivo
trocado no mesmo caminho continuava com a análise antiga.
"""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..domain import TrackAnalysis

_SUFFIX = ".analysis.json"

# `(análise, caminho do áudio) -> bool`: diz, decodificando o áudio, se a análise foi feita a partir dele.
# Vem de fora (`analysis.analysis_matches_audio`) para este módulo não depender do pipeline de análise.
ContentCheck = Callable[[TrackAnalysis, Path], bool]


def _dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _write_text_atomic(dest: Path, text: str) -> None:
    """Grava por arquivo temporário + `os.replace`: uma interrupção não deixa um JSON truncado."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _source_fingerprint(audio: Path, *, with_hash: bool = True) -> dict[str, Any]:
    stat = audio.stat()
    fingerprint: dict[str, Any] = {"name": audio.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if with_hash:
        with audio.open("rb") as fh:
            fingerprint["sha1"] = hashlib.file_digest(fh, "sha1").hexdigest()
    return fingerprint


def _same_name(a: str, b: str) -> bool:
    # No macOS o mesmo nome acentuado pode chegar em NFC ou NFD, conforme a origem do caminho
    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)


def _sidecar_candidates(audio: Path) -> tuple[Path, Path]:
    """Caches possíveis ao lado do áudio: `<nome-base>.analysis.json` e `<nome completo>.analysis.json`."""
    return audio.with_suffix(_SUFFIX), audio.with_name(audio.name + _SUFFIX)


def _cache_owner_name(json_path: Path) -> str | None:
    """Nome do áudio para o qual o cache foi gerado; `None` se o cache não existe ou está ilegível."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        source = data.get("source")
        raw = source["name"] if isinstance(source, dict) else data["file"]
        return Path(str(raw)).name or None
    except Exception:
        return None


def save_analysis(
    analysis: TrackAnalysis,
    path: Path | str,
    source: Path | str | None = None,
    *,
    hash_source: bool = True,
) -> Path:
    """Grava a análise em `path`; com `source` (o áudio analisado), grava junto a impressão digital dele.

    `hash_source=False` deixa o SHA-1 de fora (não relê o áudio): o cache passa a exigir a mesma data.
    """
    data = analysis.to_dict()
    if source is not None:
        try:
            data["source"] = _source_fingerprint(Path(source), with_hash=hash_source)
        except OSError:
            pass  # áudio inacessível: fica sem impressão digital e vale a regra dos caches antigos
    dest = Path(path)
    _write_text_atomic(dest, _dumps(data))
    return dest


def load_analysis(path: Path | str) -> TrackAnalysis:
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    return TrackAnalysis.from_dict(data)


def load_analysis_for(
    audio_path: Path | str,
    json_path: Path | str,
    verify_legacy: ContentCheck | None = None,
) -> TrackAnalysis | None:
    """Carrega a análise de `json_path` só se ela pertence a `audio_path` no estado atual do arquivo.

    Devolve `None`, nunca exceção, quando o cache não existe, está corrompido ou foi gerado para outro
    áudio. Tamanho e data iguais validam direto; se só a data mudou (cópia, backup restaurado), o SHA-1
    do conteúdo decide.

    Cache antigo, sem impressão digital, não guarda nada do arquivo de áudio, e as datas não provam que
    ele é o mesmo (um áudio trocado por outro mais antigo passaria). Só vale se foi gerado para um
    arquivo de mesmo nome e `verify_legacy` confirmar pelo conteúdo; sem `verify_legacy`, não vale. Ao
    ser aceito, ganha a impressão digital e a conferência não se repete.
    """
    audio, src = Path(audio_path), Path(json_path)
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
        analysis = TrackAnalysis.from_dict(data)
        stat = audio.stat()
        source = data.get("source")
        if source is None:
            if verify_legacy is None or not _same_name(Path(analysis.file).name, audio.name):
                return None
            if not verify_legacy(analysis, audio):
                return None
            current = _source_fingerprint(audio)
        else:
            if int(source["size"]) != stat.st_size:
                return None
            if int(source["mtime_ns"]) == stat.st_mtime_ns:
                return analysis
            current = _source_fingerprint(audio)
            if source["sha1"] != current["sha1"]:
                return None
    except Exception:  # qualquer falha de leitura, de formato ou da conferência conta como "sem cache"
        return None
    try:
        # Melhor esforço: regrava a impressão digital para a próxima leitura validar sem reler o áudio
        _write_text_atomic(src, _dumps({**data, "source": current}))
    except OSError:
        pass
    return analysis


def find_sidecar_analysis(
    audio_path: Path | str,
    verify_legacy: ContentCheck | None = None,
) -> tuple[TrackAnalysis, Path] | None:
    """Análise em cache ao lado do áudio e o caminho dela, se houver uma que pertença a ele.

    `verify_legacy` tem o mesmo papel que em `load_analysis_for`.
    """
    audio = Path(audio_path)
    for cand in dict.fromkeys(_sidecar_candidates(audio)):
        analysis = load_analysis_for(audio, cand, verify_legacy)
        if analysis is not None:
            return analysis, cand
    return None


def sidecar_analysis_path(audio_path: Path | str) -> Path:
    """Onde gravar o cache de `audio_path` sem pisar no de outro áudio.

    É `<nome-base>.analysis.json`, salvo quando esse arquivo já é o cache de outro áudio existente de
    mesmo nome-base (`track.wav` ao lado de `track.flac`); nesse caso, `<nome completo>.analysis.json`.
    """
    audio = Path(audio_path)
    primary, alternate = _sidecar_candidates(audio)
    owner = _cache_owner_name(primary)
    if owner is None or _same_name(owner, audio.name) or not audio.with_name(owner).exists():
        return primary
    return alternate

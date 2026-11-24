"""Adaptador Python para Apple MusicUnderstanding (macOS 27+) via CLI Swift `AutoMixAnalyzer`.

Separa I/O de subprocesso (descoberta de binário, `--check`, single-track e `--batch` NDJSON)
das funções puras de projeção sobre `BeatGrid`, permitindo testes determinísticos 100% offline.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from ..domain import BeatGrid, KeySegment, MusicalKey, harmonic_compatibility
from ..domain.harmony import PITCH_CLASSES

logger = logging.getLogger(__name__)

AnalysisBackend = Literal["auto", "apple", "neural", "librosa"]
ANALYSIS_BACKENDS: tuple[AnalysisBackend, ...] = ("auto", "apple", "neural", "librosa")
ALL_APPLE_ANALYSES: tuple[str, ...] = (
    "rhythm",
    "key",
    "loudness",
    "pace",
    "structure",
    "instrumentActivity",
)

# Formatos não abertos nativamente por AVURLAsset no macOS
_AVASSET_UNSUPPORTED_EXTS: frozenset[str] = frozenset({".ogg", ".oga", ".opus"})

# Mapeamento de todos os 17 casos de KeyResult.Tonic (+ grafias musicais comuns) -> pitch class 0..11
_TONIC_TO_PC: dict[str, int] = {
    "c": 0,
    "bsharp": 0,
    "b#": 0,
    "csharp": 1,
    "c#": 1,
    "dflat": 1,
    "db": 1,
    "d": 2,
    "dsharp": 3,
    "d#": 3,
    "eflat": 3,
    "eb": 3,
    "e": 4,
    "fflat": 4,
    "fb": 4,
    "f": 5,
    "esharp": 5,
    "e#": 5,
    "fsharp": 6,
    "f#": 6,
    "gflat": 6,
    "gb": 6,
    "g": 7,
    "gsharp": 8,
    "g#": 8,
    "aflat": 8,
    "ab": 8,
    "a": 9,
    "asharp": 10,
    "a#": 10,
    "bflat": 10,
    "bb": 10,
    "b": 11,
    "cflat": 11,
    "cb": 11,
}

# Cache de `--check` por (caminho_binario, mtime_ns)
_AVAILABILITY_CACHE: dict[tuple[str, int], bool] = {}


class AppleMusicAnalysisError(RuntimeError):
    """Erro retornado ou encontrado ao executar o analisador Apple MusicUnderstanding."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def tonic_to_pitch_class(tonic: str) -> int:
    """Converte nome de tônica Apple (`cSharp`, `dFlat`, `a`, etc.) ou cifra (`F#`, `Bb`) em pitch class 0..11."""
    cleaned = tonic.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if cleaned not in _TONIC_TO_PC:
        raise ValueError(f"tônica Apple MusicUnderstanding desconhecida: {tonic!r}")
    return _TONIC_TO_PC[cleaned]


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _normalize_mode(raw: Any) -> Literal["major", "minor"]:
    s = str(raw or "").strip().lower()
    if s in ("minor", "min", "m"):
        return "minor"
    if s in ("major", "maj"):
        return "major"
    raise ValueError(f"modo tonal desconhecido: {raw!r}")


@dataclass(frozen=True)
class AppleTimeRange:
    start: float
    end: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleTimeRange | None:
        start = _finite_float(data.get("start"))
        end = _finite_float(data.get("end"))
        if start is None or end is None or end < start:
            return None
        return cls(start=start, end=end)


@dataclass(frozen=True)
class AppleTimedValue:
    time: float
    value: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleTimedValue | None:
        t = _finite_float(data.get("time"))
        v = _finite_float(data.get("value"))
        if t is None or v is None:
            return None
        return cls(time=t, value=v)


@dataclass(frozen=True)
class AppleRangedValue:
    start: float
    end: float
    value: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleRangedValue | None:
        start = _finite_float(data.get("start"))
        end = _finite_float(data.get("end"))
        val = _finite_float(data.get("value"))
        if start is None or end is None or val is None or end < start:
            return None
        return cls(start=start, end=end, value=val)


@dataclass(frozen=True)
class AppleRhythmResult:
    bpm: float | None
    beats: tuple[float, ...]
    bars: tuple[float, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleRhythmResult:
        bpm = _finite_float(data.get("bpm"))
        if bpm is not None and bpm <= 0.0:
            bpm = None
        beats = tuple(
            v for raw in (data.get("beats") or ()) if (v := _finite_float(raw)) is not None
        )
        bars = tuple(
            v for raw in (data.get("bars") or ()) if (v := _finite_float(raw)) is not None
        )
        return cls(bpm=bpm, beats=beats, bars=bars)


@dataclass(frozen=True)
class AppleKeyRange:
    start: float
    end: float
    tonic: str
    pitch_class: int
    mode: Literal["major", "minor"]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleKeyRange | None:
        start = _finite_float(data.get("start"))
        end = _finite_float(data.get("end"))
        if start is None or end is None or end < start:
            return None
        raw_pc = data.get("pitch_class")
        raw_tonic = str(data.get("tonic") or "").strip()
        if raw_pc is not None and not isinstance(raw_pc, bool):
            try:
                pc = int(raw_pc)
            except (TypeError, ValueError):
                return None
            if not (0 <= pc <= 11):
                return None
            tonic_str = raw_tonic or PITCH_CLASSES[pc].lower()
        elif raw_tonic:
            try:
                pc = tonic_to_pitch_class(raw_tonic)
            except ValueError:
                return None
            tonic_str = raw_tonic
        else:
            return None
        try:
            mode = _normalize_mode(data.get("mode"))
        except ValueError:
            return None
        return cls(start=start, end=end, tonic=tonic_str, pitch_class=pc, mode=mode)


@dataclass(frozen=True)
class AppleKeyResult:
    ranges: tuple[AppleKeyRange, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleKeyResult:
        ranges: list[AppleKeyRange] = []
        for item in data.get("ranges") or ():
            if isinstance(item, dict):
                kr = AppleKeyRange.from_dict(item)
                if kr is not None:
                    ranges.append(kr)
        return cls(ranges=tuple(ranges))


@dataclass(frozen=True)
class AppleLoudnessResult:
    integrated: float | None
    peak: float | None
    momentary: tuple[AppleTimedValue, ...]
    short_term: tuple[AppleTimedValue, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleLoudnessResult:
        mom = tuple(
            tv
            for item in (data.get("momentary") or ())
            if isinstance(item, dict) and (tv := AppleTimedValue.from_dict(item)) is not None
        )
        st = tuple(
            tv
            for item in (data.get("short_term") or ())
            if isinstance(item, dict) and (tv := AppleTimedValue.from_dict(item)) is not None
        )
        return cls(
            integrated=_finite_float(data.get("integrated")),
            peak=_finite_float(data.get("peak")),
            momentary=mom,
            short_term=st,
        )


@dataclass(frozen=True)
class ApplePaceResult:
    ranges: tuple[AppleRangedValue, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ApplePaceResult:
        ranges = tuple(
            rv
            for item in (data.get("ranges") or ())
            if isinstance(item, dict) and (rv := AppleRangedValue.from_dict(item)) is not None
        )
        return cls(ranges=ranges)


@dataclass(frozen=True)
class AppleStructureResult:
    sections: tuple[AppleTimeRange, ...]
    segments: tuple[AppleTimeRange, ...]
    phrases: tuple[AppleTimeRange, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleStructureResult:
        def _parse_ranges(key: str) -> tuple[AppleTimeRange, ...]:
            return tuple(
                tr
                for item in (data.get(key) or ())
                if isinstance(item, dict) and (tr := AppleTimeRange.from_dict(item)) is not None
            )

        return cls(
            sections=_parse_ranges("sections"),
            segments=_parse_ranges("segments"),
            phrases=_parse_ranges("phrases"),
        )


@dataclass(frozen=True)
class AppleInstrumentActivityResult:
    activity: dict[str, tuple[AppleTimedValue, ...]]
    ranges: dict[str, tuple[AppleTimeRange, ...]]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleInstrumentActivityResult:
        raw_act = data.get("activity") or {}
        activity: dict[str, tuple[AppleTimedValue, ...]] = {}
        if isinstance(raw_act, dict):
            for inst, series in raw_act.items():
                if isinstance(series, list):
                    activity[str(inst)] = tuple(
                        tv
                        for item in series
                        if isinstance(item, dict) and (tv := AppleTimedValue.from_dict(item)) is not None
                    )
        raw_rng = data.get("ranges") or {}
        ranges: dict[str, tuple[AppleTimeRange, ...]] = {}
        if isinstance(raw_rng, dict):
            for inst, rng_list in raw_rng.items():
                if isinstance(rng_list, list):
                    ranges[str(inst)] = tuple(
                        tr
                        for item in rng_list
                        if isinstance(item, dict) and (tr := AppleTimeRange.from_dict(item)) is not None
                    )
        return cls(activity=activity, ranges=ranges)


@dataclass(frozen=True)
class AppleMusicResult:
    """Resultado completo decodificado do JSON emitido por `AutoMixAnalyzer`."""

    schema_version: int
    path: str
    available: bool
    rhythm: AppleRhythmResult | None = None
    key: AppleKeyResult | None = None
    loudness: AppleLoudnessResult | None = None
    pace: ApplePaceResult | None = None
    structure: AppleStructureResult | None = None
    instrument_activity: AppleInstrumentActivityResult | None = None
    error: str | None = None
    code: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppleMusicResult:
        if not isinstance(data, dict):
            raise ValueError("payload AppleMusicResult precisa ser um objeto JSON")
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            path=str(data.get("path", "")),
            available=bool(data.get("available", False)),
            rhythm=AppleRhythmResult.from_dict(data["rhythm"]) if isinstance(data.get("rhythm"), dict) else None,
            key=AppleKeyResult.from_dict(data["key"]) if isinstance(data.get("key"), dict) else None,
            loudness=(
                AppleLoudnessResult.from_dict(data["loudness"]) if isinstance(data.get("loudness"), dict) else None
            ),
            pace=ApplePaceResult.from_dict(data["pace"]) if isinstance(data.get("pace"), dict) else None,
            structure=(
                AppleStructureResult.from_dict(data["structure"]) if isinstance(data.get("structure"), dict) else None
            ),
            instrument_activity=(
                AppleInstrumentActivityResult.from_dict(data["instrument_activity"])
                if isinstance(data.get("instrument_activity"), dict)
                else None
            ),
            error=str(data["error"]) if data.get("error") is not None else None,
            code=str(data["code"]) if data.get("code") is not None else None,
        )


def parse_apple_music_json(raw: str) -> AppleMusicResult:
    """Analisa uma string JSON do `AutoMixAnalyzer` em `AppleMusicResult`."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON do AutoMixAnalyzer não é um objeto")
    return AppleMusicResult.from_dict(data)


# ---------------------------------------------------------------------------
# Descoberta de binário e verificação de disponibilidade
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_analyzer_binary(build_if_missing: bool = False) -> Path | None:
    """Localiza o binário Swift `AutoMixAnalyzer` (env -> release -> debug -> PATH).

    Se `AUTOMIX_ANALYZER_BINARY` estiver definida, respeita estritamente esse caminho.
    """
    env_bin = os.environ.get("AUTOMIX_ANALYZER_BINARY")
    if env_bin is not None and env_bin.strip():
        cand = Path(env_bin.strip()).expanduser()
        return cand if _is_executable_file(cand) else None

    roots = [_repo_root()]
    cwd = Path.cwd()
    if cwd not in roots:
        roots.append(cwd)

    for root in roots:
        for profile in ("release", "debug"):
            cand = root / "macos" / "AutoMixStudio" / ".build" / profile / "AutoMixAnalyzer"
            if _is_executable_file(cand):
                return cand

    which_bin = shutil.which("AutoMixAnalyzer")
    if which_bin:
        cand = Path(which_bin)
        if _is_executable_file(cand):
            return cand

    if build_if_missing and sys.platform == "darwin":
        pkg_dir = _repo_root() / "macos" / "AutoMixStudio"
        if (pkg_dir / "Package.swift").is_file():
            try:
                proc = subprocess.run(
                    ["swift", "build", "-c", "release", "--product", "AutoMixAnalyzer"],
                    cwd=str(pkg_dir),
                    capture_output=True,
                    text=True,
                    timeout=180.0,
                    check=False,
                )
                if proc.returncode == 0:
                    built = pkg_dir / ".build" / "release" / "AutoMixAnalyzer"
                    if _is_executable_file(built):
                        return built
                else:
                    logger.warning("Falha ao compilar AutoMixAnalyzer: %s", (proc.stderr or proc.stdout).strip())
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("Erro ao invocar swift build para AutoMixAnalyzer: %s", exc)

    return None


def clear_availability_cache() -> None:
    """Limpa o cache em memória do resultado de `AutoMixAnalyzer --check`."""
    _AVAILABILITY_CACHE.clear()


def is_apple_music_available(*, force_refresh: bool = False, build_if_missing: bool = False) -> bool:
    """Retorna True se o host for macOS com `AutoMixAnalyzer` operacional e `MusicUnderstanding` disponível."""
    if sys.platform != "darwin":
        return False

    binary = find_analyzer_binary(build_if_missing=build_if_missing)
    if binary is None:
        return False

    try:
        mtime = binary.stat().st_mtime_ns
    except OSError:
        mtime = 0
    cache_key = (str(binary), mtime)

    if not force_refresh and cache_key in _AVAILABILITY_CACHE:
        return _AVAILABILITY_CACHE[cache_key]

    available = False
    try:
        proc = subprocess.run(
            [str(binary), "--check"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            if isinstance(payload, dict):
                available = bool(payload.get("available", False))
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError) as exc:
        logger.debug("AutoMixAnalyzer --check falhou: %s", exc)
        available = False

    _AVAILABILITY_CACHE[cache_key] = available
    return available


# ---------------------------------------------------------------------------
# Execução do CLI Swift (single-track e batch NDJSON)
# ---------------------------------------------------------------------------


def _extract_error_info(stderr: str, stdout: str) -> tuple[str, str | None]:
    for stream in (stderr, stdout):
        txt = (stream or "").strip()
        if not txt:
            continue
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and obj.get("error"):
                return str(obj["error"]), (str(obj["code"]) if obj.get("code") is not None else None)
        except json.JSONDecodeError:
            continue
    fallback = (stderr or stdout or "erro desconhecido").strip()
    return fallback, None


def _write_temp_wav(stereo: np.ndarray, sr: int, dst: Path) -> Path:
    """Grava `(2, N)` float32 sem perdas (WAV FLOAT, sem priming/atraso de decodificador)."""
    data = np.ascontiguousarray(np.asarray(stereo, dtype=np.float32).T)
    sf.write(str(dst), data, int(sr), subtype="FLOAT")
    return dst


def _transcode_to_temp_wav(src: Path, tmp_dir: Path) -> Path:
    from .features import load_audio

    stereo, sr = load_audio(src, sr=44100)
    return _write_temp_wav(stereo, sr, tmp_dir / f"{src.stem}.wav")


def _replace_result_path(res: AppleMusicResult, original_path: str) -> AppleMusicResult:
    return AppleMusicResult(
        schema_version=res.schema_version,
        path=original_path,
        available=res.available,
        rhythm=res.rhythm,
        key=res.key,
        loudness=res.loudness,
        pace=res.pace,
        structure=res.structure,
        instrument_activity=res.instrument_activity,
        error=res.error,
        code=res.code,
    )


def analyze_with_apple_music(
    path: str | Path,
    *,
    analyses: Sequence[str] | None = None,
    timeout: float = 120.0,
    build_if_missing: bool = False,
    strict: bool = False,
    transcode_unsupported: bool = False,
) -> AppleMusicResult | None:
    """Executa `AutoMixAnalyzer` em uma faixa e retorna `AppleMusicResult` ou `None` em caso de fallback.

    Atenção: com MP3/AAC o CoreAudio decodifica numa linha do tempo deslocada de 4 a 12 ms em relação
    ao `load_audio` do Python. Quando os tempos das batidas importam (pipeline), use
    `analyze_audio_with_apple_music` com o PCM já decodificado.
    """
    p = Path(path)

    def _fail(msg: str, code: str | None = None) -> None:
        if strict:
            raise AppleMusicAnalysisError(msg, code=code)
        logger.warning("%s", msg)

    if not p.exists():
        if strict:
            raise FileNotFoundError(f"arquivo de áudio não encontrado: {p}")
        logger.warning("Arquivo não encontrado para Apple MusicUnderstanding: %s", p)
        return None

    if sys.platform != "darwin":
        _fail("Apple MusicUnderstanding requer macOS 27+", code="unsupported_platform")
        return None

    binary = find_analyzer_binary(build_if_missing=build_if_missing)
    if binary is None:
        _fail("Binário AutoMixAnalyzer não encontrado", code="binary_not_found")
        return None

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    target_path = p.resolve()
    transcoded = False
    try:
        if p.suffix.lower() in _AVASSET_UNSUPPORTED_EXTS:
            if not transcode_unsupported:
                logger.info("Formato %s não suportado nativamente por AVURLAsset; usando fallback.", p.suffix)
                return None
            try:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="automix_apple_")
                target_path = _transcode_to_temp_wav(p, Path(tmp_ctx.name))
                transcoded = True
            except Exception as exc:
                _fail(f"Falha ao converter {p.name} para WAV temporário: {exc}", code="transcode_error")
                return None

        cmd = [str(binary), str(target_path)]
        if analyses is not None:
            joined = ",".join(str(a).strip() for a in analyses if str(a).strip())
            if joined:
                cmd.extend(["--analyses", joined])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            _fail(f"AutoMixAnalyzer excedeu timeout ({timeout:.1f}s) para {p.name}", code="timeout")
            return None
        except OSError as exc:
            _fail(f"Falha ao executar AutoMixAnalyzer para {p.name}: {exc}", code="exec_error")
            return None

        if proc.returncode != 0:
            err_msg, err_code = _extract_error_info(proc.stderr, proc.stdout)
            if err_code in ("has_protected_content", "hasProtectedContent"):
                _fail(f"Conteúdo protegido por DRM em {p.name}: {err_msg}", code=err_code)
            else:
                _fail(
                    f"AutoMixAnalyzer falhou (exit {proc.returncode}) para {p.name}: {err_msg}",
                    code=err_code or f"exit_{proc.returncode}",
                )
            return None

        raw_out = (proc.stdout or "").strip()
        if not raw_out:
            _fail(f"AutoMixAnalyzer retornou saída vazia para {p.name}", code="empty_output")
            return None

        try:
            result = parse_apple_music_json(raw_out)
        except (ValueError, json.JSONDecodeError) as exc:
            _fail(f"JSON inválido retornado por AutoMixAnalyzer para {p.name}: {exc}", code="invalid_json")
            return None

        if result.error:
            _fail(f"AutoMixAnalyzer reportou erro para {p.name}: {result.error}", code=result.code)
            return None

        if not result.available:
            _fail(f"Apple MusicUnderstanding indisponível neste macOS para {p.name}", code="unavailable")
            return None

        if transcoded:
            result = _replace_result_path(result, str(p.resolve()))
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def analyze_audio_with_apple_music(
    stereo: np.ndarray,
    sr: int,
    *,
    source_path: str | Path | None = None,
    analyses: Sequence[str] | None = None,
    timeout: float = 120.0,
    build_if_missing: bool = False,
    strict: bool = False,
) -> AppleMusicResult | None:
    """Analisa o PCM que o próprio Python decodificou (WAV temporário) em vez do arquivo original.

    Decodificadores diferentes não concordam no início da linha do tempo de MP3/AAC: o CoreAudio
    (usado pelo `AVURLAsset`) descarta o priming do codificador e o pedalboard não descarta tudo.
    Medido em 2026-11-23: de 4,6 a 12 ms de diferença conforme o arquivo, sem valor constante para
    compensar. Com o mesmo PCM, as batidas da Apple caem na mesma linha do tempo que o render
    toca. De quebra, funciona para qualquer formato que `load_audio` lê (inclusive `.ogg`) e
    respeita `duration`. Escrever o WAV custa ~0,05 s por faixa.
    """
    x = np.asarray(stereo, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=0)
    if x.ndim != 2 or x.shape[1] == 0:
        if strict:
            raise ValueError(f"áudio inválido para Apple MusicUnderstanding: forma {x.shape}")
        return None
    if sys.platform != "darwin":
        if strict:
            raise AppleMusicAnalysisError("Apple MusicUnderstanding requer macOS 27+", code="unsupported_platform")
        return None

    src_name = Path(source_path).stem if source_path is not None else "audio"
    with tempfile.TemporaryDirectory(prefix="automix_apple_pcm_") as tmp:
        safe_stem = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in src_name)[:48] or "audio"
        wav = _write_temp_wav(x, sr, Path(tmp) / f"{safe_stem}.wav")
        result = analyze_with_apple_music(
            wav,
            analyses=analyses,
            timeout=timeout,
            build_if_missing=build_if_missing,
            strict=strict,
        )
    if result is None:
        return None
    original = str(Path(source_path).resolve()) if source_path is not None else result.path
    return _replace_result_path(result, original)


def analyze_batch_with_apple_music(
    paths: Sequence[str | Path],
    *,
    analyses: Sequence[str] | None = None,
    timeout: float | None = None,
    per_track_timeout: float = 120.0,
    build_if_missing: bool = False,
    transcode_unsupported: bool = False,
) -> dict[Path, AppleMusicResult | None]:
    """Analisa múltiplas faixas via `AutoMixAnalyzer --batch` (streaming NDJSON).

    Mesma ressalva de `analyze_with_apple_music`: os arquivos originais vão para o CoreAudio, então
    os tempos de MP3/AAC saem deslocados de 4 a 12 ms da linha do tempo do `load_audio`.
    """
    orig_paths = [Path(p) for p in paths]
    results: dict[Path, AppleMusicResult | None] = {p: None for p in orig_paths}
    if not orig_paths or sys.platform != "darwin":
        return results

    binary = find_analyzer_binary(build_if_missing=build_if_missing)
    if binary is None:
        return results

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        # Mapeia caminho enviado ao Swift -> caminho original fornecido pelo chamador
        submitted: list[tuple[Path, Path, bool]] = []
        for p in orig_paths:
            if not p.exists():
                logger.warning("Arquivo ausente no batch Apple MusicUnderstanding: %s", p)
                continue
            if p.suffix.lower() in _AVASSET_UNSUPPORTED_EXTS:
                if not transcode_unsupported:
                    continue
                try:
                    if tmp_ctx is None:
                        tmp_ctx = tempfile.TemporaryDirectory(prefix="automix_apple_batch_")
                    wav_path = _transcode_to_temp_wav(p, Path(tmp_ctx.name))
                    submitted.append((wav_path.resolve(), p, True))
                except Exception as exc:
                    logger.warning("Falha ao converter %s no batch: %s", p.name, exc)
                continue
            submitted.append((p.resolve(), p, False))

        if not submitted:
            return results

        cmd = [str(binary), "--batch"]
        if analyses is not None:
            joined = ",".join(str(a).strip() for a in analyses if str(a).strip())
            if joined:
                cmd.extend(["--analyses", joined])

        stdin_payload = "\n".join(str(sub_p) for sub_p, _, _ in submitted) + "\n"
        eff_timeout = timeout if timeout is not None else max(per_track_timeout, per_track_timeout * len(submitted))

        try:
            proc = subprocess.run(
                cmd,
                input=stdin_payload,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("AutoMixAnalyzer --batch falhou: %s", exc)
            return results

        by_resolved: dict[str, tuple[Path, bool]] = {str(sub_p): (orig_p, tc) for sub_p, orig_p, tc in submitted}
        lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]

        for idx, line in enumerate(lines):
            try:
                parsed = parse_apple_music_json(line)
            except (ValueError, json.JSONDecodeError) as exc:
                logger.warning("Linha NDJSON inválida no batch (%d): %s", idx, exc)
                continue

            matched = by_resolved.get(parsed.path)
            if matched is None and parsed.path:
                try:
                    matched = by_resolved.get(str(Path(parsed.path).resolve()))
                except OSError:
                    matched = None
            if matched is None and idx < len(submitted):
                matched = (submitted[idx][1], submitted[idx][2])
            if matched is None:
                continue

            orig_p, was_transcoded = matched
            if parsed.error or not parsed.available:
                logger.warning(
                    "Apple MusicUnderstanding falhou no batch para %s (%s): %s",
                    orig_p.name,
                    parsed.code or "unavailable",
                    parsed.error or "indisponível",
                )
                results[orig_p] = None
                continue

            results[orig_p] = _replace_result_path(parsed, str(orig_p.resolve())) if was_transcoded else parsed

        return results
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Funções puras de projeção sobre BeatGrid (100% determinísticas e testáveis)
# ---------------------------------------------------------------------------


def beat_grid_from_apple(
    rhythm: AppleRhythmResult | None,
    duration: float | None = None,
) -> BeatGrid | None:
    """Constrói um `BeatGrid` a partir do resultado `rhythm` da Apple (ou `None` se `< 8` batidas válidas)."""
    if rhythm is None or not rhythm.beats:
        return None

    max_t = (float(duration) + 0.5) if (duration is not None and math.isfinite(duration) and duration > 0.0) else None
    raw_beats = sorted(
        float(t) for t in rhythm.beats if math.isfinite(float(t)) and float(t) >= 0.0 and (max_t is None or t <= max_t)
    )
    if len(raw_beats) < 8:
        return None

    # Deduplica timestamps excessivamente próximos (< 50 ms) e arredonda para garantir ordem estritamente crescente
    deduped: list[float] = []
    for t in raw_beats:
        rt = round(t, 4)
        if not deduped or (rt - deduped[-1]) >= 0.05:
            deduped.append(rt)

    if len(deduped) < 8:
        return None

    beats_arr = np.asarray(deduped, dtype=np.float64)
    period = float(np.median(np.diff(beats_arr)))
    if not math.isfinite(period) or period <= 0.0:
        return None

    # Mapeia `bars` -> índices de downbeat mais próximos dentro da tolerância
    tol = min(0.15, 0.45 * period)
    raw_bars = sorted(
        float(b) for b in rhythm.bars if math.isfinite(float(b)) and float(b) >= 0.0 and (max_t is None or b <= max_t)
    )
    downbeats: list[int] = []
    for bt in raw_bars:
        idx = int(np.argmin(np.abs(beats_arr - bt)))
        if abs(float(beats_arr[idx]) - bt) <= tol and (not downbeats or idx > downbeats[-1]):
            downbeats.append(idx)

    # Infere compasso em {3, 4} pela mediana de batidas entre compassos consecutivos (fallback seguro: 4)
    beats_per_bar = 4
    if len(downbeats) >= 2:
        diffs = np.diff(np.asarray(downbeats, dtype=np.int64))
        reasonable = diffs[(diffs >= 2) & (diffs <= 6)]
        med_diff = float(np.median(reasonable if len(reasonable) else diffs))
        if 2.5 <= med_diff < 3.5:
            beats_per_bar = 3

    return BeatGrid(
        times=tuple(float(t) for t in beats_arr),
        downbeats=tuple(downbeats),
        beats_per_bar=beats_per_bar,
    )


# Faixa de andamento de DJ (a mesma que `detect_beats_and_downbeats` impõe ao librosa)
DJ_MIN_BPM = 72.0
DJ_MAX_BPM = 175.0


def apple_rhythm_problem(
    rhythm: AppleRhythmResult | None,
    *,
    min_bpm: float = DJ_MIN_BPM,
    max_bpm: float = DJ_MAX_BPM,
    tolerance: float = 0.01,
) -> Literal["few_beats", "inconsistent", "out_of_range"] | None:
    """Diz por que a grade rítmica da Apple não é confiável, ou None se está ok.

    A análise da Apple nem sempre repete a resposta para a mesma entrada (medido em 2026-11-23 numa
    faixa sintética de 124 BPM: às vezes meio tempo = 62 BPM, às vezes batidas tremidas com a média
    certa, que `dejitter_grid` resolve). Em músicas reais saiu idêntica em 30 de 30.
    - `inconsistent`: o `bpm` informado discorda do período MÉDIO das batidas (> 1%). Em 23 faixas
      reais o `bpm` da Apple bate com a média em 0,00% (a mediana chega a 0,73% quando a grade
      treme), então isso só pega grade realmente incoerente com o próprio andamento;
    - `out_of_range`: andamento da grade fora da faixa de DJ (provável erro de oitava).
    """
    if rhythm is None or len(rhythm.beats) < 8:
        return "few_beats"
    beats = np.sort(np.asarray(rhythm.beats, dtype=np.float64))
    diffs = np.diff(beats)
    mean_period = float(np.mean(diffs))
    median_period = float(np.median(diffs))
    if not (math.isfinite(mean_period) and mean_period > 0.0 and median_period > 0.0):
        return "few_beats"
    if rhythm.bpm is not None and abs(60.0 / mean_period - rhythm.bpm) / rhythm.bpm > tolerance:
        return "inconsistent"
    grid_bpm = 60.0 / median_period  # mesma conta de `BeatGrid.bpm`
    if grid_bpm < min_bpm or grid_bpm > max_bpm:
        return "out_of_range"
    return None


def normalize_grid_octave(
    grid: BeatGrid,
    mono: np.ndarray,
    sr: int,
    *,
    min_bpm: float = DJ_MIN_BPM,
    max_bpm: float = DJ_MAX_BPM,
) -> BeatGrid:
    """Dobra (meio tempo) ou reduz à metade (tempo dobrado) até caber na faixa de DJ.

    Dobrar insere uma batida no meio de cada intervalo; reduzir escolhe a fase com ataques mais
    fortes no envelope de kick. Os downbeats são descartados para serem inferidos de novo.
    """
    times = np.asarray(grid.times, dtype=np.float64)
    changed = False
    for _ in range(3):
        bpm = 60.0 / float(np.median(np.diff(times)))
        if bpm < min_bpm and len(times) >= 2:
            mids = 0.5 * (times[:-1] + times[1:])
            times = np.sort(np.concatenate([times, mids]))
            changed = True
        elif bpm > max_bpm and len(times) >= 16:
            from .beats import kick_onset_envelope

            env, frame_dt = kick_onset_envelope(np.asarray(mono, dtype=np.float64), sr)
            frame_t = (np.arange(len(env), dtype=np.float64) + 0.5) * frame_dt
            strength = [float(np.interp(times[ph::2], frame_t, env).sum()) for ph in (0, 1)]
            times = times[int(np.argmax(strength)) :: 2]
            changed = True
        else:
            break
    if not changed:
        return grid
    return BeatGrid(times=tuple(float(t) for t in times), downbeats=(), beats_per_bar=grid.beats_per_bar)


def dejitter_grid(grid: BeatGrid, *, max_move: float = 0.1, edge_beats: int = 0) -> BeatGrid:
    """Tira o tremor da grade com o ajuste linear local do render (`BeatGrid.regularized`).

    Algumas grades da Apple têm o andamento médio certo mas batidas tremidas: numa faixa sintética de
    124 BPM os intervalos alternavam 0,475/0,495 s e a mediana (que define `BeatGrid.bpm`) dava 125,7.
    Em 23 faixas reais a regularização moveu no máximo 25 ms e levou o BPM ao da Apple (ex.: Nanana
    130,98 -> 129,96; Be Sweet 109,19 -> 109,99, com encaixe no kick de 0,24 para 0,64). Quando
    moveria mais que `max_move` (andamento que muda de verdade: "I Know The End" iria a 1,1 s),
    a grade crua é mantida. O número de batidas e os downbeats nunca mudam.

    `edge_beats` deixa as primeiras e as últimas batidas fora desse limite: o beat tracker do librosa
    costuma errar ali (batidas no fade-out, a 35 quadros em vez de 41), e o ajuste as corrige.
    """
    reg = grid.regularized()
    if reg is grid:
        return grid
    moves = np.abs(np.asarray(reg.times) - np.asarray(grid.times))
    k = max(0, int(edge_beats))
    inner = moves[k : len(moves) - k] if len(moves) > 2 * k + 2 else moves
    return reg if float(np.max(inner)) <= max_move else grid


def trim_silent_beat_edges(
    grid: BeatGrid,
    mono: np.ndarray,
    sr: int,
    *,
    head_threshold: float = 0.02,
    tail_threshold: float = 0.05,
    min_beats: int = 8,
) -> BeatGrid:
    """Remove batidas no silêncio do começo/fim (RMS abaixo do limiar × mediana das batidas).

    A grade da Apple segue marcando batidas até o fim do arquivo, inclusive no fade-out/silêncio
    final (medido em 2026-11-23: 0,4 a 13 s em 23 faixas reais). O beat tracker do librosa para no
    último ataque. Sem cortar, o planner podia pôr a janela de saída de A no silêncio e o DDSP
    explodia (perda 29 vs ~0,2). O começo usa limiar mais baixo (2% ≈ -34 dB) para preservar
    introduções suaves (ex.: "Silk Chiffon" tem ~7 s a -35..-30 dB). Downbeats são reindexados.
    """
    n = len(grid)
    y = np.asarray(mono, dtype=np.float64).reshape(-1)
    if n <= min_beats or len(y) == 0:
        return grid
    t = np.asarray(grid.times, dtype=np.float64)
    edges = np.append(t, t[-1] + float(grid.period))
    idx = np.clip(np.round(edges * sr).astype(np.int64), 0, len(y))
    rms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = int(idx[i]), int(idx[i + 1])
        if hi > lo:
            rms[i] = float(np.sqrt(np.mean(y[lo:hi] ** 2)))
    ref = float(np.median(rms))
    if ref <= 1e-9:
        return grid
    head_ok = np.flatnonzero(rms >= head_threshold * ref)
    tail_ok = np.flatnonzero(rms >= tail_threshold * ref)
    if len(head_ok) == 0 or len(tail_ok) == 0:
        return grid
    start, end = int(head_ok[0]), int(tail_ok[-1]) + 1
    if end - start < min_beats:
        return grid
    if start == 0 and end == n:
        return grid
    downbeats = tuple(int(d) - start for d in grid.downbeats if start <= int(d) < end)
    return BeatGrid(times=grid.times[start:end], downbeats=downbeats, beats_per_bar=grid.beats_per_bar)


def project_timed_series_to_beats(
    series: Sequence[AppleTimedValue],
    grid: BeatGrid,
    *,
    default: float = 0.0,
    agg: Literal["mean", "max", "median"] = "mean",
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Projeta uma série temporal `[AppleTimedValue]` sobre os intervalos de batida `[t_i, t_{i+1})`."""
    n = len(grid)
    out = np.full(n, float(default), dtype=np.float32)
    if n == 0 or not series:
        return out

    pairs = sorted(
        (float(tv.time), float(tv.value))
        for tv in series
        if math.isfinite(float(tv.time)) and math.isfinite(float(tv.value))
    )
    if not pairs:
        return out

    ts = np.asarray([p[0] for p in pairs], dtype=np.float64)
    vs = np.asarray([p[1] for p in pairs], dtype=np.float64)
    edges = np.append(np.asarray(grid.times, dtype=np.float64), float(grid.times[-1]) + float(grid.period))

    for i in range(n):
        t0 = float(edges[i])
        t1 = float(edges[i + 1])
        lo = int(np.searchsorted(ts, t0, side="left"))
        hi = int(np.searchsorted(ts, t1, side="left"))
        if hi > lo:
            chunk = vs[lo:hi]
            if agg == "max":
                val = float(np.max(chunk))
            elif agg == "median":
                val = float(np.median(chunk))
            else:
                val = float(np.mean(chunk))
        else:
            val = float(np.interp(0.5 * (t0 + t1), ts, vs))
        out[i] = np.float32(val)

    if clip_range is not None:
        out = np.clip(out, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
    return out


def project_ranged_values_to_beats(
    ranges: Sequence[AppleRangedValue],
    grid: BeatGrid,
    *,
    default: float = 0.0,
) -> np.ndarray:
    """Projeta valores por intervalo `[AppleRangedValue]` (ex.: `pace`) sobre `[t_i, t_{i+1})` por média ponderada."""
    n = len(grid)
    out = np.full(n, float(default), dtype=np.float32)
    if n == 0 or not ranges:
        return out

    valid = [
        (float(r.start), float(r.end), float(r.value))
        for r in ranges
        if math.isfinite(float(r.start))
        and math.isfinite(float(r.end))
        and math.isfinite(float(r.value))
        and float(r.end) > float(r.start)
    ]
    if not valid:
        return out

    edges = np.append(np.asarray(grid.times, dtype=np.float64), float(grid.times[-1]) + float(grid.period))
    for i in range(n):
        t0 = float(edges[i])
        t1 = float(edges[i + 1])
        w_sum = 0.0
        v_sum = 0.0
        for rs, re_, rv in valid:
            ov = min(t1, re_) - max(t0, rs)
            if ov > 0.0:
                w_sum += ov
                v_sum += ov * rv
        if w_sum > 0.0:
            out[i] = np.float32(v_sum / w_sum)
    return out


def project_key_segments(
    key_ranges: AppleKeyResult | Sequence[AppleKeyRange] | None,
    grid: BeatGrid,
    chroma: np.ndarray | None = None,
) -> tuple[MusicalKey, float, tuple[KeySegment, ...]]:
    """Projeta intervalos tonais da Apple em `(chave_dominante, confiança, key_segments)`.

    Cruza a chave dominante ponderada por duração com `estimate_key_from_chroma(chroma)` para
    calibrar `key_confidence` em `[0, 1]`.
    """
    from .features import estimate_key_from_chroma

    ranges: Sequence[AppleKeyRange]
    if key_ranges is None:
        ranges = ()
    elif isinstance(key_ranges, AppleKeyResult):
        ranges = key_ranges.ranges
    else:
        ranges = key_ranges

    valid = sorted(
        (
            r
            for r in ranges
            if math.isfinite(float(r.start)) and math.isfinite(float(r.end)) and float(r.end) > float(r.start)
        ),
        key=lambda r: (float(r.start), float(r.end)),
    )

    if not valid:
        if chroma is not None and np.asarray(chroma).size > 0:
            k, conf = estimate_key_from_chroma(chroma)
            return k, conf, ()
        return MusicalKey(0, "major"), 0.0, ()

    key_durations: dict[MusicalKey, float] = {}
    total_dur = 0.0
    for r in valid:
        dur = float(r.end) - float(r.start)
        mk = MusicalKey(int(r.pitch_class) % 12, r.mode)
        key_durations[mk] = key_durations.get(mk, 0.0) + dur
        total_dur += dur

    dominant_key = max(key_durations.items(), key=lambda kv: kv[1])[0]
    dominance_ratio = key_durations[dominant_key] / max(total_dur, 1e-9)

    n = len(grid)
    segments: list[KeySegment] = []
    for r in valid:
        mk = MusicalKey(int(r.pitch_class) % 12, r.mode)
        b0 = max(0, min(n, int(round(grid.beat(float(r.start))))))
        b1 = max(0, min(n, int(round(grid.beat(float(r.end))))))
        if b1 <= b0:
            continue
        if segments:
            prev = segments[-1]
            if prev.key == mk and b0 <= prev.end_beat:
                segments[-1] = KeySegment(prev.start_beat, max(prev.end_beat, b1), mk)
                continue
            if b0 < prev.end_beat:
                b0 = prev.end_beat
                if b1 <= b0:
                    continue
        segments.append(KeySegment(b0, b1, mk))

    # Calibração de confiança via verificação cruzada com cromagrama
    if chroma is not None and np.asarray(chroma).size > 0 and float(np.sum(np.abs(chroma))) > 1e-8:
        chroma_key, chroma_conf = estimate_key_from_chroma(chroma)
        match = harmonic_compatibility(dominant_key, chroma_key, allow_pitch_shift=False)
        if dominant_key == chroma_key:
            confidence = 0.72 + 0.28 * max(chroma_conf, 0.80 * dominance_ratio)
        elif match.relation == "relative":
            confidence = 0.62 + 0.18 * dominance_ratio + 0.08 * chroma_conf
        elif match.relation == "adjacent_fifth":
            confidence = 0.55 + 0.15 * dominance_ratio
        else:
            confidence = float(np.clip(0.55 + 0.10 * dominance_ratio - 0.35 * chroma_conf, 0.20, 0.75))
    else:
        confidence = 0.65 + 0.25 * dominance_ratio

    return dominant_key, float(np.clip(confidence, 0.0, 1.0)), tuple(segments)


def project_structure_boundaries(
    structure: AppleStructureResult | None,
    grid: BeatGrid,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Projeta estrutura da Apple em `(section_boundaries_beats, phrase_boundaries_beats)`."""
    if structure is None or len(grid) == 0:
        return (), ()

    n = len(grid)
    sec_src = structure.sections if structure.sections else structure.segments
    sec_beats: set[int] = set()
    for r in sec_src:
        if not (math.isfinite(float(r.start)) and math.isfinite(float(r.end))):
            continue
        b0 = int(round(grid.beat(float(r.start))))
        b1 = int(round(grid.beat(float(r.end))))
        if 0 < b0 < n:
            sec_beats.add(b0)
        if 0 < b1 < n:
            sec_beats.add(b1)

    phrase_beats: set[int] = set()
    for r in structure.phrases:
        if not (math.isfinite(float(r.start)) and math.isfinite(float(r.end))):
            continue
        b0 = int(round(grid.beat(float(r.start))))
        b1 = int(round(grid.beat(float(r.end))))
        if 0 <= b0 < n:
            phrase_beats.add(b0)
        if 0 < b1 < n:
            phrase_beats.add(b1)

    return tuple(sorted(sec_beats)), tuple(sorted(phrase_beats))

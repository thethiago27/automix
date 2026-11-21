"""Persistência JSON de análises musicais (`.analysis.json`)."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain import TrackAnalysis


def save_analysis(analysis: TrackAnalysis, path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def load_analysis(path: Path | str) -> TrackAnalysis:
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    return TrackAnalysis.from_dict(data)

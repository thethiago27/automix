"""Camada de renderização de áudio e diagnósticos visuais."""

from .engine import (
    RenderedTransition,
    RenderResult,
    TimelinePart,
    analyze_or_load,
    assemble_timeline,
    prepare_deck,
    render_mix,
    render_solo_part,
    render_transition,
    save_audio,
)
from .preview import extract_transitions_preview_audio, render_diagnostic_sheet, render_preview

__all__ = [
    "RenderResult",
    "RenderedTransition",
    "TimelinePart",
    "analyze_or_load",
    "assemble_timeline",
    "extract_transitions_preview_audio",
    "prepare_deck",
    "render_diagnostic_sheet",
    "render_mix",
    "render_preview",
    "render_solo_part",
    "render_transition",
    "save_audio",
]

"""Camada de domínio puro do AutoMix (zero I/O)."""

from .beatgrid import BeatGrid, RampCurve, TempoRamp
from .harmony import (
    HarmonicMatch,
    MusicalKey,
    camelot_wheel_steps,
    chroma_to_tonnetz,
    harmonic_compatibility,
    tonnetz_distance,
)
from .mixplan import (
    EFFECT_KINDS,
    TRANSITION_STYLES,
    AutomationCurves,
    EffectKind,
    EffectSpec,
    EnergyArc,
    MasterConfig,
    MixPlan,
    TrackEntry,
    TransitionSpec,
    TransitionStyle,
)
from .track import BeatSpectralProfile, Section, SectionLabel, TrackAnalysis

__all__ = [
    "AutomationCurves",
    "BeatGrid",
    "BeatSpectralProfile",
    "EFFECT_KINDS",
    "EffectKind",
    "EffectSpec",
    "EnergyArc",
    "HarmonicMatch",
    "MasterConfig",
    "MixPlan",
    "MusicalKey",
    "RampCurve",
    "Section",
    "SectionLabel",
    "TRANSITION_STYLES",
    "TempoRamp",
    "TrackAnalysis",
    "TrackEntry",
    "TransitionSpec",
    "TransitionStyle",
    "camelot_wheel_steps",
    "chroma_to_tonnetz",
    "harmonic_compatibility",
    "tonnetz_distance",
]

"""Camada de planejamento automático de sets DJ."""

from .auto import AutoMixPlanner, PlanOptions
from .cue_selector import (
    DROP_ARCHETYPES,
    CuePairDecision,
    choose_transition_length,
    drop_delivery_beat,
    find_best_loop_in,
    find_best_loop_out,
    select_cue_pair,
    select_internal_cuts,
)
from .sequencer import (
    bpm_compatibility,
    edge_harmonic_score,
    effective_bpm_distance,
    sequence_tracks,
    timbre_similarity,
    track_energy,
    transition_edge_score,
)

__all__ = [
    "DROP_ARCHETYPES",
    "AutoMixPlanner",
    "CuePairDecision",
    "PlanOptions",
    "bpm_compatibility",
    "choose_transition_length",
    "drop_delivery_beat",
    "edge_harmonic_score",
    "effective_bpm_distance",
    "find_best_loop_in",
    "find_best_loop_out",
    "select_cue_pair",
    "select_internal_cuts",
    "sequence_tracks",
    "timbre_similarity",
    "track_energy",
    "transition_edge_score",
]

"""Análise musical: batidas/downbeats, características espectrais, estrutura SSM/Foote e stems."""

from .beats import comb_phase_offset, detect_beats_and_downbeats, kick_onset_envelope, refine_beat_grid
from .features import (
    analyze_track,
    compute_timbre_embedding,
    estimate_key_from_chroma,
    extract_beat_profile,
    load_audio,
)
from .stems import Stems, separate_stems, separate_stems_dsp
from .structure import (
    checkerboard_kernel,
    detect_all_drops,
    detect_events,
    find_cue_candidates,
    find_highlights,
    find_loop_candidates,
    foote_novelty,
    segment_structure,
    self_similarity_matrix,
    strong_weak_beat_alignment_score,
    vocal_boundary_cleanliness,
)

__all__ = [
    "Stems",
    "analyze_track",
    "checkerboard_kernel",
    "comb_phase_offset",
    "compute_timbre_embedding",
    "detect_all_drops",
    "detect_beats_and_downbeats",
    "detect_events",
    "estimate_key_from_chroma",
    "extract_beat_profile",
    "find_cue_candidates",
    "find_highlights",
    "find_loop_candidates",
    "kick_onset_envelope",
    "foote_novelty",
    "load_audio",
    "refine_beat_grid",
    "segment_structure",
    "self_similarity_matrix",
    "separate_stems",
    "separate_stems_dsp",
    "strong_weak_beat_alignment_score",
    "vocal_boundary_cleanliness",
]

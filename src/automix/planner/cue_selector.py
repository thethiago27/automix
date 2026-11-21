"""Seleção ótima de pares (Cue-Out de A, Cue-In de B) e duração da transição alinhada a frases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain import TrackAnalysis, tonnetz_distance
from .sequencer import effective_bpm_ratio


@dataclass(frozen=True)
class CuePairDecision:
    cue_out_a: int
    cue_in_b: int
    transition_beats: int
    vocal_overlap: float
    harmonic_clash: float
    energy_jump: float
    score: float


def choose_transition_length(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    requested_beats: int | None = None,
) -> int:
    """Define a duração ideal da transição em batidas (múltiplo de compasso: 8, 16 ou 32)."""
    max_possible = min(len(a.profile) // 3, len(b.profile) // 3)
    bpb = a.grid.beats_per_bar
    max_bars = max(1, max_possible // bpb)
    max_beats = max(4, max_bars * bpb)

    if requested_beats is not None:
        snapped = max(4, int(round(requested_beats / bpb)) * bpb)
        return min(snapped, max_beats)

    bpm_diff = effective_bpm_ratio(a.bpm, b.bpm)
    perc_avg = 0.5 * (float(np.mean(a.profile.percussive_ratio)) + float(np.mean(b.profile.percussive_ratio)))

    # Mudança brusca de BPM ou choque harmônico -> transição curta e decisiva (8 batidas)
    if bpm_diff > 0.12 or camelot_score < 0.50:
        target = 8
    # Música eletrônica com batida forte e boa harmonia -> mix longo de frase completa (32 ou 16 batidas)
    elif bpm_diff <= 0.05 and camelot_score >= 0.85 and perc_avg >= 0.42 and max_beats >= 32:
        target = 32
    else:
        target = 16

    return min(target, max_beats)


def select_cue_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    min_cue_in_a: int = 0,
    requested_beats: int | None = None,
) -> CuePairDecision:
    """Avalia todos os pares candidatos `(cue_out_a, cue_in_b)` por choque vocal, Tonnetz e energia."""
    n_beats = choose_transition_length(a, b, camelot_score, requested_beats=requested_beats)

    na = len(a.profile)
    nb = len(b.profile)
    min_out_a = min(na, max(min_cue_in_a + n_beats + 4, n_beats))

    out_cands = [c for c in a.cue_out_candidates if min_out_a <= c <= na]
    if not out_cands:
        out_cands = [max(min_out_a, a.grid.snap_to_bar(na - a.grid.beats_per_bar, "floor"))]

    in_cands = [c for c in b.cue_in_candidates if 0 <= c <= max(0, nb - n_beats - 4)]
    if not in_cands:
        in_cands = [min(b.grid.downbeat_phase, max(0, nb - n_beats))]

    best: CuePairDecision | None = None
    ea_full = a.profile.energy_normalized()
    eb_full = b.profile.energy_normalized()

    for idx_a, cue_out in enumerate(out_cands):
        pa = a.profile.slice_beats(cue_out - n_beats, cue_out)
        ea_win = float(np.mean(ea_full[max(0, cue_out - n_beats) : cue_out]))

        for idx_b, cue_in in enumerate(in_cands):
            pb = b.profile.slice_beats(cue_in, cue_in + n_beats)
            eb_win = float(np.mean(eb_full[cue_in : min(nb, cue_in + n_beats)]))

            # Choque vocal simultâneo na janela (queremos próximo de 0)
            voc_ov = float(np.mean(pa.vocal_activity * pb.vocal_activity))
            # Dissonância harmônica local Tonnetz
            td = float(np.mean(tonnetz_distance(pa.chroma, pb.chroma)))
            # Salto de energia entre o fim da A e o início da B
            e_jump = eb_win - ea_win

            # Bônus estrutural (os primeiros candidatos já vêm ranqueados por seção/frase)
            prior_bonus = 0.06 * (1.0 - idx_a / max(1, len(out_cands))) + 0.06 * (1.0 - idx_b / max(1, len(in_cands)))

            score = (
                1.0
                - 0.45 * voc_ov
                - 0.30 * td
                - 0.20 * min(1.0, abs(e_jump))
                + prior_bonus
            )

            cand = CuePairDecision(
                cue_out_a=int(cue_out),
                cue_in_b=int(cue_in),
                transition_beats=int(n_beats),
                vocal_overlap=voc_ov,
                harmonic_clash=td,
                energy_jump=e_jump,
                score=score,
            )
            if best is None or cand.score > best.score:
                best = cand

    assert best is not None
    return best

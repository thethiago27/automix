"""Quando uma virada vira mashup: a voz de A sobre o instrumental de B (`stem_mode="vocal_mashup_a"`).

Base: `docs/research/2026-11-23-mashups-em-transicoes.md`.
- Direção (manter a voz que já tocava enquanto a base troca): Lee et al. 2015, Caso 2 > Caso 3.
- Só com separação neural: o separador DSP é um filtro de banda no canal central e nenhuma fonte o avalia.
- Limite de andamento: Mosaikbox (§4.3).
- Os limiares marcados "provisório" não têm fonte. São escolhas minhas, para calibrar de ouvido.

A regra não muda cue points nem tom: só converte a virada que o planner já escolheu quando ela serve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..domain import CreativityLevel, TrackAnalysis, tiv_beatwise_similarity

# Estilos que podem virar mashup; o efeito de saída e entrada (riser, filtro, eco) sai. Cortes com vinil ou
# backspin e viradas com loop ficam como estão.
MASHUP_STYLES: frozenset[str] = frozenset(
    {"bass_swap", "eq_blend", "stem_vocal_bridge", "drop_swap", "riser_drop_swap", "filter_sweep", "echo_out"}
)
MASHUP_MIN_BEATS = 16  # provisório: 1 compasso de entrada, 2 de miolo e 1 de saída
MASHUP_MAX_TEMPO_RATIO = 1.08  # Mosaikbox §4.3: "tempo tolerance of maximum ±8%"
MASHUP_MIN_VOCAL_A = 0.5  # provisório: voz de A ativa em cerca de metade do miolo
MASHUP_MIN_CAMELOT = 0.85  # provisório: mesmo tom ou vizinho na roda de Camelot, já com o pitch-shift
MASHUP_MIN_TIV = 0.55  # provisório: 0,5 é TIV ortogonal; exige harmonia batida a batida um pouco alinhada
# O render só corrige a voz de A em ±6 dB (Wierstorf et al. 2017). Se as janelas diferem mais que isso, a voz
# some sob B ou estoura. Ex.: "I Know The End" -> "360" no set3, com a saída de A 21 dB abaixo da entrada de B.
MASHUP_MAX_LEVEL_GAP_DB = 6.0


@dataclass(frozen=True)
class MashupCheck:
    """Resultado da checagem, com as medidas do miolo da virada (sem o 1º e o último compasso)."""

    ok: bool
    reason: str
    vocal_a: float = 0.0
    vocal_b: float = 0.0
    tiv: float = 0.0
    level_gap_db: float = 0.0


def window_level_db(track: TrackAnalysis, start_beat: int, end_beat: int) -> float:
    """Volume de `[start_beat, end_beat)` em relação à faixa inteira, em dB (energia RMS por batida da mix).

    O render normaliza o loudness de cada faixa antes de mixar. Então, para a voz de A aparecer sobre B, o que
    conta é quão alta cada janela é dentro da própria faixa. `vocal_activity` diz se há voz, não o volume dela.
    """
    rms = np.asarray(track.profile.rms, dtype=np.float64)
    if not len(rms):
        return 0.0
    lo = max(0, min(len(rms) - 1, int(start_beat)))
    hi = max(lo + 1, min(len(rms), int(end_beat)))
    win = float(np.sqrt(np.mean(rms[lo:hi] ** 2)))
    ref = float(np.sqrt(np.mean(rms**2)))
    return 20.0 * math.log10(max(win, 1e-9) / max(ref, 1e-9))


def check_mashup(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    style: str,
    pitch_a: int,
    pitch_b: int,
    camelot_score: float,
    b_scale: float,
    has_loops: bool,
    creativity: CreativityLevel,
    neural_stems: bool,
) -> MashupCheck:
    """Diz se a janela `[cue_out_a - n_beats, cue_out_a)` de A e a `[cue_in_b, cue_in_b + n_beats)` de B fazem mashup.

    `pitch_a`/`pitch_b` são os pitch-shifts (semitons) que o render aplica nos decks. A harmonia é medida batida a
    batida com o croma já transposto, como nas Eqs. 2-4 do AutoMashUpper, só que com TIV.
    """
    if not neural_stems:
        return MashupCheck(False, "sem separação neural (Demucs)")
    if creativity == "subtle":
        return MashupCheck(False, "criatividade sutil")
    if style not in MASHUP_STYLES or has_loops:
        return MashupCheck(False, f"estilo {style} com efeito de corte ou loop")
    bpb = max(1, a.grid.beats_per_bar)
    if n_beats < max(MASHUP_MIN_BEATS, 3 * bpb):
        return MashupCheck(False, "virada curta")
    if b_scale != 1.0:
        return MashupCheck(False, "half-time ou double-time")
    if a.bpm <= 0 or b.bpm <= 0 or max(a.bpm, b.bpm) / min(a.bpm, b.bpm) > MASHUP_MAX_TEMPO_RATIO:
        return MashupCheck(False, "andamentos distantes")

    a0, a1 = cue_out_a - n_beats + bpb, cue_out_a - bpb
    b0, b1 = cue_in_b + bpb, cue_in_b + n_beats - bpb
    pa = a.profile.slice_beats(a0, a1)
    pb = b.profile.slice_beats(b0, b1)
    vocal_a = float(np.mean(pa.vocal_activity))
    vocal_b = float(np.mean(pb.vocal_activity))
    tiv = float(np.mean(tiv_beatwise_similarity(
        np.roll(pa.chroma, int(pitch_a), axis=0), np.roll(pb.chroma, int(pitch_b), axis=0),
    )))
    gap = window_level_db(b, b0, b1) - window_level_db(a, a0, a1)
    if vocal_a < MASHUP_MIN_VOCAL_A:
        return MashupCheck(False, "pouca voz em A", vocal_a, vocal_b, tiv, gap)
    if abs(gap) > MASHUP_MAX_LEVEL_GAP_DB:
        return MashupCheck(False, "volumes das janelas muito diferentes", vocal_a, vocal_b, tiv, gap)
    if camelot_score < MASHUP_MIN_CAMELOT or tiv < MASHUP_MIN_TIV:
        return MashupCheck(False, "tons pouco compatíveis", vocal_a, vocal_b, tiv, gap)
    return MashupCheck(True, "ok", vocal_a, vocal_b, tiv, gap)

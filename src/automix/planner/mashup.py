"""Quando uma virada vira mashup: a voz de A sobre o instrumental de B (`stem_mode="vocal_mashup_a"`).

Base: `docs/research/2026-11-23-mashups-em-transicoes.md`.
- Direção (manter a voz que já tocava enquanto a base troca): Lee et al. 2015, Caso 2 > Caso 3.
- Só com separação neural: o separador DSP é um filtro de banda no canal central e nenhuma fonte o avalia.
- Limite de andamento: Mosaikbox (§4.3).
- Pitch-shift de até ±2 semitons quando desbloqueia mashup exato: precedente AutoMashup / Huang et al. / Demucs.
- Os limiares marcados "provisório" não têm fonte. São escolhas minhas, para calibrar de ouvido.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..analysis import strong_weak_beat_alignment_score, vocal_boundary_cleanliness
from ..domain import (
    CreativityLevel,
    HarmonicMatch,
    MixMode,
    TrackAnalysis,
    harmonic_compatibility,
    tiv_beatwise_similarity,
)
from ..render import resolve_tempo_scale
from .cue_selector import (
    DROP_ARCHETYPES,
    CuePairDecision,
    _misplaced_drops,
    _sustain_floor,
    _track_drops,
    evaluate_cue_pair,
)

# Estilos que podem virar mashup; o efeito de saída e entrada (riser, filtro, eco) sai. Cortes com vinil ou
# backspin e viradas com loop ficam como estão.
MASHUP_STYLES: frozenset[str] = frozenset(
    {"bass_swap", "eq_blend", "stem_vocal_bridge", "drop_swap", "riser_drop_swap", "filter_sweep", "echo_out"}
)
MASHUP_MIN_BEATS = 16  # provisório: 1 compasso de entrada, 2 de miolo e 1 de saída
# Quando a virada entrega o drop de B no meio (`n_beats // 2`), o mashup precisa de >= 32 batidas para
# trocar o instrumental no drop e ainda sobrar miolo + compasso de saída.
MASHUP_DROP_MIN_BEATS = 32
MASHUP_MAX_TEMPO_RATIO = 1.08  # Mosaikbox §4.3: "tempo tolerance of maximum ±8%"
MASHUP_MIN_VOCAL_A = 0.5  # provisório: voz de A ativa em cerca de metade do miolo
MASHUP_MAX_VOCAL_B = 0.55  # provisório: evita mutar refrão cantado denso de B (arranjo fica oco/artefatos)
MASHUP_MIN_CAMELOT = 0.85  # provisório: mesmo tom ou vizinho na roda de Camelot, já com o pitch-shift
MASHUP_MIN_TIV = 0.55  # provisório: 0,5 é TIV ortogonal; exige harmonia batida a batida um pouco alinhada
# O render só corrige a voz de A em ±6 dB (Wierstorf et al. 2017). Se as janelas diferem mais que isso, a voz
# some sob B ou estoura. Ex.: "I Know The End" -> "360" no set3, com a saída de A 21 dB abaixo da entrada de B.
MASHUP_MAX_LEVEL_GAP_DB = 6.0
# Precedente AutoMashup (Delabaere 2025) / Huang et al. 2021 / Demucs: até ±2 semitons com formantes preservados
MASHUP_MAX_PITCH_SHIFT = 2

# Barra mais alta para substituir a janela padrão do `cue_selector` por uma janela dedicada de mashup
_DEDICATED_MIN_VOCAL_A = 0.65
_DEDICATED_MAX_VOCAL_B = 0.30
_DEDICATED_MIN_TIV = 0.65
_DEDICATED_MAX_LEVEL_GAP_DB = 4.5


@dataclass(frozen=True)
class MashupCheck:
    """Resultado da checagem, com as medidas do miolo da virada (entre a entrada/troca e o último compasso)."""

    ok: bool
    reason: str
    vocal_a: float = 0.0
    vocal_b: float = 0.0
    tiv: float = 0.0
    level_gap_db: float = 0.0
    swap_beat: int = 0
    pitch_b: int = 0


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
    delivers_drop_b: bool = False,
    allow_mashups: bool = True,
) -> MashupCheck:
    """Diz se a janela `[cue_out_a - n_beats, cue_out_a)` de A e a `[cue_in_b, cue_in_b + n_beats)` de B fazem mashup.

    `pitch_a`/`pitch_b` são os pitch-shifts (semitons) que o render aplica nos decks. A harmonia é medida batida a
    batida com o croma já transposto, como nas Eqs. 2-4 do AutoMashUpper, só que com TIV.
    """
    if not allow_mashups:
        return MashupCheck(False, "mashups desativados")
    if not neural_stems:
        return MashupCheck(False, "sem separação neural (Demucs)")
    if creativity == "subtle":
        return MashupCheck(False, "criatividade sutil")
    if style not in MASHUP_STYLES or has_loops:
        return MashupCheck(False, f"estilo {style} com efeito de corte ou loop")
    bpb = max(1, a.grid.beats_per_bar)
    if delivers_drop_b:
        if n_beats < max(MASHUP_DROP_MIN_BEATS, 6 * bpb):
            return MashupCheck(False, "virada curta entregando drop de B")
        swap_beat = max(bpb, (n_beats // 2 // bpb) * bpb)
    else:
        if n_beats < max(MASHUP_MIN_BEATS, 3 * bpb):
            return MashupCheck(False, "virada curta")
        swap_beat = bpb
    if n_beats < swap_beat + 2 * bpb:
        return MashupCheck(False, "virada curta")
    if b_scale != 1.0:
        return MashupCheck(False, "half-time ou double-time")
    if a.bpm <= 0 or b.bpm <= 0 or max(a.bpm, b.bpm) / min(a.bpm, b.bpm) > MASHUP_MAX_TEMPO_RATIO:
        return MashupCheck(False, "andamentos distantes")

    a0, a1 = cue_out_a - n_beats + swap_beat, cue_out_a - bpb
    b0, b1 = cue_in_b + swap_beat, cue_in_b + n_beats - bpb
    pa = a.profile.slice_beats(a0, a1)
    pb = b.profile.slice_beats(b0, b1)
    vocal_a = float(np.mean(pa.vocal_activity))
    vocal_b = float(np.mean(pb.vocal_activity))
    tiv = float(np.mean(tiv_beatwise_similarity(
        np.roll(pa.chroma, int(pitch_a), axis=0), np.roll(pb.chroma, int(pitch_b), axis=0),
    )))
    gap = window_level_db(b, b0, b1) - window_level_db(a, a0, a1)
    if vocal_a < MASHUP_MIN_VOCAL_A:
        return MashupCheck(False, "pouca voz em A", vocal_a, vocal_b, tiv, gap, swap_beat, int(pitch_b))
    if vocal_b > MASHUP_MAX_VOCAL_B:
        return MashupCheck(False, "muita voz em B no miolo", vocal_a, vocal_b, tiv, gap, swap_beat, int(pitch_b))
    if abs(gap) > MASHUP_MAX_LEVEL_GAP_DB:
        return MashupCheck(
            False, "volumes das janelas muito diferentes", vocal_a, vocal_b, tiv, gap, swap_beat, int(pitch_b),
        )
    if camelot_score < MASHUP_MIN_CAMELOT or tiv < MASHUP_MIN_TIV:
        return MashupCheck(False, "tons pouco compatíveis", vocal_a, vocal_b, tiv, gap, swap_beat, int(pitch_b))
    return MashupCheck(True, "ok", vocal_a, vocal_b, tiv, gap, swap_beat, int(pitch_b))


def resolve_mashup_pitch(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    style: str,
    pitch_a: int,
    hm: HarmonicMatch,
    allow_pitch_shift: bool,
    b_scale: float,
    has_loops: bool,
    creativity: CreativityLevel,
    neural_stems: bool,
    delivers_drop_b: bool = False,
    allow_mashups: bool = True,
) -> tuple[MashupCheck, HarmonicMatch]:
    """Checa o mashup na janela; se falhar só por tom e `allow_pitch_shift=True`, testa até ±2 semitons em B.

    Só devolve um `HarmonicMatch` com ±2 semitons quando o mashup realmente passa (ex.: transposição para tom
    exato com TIV alinhado batida a batida); caso contrário preserva o `hm` original.
    """
    pitch_b = hm.pitch_shift if allow_pitch_shift else 0
    base = check_mashup(
        a, b, cue_out_a, cue_in_b, n_beats,
        style=style,
        pitch_a=pitch_a,
        pitch_b=pitch_b,
        camelot_score=hm.score,
        b_scale=b_scale,
        has_loops=has_loops,
        creativity=creativity,
        neural_stems=neural_stems,
        delivers_drop_b=delivers_drop_b,
        allow_mashups=allow_mashups,
    )
    if base.ok or not allow_pitch_shift or base.reason != "tons pouco compatíveis":
        return base, hm

    win_a = (cue_out_a - n_beats, cue_out_a)
    win_b = (cue_in_b, cue_in_b + n_beats)
    eff_key_a = (a.key_at_range(*win_a) if a.has_modulation else a.key).transpose(pitch_a)
    key_b = b.key_at_range(*win_b) if b.has_modulation else b.key
    wide_hm = harmonic_compatibility(
        eff_key_a, key_b, allow_pitch_shift=True, max_pitch_shift=MASHUP_MAX_PITCH_SHIFT,
    )
    if wide_hm.pitch_shift == pitch_b and wide_hm.score == hm.score:
        return base, hm

    wide = check_mashup(
        a, b, cue_out_a, cue_in_b, n_beats,
        style=style,
        pitch_a=pitch_a,
        pitch_b=wide_hm.pitch_shift,
        camelot_score=wide_hm.score,
        b_scale=b_scale,
        has_loops=has_loops,
        creativity=creativity,
        neural_stems=neural_stems,
        delivers_drop_b=delivers_drop_b,
        allow_mashups=allow_mashups,
    )
    if wide.ok:
        return wide, wide_hm
    return base, hm


def find_mashup_cue_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    *,
    pitch_a: int,
    allow_pitch_shift: bool,
    n_beats: int,
    min_cue_in_a: int,
    min_drop_sustain_until: int | None,
    mix_mode: MixMode,
    creativity: CreativityLevel,
    neural_stems: bool,
    allow_mashups: bool = True,
) -> tuple[CuePairDecision, MashupCheck, HarmonicMatch] | None:
    """Busca uma janela dedicada de mashup (trecho vocal marcante de A × groove instrumental de B).

    Usada quando a janela padrão do `cue_selector` (que tende a buscar outros calmos) não formou mashup.
    Só devolve um par quando supera uma barra alta de qualidade vocal, harmônica (TIV), equilíbrio de volume
    e borda limpa de frase vocal, respeitando sustentação de drop e espaço solo restante em B.
    """
    if not (allow_mashups and neural_stems and creativity != "subtle"):
        return None
    if mix_mode == "full":
        return None
    bpb = max(1, a.grid.beats_per_bar)
    if n_beats < max(MASHUP_MIN_BEATS, 3 * bpb):
        return None
    b_scale = resolve_tempo_scale(a.bpm, b.bpm)
    if b_scale != 1.0:
        return None
    if a.bpm <= 0 or b.bpm <= 0 or max(a.bpm, b.bpm) / min(a.bpm, b.bpm) > MASHUP_MAX_TEMPO_RATIO:
        return None

    na, nb = len(a.profile), len(b.profile)
    min_solo_pad = 12 if na >= min_cue_in_a + n_beats + 12 else 4
    min_out_a = min(na, max(min_cue_in_a + n_beats + min_solo_pad, n_beats))
    drops_a = _track_drops(a)
    drops_b = _track_drops(b)
    sustain_floor = _sustain_floor(a, drops_a, n_beats, min_cue_in_a, min_drop_sustain_until)
    if sustain_floor is not None and na >= sustain_floor + n_beats:
        min_out_a = max(min_out_a, min(na, sustain_floor + n_beats))
    if min_out_a > na:
        return None

    # Candidatos de saída de A: destaques, seções cantadas e os melhores compassos vocais
    out_raw: list[int] = []
    for hl in a.highlights:
        out_raw.append(a.grid.snap_to_bar(min(na, hl.start_beat + n_beats)))
        out_raw.append(a.grid.snap_to_bar(min(na, hl.end_beat), "floor"))
    for sec in a.sections:
        if sec.label in ("drop", "verse", "outro"):
            out_raw.append(a.grid.snap_to_bar(min(na, sec.start_beat + n_beats)))
            out_raw.append(a.grid.snap_to_bar(min(na, sec.end_beat), "floor"))
    # Varredura por compasso para achar ganchos vocais fortes fora das bordas de seção
    voc_scan: list[tuple[float, int]] = []
    start_scan = a.grid.snap_to_bar(min_out_a, "ceil")
    for c_out in range(start_scan, na + 1, bpb):
        v_body = float(np.mean(a.profile.vocal_activity[c_out - n_beats + bpb : c_out - bpb]))
        if v_body >= _DEDICATED_MIN_VOCAL_A:
            voc_scan.append((v_body, c_out))
    voc_scan.sort(key=lambda item: (-item[0], -item[1]))
    out_raw.extend(c for _, c in voc_scan[:6])
    out_cands = [c for c in dict.fromkeys(out_raw) if min_out_a <= c <= na]
    # Filtra rapidamente só saídas com voz forte no miolo
    out_cands = [
        c for c in out_cands
        if float(np.mean(a.profile.vocal_activity[c - n_beats + bpb : c - bpb])) >= _DEDICATED_MIN_VOCAL_A
    ][:10]
    if not out_cands:
        return None

    # Candidatos de entrada de B: intros, grooves instrumentais e cue_in sem voz densa no miolo
    max_in_b = max(0, nb - n_beats - 4)
    in_raw: list[int] = list(b.cue_in_candidates)
    for sec in b.sections:
        if sec.label in ("intro", "buildup", "verse", "drop"):
            in_raw.append(b.grid.snap_to_phrase(max(0, sec.start_beat), phrase_bars=4))
            in_raw.append(b.grid.snap_to_bar(max(0, sec.start_beat)))
    for lc in b.loop_candidates:
        if lc.kind in ("instrumental_groove", "buildup_groove") and lc.vocal_mean <= _DEDICATED_MAX_VOCAL_B:
            in_raw.append(b.grid.snap_to_bar(max(0, lc.start_beat)))
    in_cands = [
        c for c in dict.fromkeys(in_raw)
        if 0 <= c <= max_in_b and not _misplaced_drops(c, n_beats, drops_b)
    ]
    roomy = [c for c in in_cands if nb - (c + n_beats) >= n_beats + 4]
    if roomy:
        in_cands = roomy
    in_cands = [
        c for c in in_cands
        if float(np.mean(b.profile.vocal_activity[c + bpb : c + n_beats - bpb])) <= _DEDICATED_MAX_VOCAL_B
    ][:8]
    if not in_cands:
        return None

    best_score = -1e9
    best_result: tuple[CuePairDecision, MashupCheck, HarmonicMatch] | None = None
    for c_out in out_cands:
        vbc_a = vocal_boundary_cleanliness(a.profile, c_out - n_beats, n_beats)
        in_highlight = any(
            not (c_out <= hl.start_beat or (c_out - n_beats) >= hl.end_beat) for hl in a.highlights
        )
        for c_in in in_cands:
            dec = evaluate_cue_pair(
                a, b, c_out, c_in, n_beats,
                mix_mode=mix_mode,
                creativity=creativity,
                min_cue_in_a=min_cue_in_a,
                min_drop_sustain_until=min_drop_sustain_until,
            )
            delivered = [d for d in drops_b if c_in - 2 <= d <= c_in + n_beats + 4]
            delivers_drop_b = dec.archetype in DROP_ARCHETYPES and bool(delivered)

            win_a = (c_out - n_beats, c_out)
            win_b = (c_in, c_in + n_beats)
            eff_key_a = (a.key_at_range(*win_a) if a.has_modulation else a.key).transpose(pitch_a)
            key_b = b.key_at_range(*win_b) if b.has_modulation else b.key
            hm0 = harmonic_compatibility(eff_key_a, key_b, allow_pitch_shift=allow_pitch_shift)
            mash, hm = resolve_mashup_pitch(
                a, b, c_out, c_in, n_beats,
                style="stem_vocal_bridge",
                pitch_a=pitch_a,
                hm=hm0,
                allow_pitch_shift=allow_pitch_shift,
                b_scale=b_scale,
                has_loops=False,
                creativity=creativity,
                neural_stems=neural_stems,
                delivers_drop_b=delivers_drop_b,
                allow_mashups=allow_mashups,
            )
            if not mash.ok:
                continue
            if (
                mash.vocal_a < _DEDICATED_MIN_VOCAL_A
                or mash.vocal_b > _DEDICATED_MAX_VOCAL_B
                or mash.tiv < _DEDICATED_MIN_TIV
                or abs(mash.level_gap_db) > _DEDICATED_MAX_LEVEL_GAP_DB
            ):
                continue

            rhythm = strong_weak_beat_alignment_score(a.profile, b.profile, c_out, c_in, n_beats)
            sc = (
                0.35 * mash.tiv
                + 0.30 * mash.vocal_a
                - 0.35 * mash.vocal_b
                + 0.15 * rhythm
                + 0.12 * vbc_a
                - 0.02 * abs(mash.level_gap_db)
                - 0.04 * abs(hm.pitch_shift)
                + (0.06 if in_highlight else 0.0)
            )
            if sc > best_score:
                best_score = sc
                best_result = (dec, mash, hm)

    return best_result

"""Seleção inteligente de trechos, pares (Cue-Out de A, Cue-In de B), cortes internos e loops DJ."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis import (
    DROP_MIN_SEPARATION,
    detect_all_drops,
    strong_weak_beat_alignment_score,
    vocal_boundary_cleanliness,
)
from ..domain import (
    BeatCut,
    CreativityLevel,
    LoopMode,
    LoopRole,
    LoopSpec,
    MixMode,
    TrackAnalysis,
    tiv_beatwise_similarity,
    tonnetz_distance,
)
from ..ml.trainer import STRETCH_COST_BACKSPIN, STRETCH_COST_CUT, STRETCH_COST_SHORT, transition_stretch_cost


@dataclass(frozen=True)
class CuePairDecision:
    cue_out_a: int
    cue_in_b: int
    transition_beats: int
    vocal_overlap: float
    harmonic_clash: float
    energy_jump: float
    score: float
    archetype: str = "outro_intro"
    tiv_similarity: float = 0.7


DROP_DELIVERY_TOLERANCE = 2  # batidas entre o drop de B e o ponto de troca (o drop é alinhado ao compasso)
DROP_ARCHETYPES: tuple[str, ...] = ("drop_outro_x_buildup_drop", "drop_x_drop")


def drop_delivery_beat(cue_in_b: int, n_beats: int) -> int:
    """Batida de B em que a virada entrega o drop: o meio da virada (`cue_in_b + n_beats // 2`).

    É onde os estilos com troca trocam o grave (templates do DDSP em u = 0,5), onde o riser termina e
    onde o `sub_drop` dispara. Antes o drop de B caía no fim da virada, 8 batidas depois da troca.
    """
    return int(cue_in_b) + int(n_beats) // 2


def _drop_delivery_fits(n_track: int, drop_beat: int, n_beats: int) -> bool:
    """Cabe entregar o drop em `drop_beat` e ainda sair de B depois?

    Faixa longa: o drop sustenta 32 batidas (Turrell et al. 2025) antes da virada de saída, de até
    `n_beats` batidas. Faixa curta (< 80 batidas): só a virada de saída depois do fim da entrada.
    Sem isso, um drop no fim de B deixava a virada de saída colada na de entrada (solo negativo).
    """
    need = 32 + n_beats if n_track >= 80 else n_beats // 2 + n_beats + 4
    return drop_beat - n_beats // 2 >= 0 and n_track - drop_beat >= need


def _track_drops(track: TrackAnalysis) -> list[int]:
    """Drops da faixa; `track.drop` só entra se estiver longe dos outros (análise antiga ou editada à mão)."""
    n = len(track.profile)
    drops = list(detect_all_drops(track.profile, track.grid))
    extra = track.drop
    if extra is not None and 0 <= extra < n and all(abs(extra - d) >= DROP_MIN_SEPARATION for d in drops):
        drops.append(extra)
    return sorted(set(drops))


def _section_at(track: TrackAnalysis, beat: int) -> str:
    if not track.sections:
        return "verse"
    b = max(0, beat)
    for sec in track.sections:
        if sec.start_beat <= b < sec.end_beat:
            return sec.label
    if b >= track.sections[-1].end_beat:
        return track.sections[-1].label
    return track.sections[0].label


def _near_phrase(track: TrackAnalysis, beat: int, tol: int = 1) -> bool:
    """True se `beat` cai a até `tol` batidas de uma fronteira de frase da Apple (`phrase_boundaries`)."""
    return any(abs(int(beat) - int(pb)) <= tol for pb in track.phrase_boundaries)


def _snap_p2_bars(target: int, max_beats: int, bpb: int) -> int:
    if bpb == 4:
        cap = min(target, max_beats)
        for cand in (64, 32, 16, 8, 4):
            if cand <= cap:
                return cand
        return 4
    return max(4, min(target, max_beats))


def choose_transition_length(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float = 1.0,
    requested_beats: int | None = None,
    mix_mode: MixMode = "club",
    *,
    creativity: CreativityLevel = "club",
    archetype: str | None = None,
) -> int:
    """Define a duração ideal da transição em batidas (4, 8, 16, 32 ou 64 batidas — Kim 2020 Fig. 6)."""
    max_possible = min(len(a.profile) // 3, len(b.profile) // 3)
    bpb = max(1, a.grid.beats_per_bar)
    max_bars = max(1, max_possible // bpb)
    max_beats = max(4, max_bars * bpb)

    if requested_beats is not None:
        snapped = max(4, int(round(requested_beats / bpb)) * bpb)
        return min(snapped, max_beats)

    cost = transition_stretch_cost(a.bpm, b.bpm)
    min_len = min(len(a.profile), len(b.profile))
    voc_avg = 0.5 * (a.vocal_density + b.vocal_density)

    # Preserva faixas curtas de teste/demo (< 80 batidas) dentro de limites seguros
    if min_len < 80:
        if cost > STRETCH_COST_CUT:
            target = 4 if (creativity == "festival" or mix_mode in ("quick_mix", "festival")) else 8
        elif mix_mode in ("quick_mix", "festival") or cost > STRETCH_COST_SHORT:
            target = 8
        else:
            target = 16
        return _snap_p2_bars(target, max_beats, bpb)

    # Cortes rápidos (4 ou 8 batidas) para saltos extremos de BPM ou drop-swaps decisivos
    if cost > STRETCH_COST_CUT:
        target = 4 if (creativity == "festival" or mix_mode in ("quick_mix", "festival")) else 8
        return _snap_p2_bars(target, max_beats, bpb)

    if cost > STRETCH_COST_BACKSPIN:
        target = 4 if (creativity == "festival" and camelot_score < 0.55) else 8
        return _snap_p2_bars(target, max_beats, bpb)

    if mix_mode in ("quick_mix", "festival"):
        if cost > STRETCH_COST_SHORT or camelot_score < 0.58:
            target = 4 if (creativity == "festival" and camelot_score < 0.50) else 8
        elif archetype == "drop_x_drop" and creativity != "subtle":
            target = 4 if (creativity == "festival" and camelot_score < 0.65) else 8
        elif cost <= 0.05 and max_beats >= 16 and voc_avg <= 0.35:
            target = 16
        else:
            target = 8
        return _snap_p2_bars(target, max_beats, bpb)

    if mix_mode == "full":
        if cost <= 0.03 and camelot_score >= 0.78 and voc_avg <= 0.28 and max_beats >= 64:
            target = 64
        elif cost <= 0.06 and max_beats >= 32:
            target = 32
        elif cost <= STRETCH_COST_SHORT and max_beats >= 16:
            target = 16
        else:
            target = 8
        return _snap_p2_bars(target, max_beats, bpb)

    # Modo club: desbloqueia 32/64 batidas para blends estruturais e 4/8 batidas para drop-swaps/cortes
    if cost > STRETCH_COST_SHORT:
        target = 4 if (creativity == "festival" and camelot_score < 0.45) else 8
    elif archetype == "drop_x_drop" and creativity != "subtle":
        target = 4 if (creativity == "festival" and camelot_score < 0.60) else 8
    elif archetype == "drop_x_intro_buildup" and creativity == "festival" and voc_avg > 0.35:
        target = 8
    elif (
        cost <= 0.03
        and camelot_score >= 0.85
        and voc_avg <= 0.22
        and max_beats >= 64
        and archetype in (None, "outro_x_intro", "drop_outro_x_buildup_drop")
    ):
        target = 64
    elif cost <= 0.055 and camelot_score >= 0.70 and voc_avg <= 0.32 and max_beats >= 32:
        target = 32
    elif max_beats >= 16 and voc_avg <= 0.48:
        target = 16
    else:
        target = 8

    return _snap_p2_bars(target, max_beats, bpb)


def _smart_excerpt_candidates(
    track: TrackAnalysis,
    n_beats: int,
    mix_mode: MixMode,
    min_cue_in: int = 0,
    *,
    creativity: CreativityLevel = "club",
) -> tuple[list[int], list[int]]:
    """Enriquece os candidatos de Cue-In e Cue-Out cobrindo os 4 arquétipos empíricos (Kim 2024)."""
    n = len(track.profile)
    bpb = max(1, track.grid.beats_per_bar)
    in_cands = [c for c in track.cue_in_candidates if 0 <= c <= max(0, n - n_beats - 4)]
    out_cands = [c for c in track.cue_out_candidates if min_cue_in + n_beats + 4 <= c <= n]

    # Em faixas curtas (< 80 batidas) ou modo full, preserva candidatos originais sem cortar demais
    if mix_mode == "full" or n < 80:
        return in_cands, out_cands

    hl_in: list[int] = []
    hl_out: list[int] = []
    drops = _track_drops(track)

    # 1. Candidatos guiados por múltiplos drops (Arquétipos Drop->Outro x Buildup->Drop e Drop x Drop)
    for d in drops:
        d_bar = track.grid.snap_to_bar(d)
        # Entrega do drop no ponto de troca, o meio da virada: cue_in_b + n_beats // 2 == drop_b. Vale também
        # para Drop x Drop (antes B entrava direto no drop e a troca vinha n/2 batidas depois dele).
        c_deliver = d_bar - n_beats // 2
        if 0 <= c_deliver <= n - n_beats - 4 and _drop_delivery_fits(n, d_bar, n_beats):
            hl_in.append(c_deliver)
        # Entrega alinhada à frase mais próxima (4 compassos) quando o ponto de troca continua no drop
        c_phrase = track.grid.snap_to_phrase(max(0, c_deliver), phrase_bars=4)
        if (
            0 <= c_phrase <= n - n_beats - 4
            and abs(drop_delivery_beat(c_phrase, n_beats) - d_bar) <= bpb
            and _drop_delivery_fits(n, d_bar, n_beats)
        ):
            hl_in.append(c_phrase)
        # Saída após sustentação mínima de 32 batidas no drop/core (Turrell et al. 2025)
        for sustain in (32 + n_beats, 48 + n_beats, 32):
            c_out_d = track.grid.snap_to_bar(min(n, d_bar + sustain), "floor")
            if min_cue_in + n_beats + 4 <= c_out_d <= n and c_out_d >= d_bar + 32:
                hl_out.append(c_out_d)

    if mix_mode in ("quick_mix", "festival"):
        for hl in track.highlights:
            c_in = track.grid.snap_to_phrase(max(0, hl.start_beat), phrase_bars=4)
            if c_in > n - n_beats - 4:
                c_in = track.grid.snap_to_bar(max(0, hl.start_beat))
            target_len = 48 if mix_mode == "festival" else 64
            c_out = track.grid.snap_to_bar(min(n - bpb, max(hl.end_beat, c_in + target_len)), "floor")
            if 0 <= c_in <= n - n_beats - 4:
                hl_in.append(c_in)
            if min_cue_in + n_beats + 8 <= c_out <= n and c_out >= c_in + n_beats + 16:
                hl_out.append(c_out)

    # 2. Candidatos alinhados à frase por seções (Intro / Buildup / Drop / Breakdown / Outro)
    for sec in track.sections:
        if sec.label in ("buildup", "intro", "verse", "drop"):
            c_phrase = track.grid.snap_to_phrase(max(0, sec.start_beat), phrase_bars=4)
            c_bar = track.grid.snap_to_bar(max(0, sec.start_beat))
            for cand in (c_phrase, c_bar):
                ok_club = mix_mode != "club" or sec.start_beat <= int(n * 0.60) or sec.label == "buildup"
                if 0 <= cand <= n - n_beats - 4 and ok_club:
                    hl_in.append(cand)
        if sec.label in ("outro", "breakdown", "drop") and sec.end_beat >= min_cue_in + n_beats + 8:
            c_end_p = track.grid.snap_to_phrase(min(n, sec.end_beat), phrase_bars=4)
            c_end_b = track.grid.snap_to_bar(min(n, sec.start_beat + n_beats), "floor")
            for cand in (c_end_p, sec.end_beat, c_end_b):
                c_ok = track.grid.snap_to_bar(min(n, cand), "floor")
                if min_cue_in + n_beats + 8 <= c_ok <= n and (sec.start_beat >= int(n * 0.35) or sec.label == "drop"):
                    hl_out.append(c_ok)

    if creativity == "subtle":
        # Em criatividade sutil, prioriza entradas clássicas (intro/outro) antes dos saltos de drop
        merged_in = list(dict.fromkeys(in_cands + hl_in))
        merged_out = list(dict.fromkeys(out_cands + hl_out))
    else:
        merged_in = list(dict.fromkeys(hl_in + in_cands))
        merged_out = list(dict.fromkeys(hl_out + out_cands))
    return merged_in, merged_out


def _misplaced_drops(cue_in_b: int, n_beats: int, drops_b: list[int]) -> list[int]:
    """Drops de B dentro da virada (±2 batidas) que não caem no ponto de troca."""
    mid = drop_delivery_beat(cue_in_b, n_beats)
    return [
        d for d in drops_b
        if cue_in_b - 2 <= d <= cue_in_b + n_beats + 2 and abs(d - mid) > DROP_DELIVERY_TOLERANCE
    ]


def _deliver_drops_at_swap(track: TrackAnalysis, cands: list[int], n_beats: int, drops: list[int]) -> list[int]:
    """Entradas de B com um drop dentro da virada passam a entregá-lo no ponto de troca (meio da virada).

    Vale para todo candidato (seções, highlights, cues da análise): um drop de B no começo ou no fim da
    virada soaria fora da troca de qualquer estilo. A entrada que não dá para ajustar sai da lista.
    """
    n = len(track.profile)

    def _fits(c: int) -> bool:
        mid = drop_delivery_beat(c, n_beats)
        delivered = [d for d in drops if abs(d - mid) <= DROP_DELIVERY_TOLERANCE]
        return not delivered or _drop_delivery_fits(n, mid, n_beats)

    out: list[int] = []
    for c in cands:
        misplaced = _misplaced_drops(c, n_beats, drops)
        if not misplaced:
            if _fits(c):
                out.append(c)
            continue
        mid = drop_delivery_beat(c, n_beats)
        target = min(misplaced, key=lambda d: (abs(d - mid), d))
        shifted = track.grid.snap_to_bar(target) - n_beats // 2
        if 0 <= shifted <= n - n_beats - 4 and not _misplaced_drops(shifted, n_beats, drops) and _fits(shifted):
            out.append(shifted)
    if out:
        return list(dict.fromkeys(out))
    # Nenhuma entrada serviu: a primeira, em compasso, sem drop de B dentro da virada
    bpb = max(1, track.grid.beats_per_bar)
    for c in range(track.grid.downbeat_phase, max(track.grid.downbeat_phase + 1, n - n_beats - 3), bpb):
        if not any(c - 2 <= d <= c + n_beats + 2 for d in drops):
            return [c]
    return list(cands)


def _classify_archetype(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    drops_a: list[int],
    drops_b: list[int],
) -> tuple[str, int, bool]:
    """Classifica o par `(cue_out_a, cue_in_b)` num dos 4 arquétipos empíricos de Kim (2024, §5.3.5).

    Os dois arquétipos de drop exigem um drop de B no ponto de troca (`drop_delivery_beat`, ±2 batidas):
    `drop_x_drop` quando A ainda está no drop dele nesse ponto, `drop_outro_x_buildup_drop` quando A já saiu.
    Retorna `(archetype, distância do drop de B ao ponto de troca, B entrega um drop)`.
    """
    sec_a = _section_at(a, max(0, cue_out_a - max(1, n_beats // 2)))
    sec_a_start = _section_at(a, max(0, cue_out_a - n_beats))
    sec_b_in = _section_at(b, cue_in_b)
    sec_b_mid = _section_at(b, min(len(b.profile) - 1, cue_in_b + max(0, n_beats // 2)))

    delivery = drop_delivery_beat(cue_in_b, n_beats)
    deliver_dist = min((abs(delivery - d) for d in drops_b), default=999)
    delivers_drop = deliver_dist <= DROP_DELIVERY_TOLERANCE

    a_from_drop = (
        sec_a == "drop"
        or sec_a_start == "drop"
        or any(d <= cue_out_a - max(1, n_beats // 2) and cue_out_a <= d + 64 for d in drops_a)
    )

    if delivers_drop:
        return ("drop_x_drop" if sec_a == "drop" else "drop_outro_x_buildup_drop"), deliver_dist, True
    if a_from_drop and (sec_b_in in ("intro", "buildup", "verse") or sec_b_mid in ("intro", "buildup")):
        return "drop_x_intro_buildup", deliver_dist, False
    return "outro_x_intro", deliver_dist, False


_ARCH_WEIGHTS: dict[CreativityLevel, dict[str, float]] = {
    "subtle": {
        "outro_x_intro": 0.08,
        "drop_outro_x_buildup_drop": 0.07,
        "drop_x_intro_buildup": 0.05,
        "drop_x_drop": 0.02,
    },
    "club": {
        "drop_outro_x_buildup_drop": 0.14,
        "drop_x_intro_buildup": 0.10,
        "drop_x_drop": 0.09,
        "outro_x_intro": 0.06,
    },
    "festival": {
        "drop_outro_x_buildup_drop": 0.20,
        "drop_x_drop": 0.17,
        "drop_x_intro_buildup": 0.10,
        "outro_x_intro": 0.03,
    },
}


@dataclass(frozen=True)
class _PairScoring:
    """O que a nota de um par (cue_out de A, cue_in de B) precisa saber das duas faixas e da janela."""

    n_beats: int
    min_cue_in_a: int
    drops_a: list[int]
    drops_b: list[int]
    ea_full: np.ndarray
    eb_full: np.ndarray
    target_span_a: float | None
    mix_mode: MixMode
    creativity: CreativityLevel


def _target_span_a(
    na: int, mix_mode: MixMode, sustain_floor: int | None, n_beats: int, min_cue_in_a: int,
) -> float | None:
    """Alvo de duração solo da faixa A dependendo do mix_mode (apenas para faixas longas)."""
    target_span_a: float | None = None
    if na >= 80:
        if mix_mode == "festival":
            target_span_a = 56.0
        elif mix_mode == "quick_mix":
            target_span_a = 72.0
        elif mix_mode == "club":
            target_span_a = max(80.0, na * 0.68)
        if sustain_floor is not None and target_span_a is not None:
            target_span_a = max(target_span_a, float(sustain_floor + n_beats - min_cue_in_a))
    return target_span_a


def _sustain_floor(
    a: TrackAnalysis, drops_a: list[int], n_beats: int, min_cue_in_a: int, min_drop_sustain_until: int | None,
) -> int | None:
    """Condição de contorno de Turrell et al. (2025): se A recebeu/possui drop ativo, sustenta >= 32 batidas."""
    na = len(a.profile)
    sustain_floor = min_drop_sustain_until
    if sustain_floor is None and na >= 80:
        for d in drops_a:
            if min_cue_in_a - 4 <= d <= min_cue_in_a + 32 and na >= d + 32 + n_beats + 4:
                sustain_floor = d + 32
                break
    return sustain_floor


def _score_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    ctx: _PairScoring,
    cue_out: int,
    cue_in: int,
    *,
    prior_bonus: float,
) -> CuePairDecision:
    """Nota de um par: arquétipos de Kim (2024), TIV, ritmo forte/fraco, frase, entrega e sustentação de drop."""
    n_beats = ctx.n_beats
    creativity = ctx.creativity
    nb = len(b.profile)
    bpb_a = max(1, a.grid.beats_per_bar)
    bpb_b = max(1, b.grid.beats_per_bar)

    pa = a.profile.slice_beats(cue_out - n_beats, cue_out)
    ea_win = float(np.mean(ctx.ea_full[max(0, cue_out - n_beats) : cue_out]))

    pacing_bonus = 0.0
    if ctx.target_span_a is not None:
        span = float(cue_out - ctx.min_cue_in_a)
        pacing_bonus = 0.12 * max(0.0, 1.0 - abs(span - ctx.target_span_a) / max(32.0, ctx.target_span_a))

    a_phrase_dist = abs(cue_out - a.grid.snap_to_phrase(cue_out, phrase_bars=4))
    a_bar_aligned = ((cue_out - a.grid.downbeat_phase) % bpb_a) == 0
    # Frase musical real detectada pela Apple (não só múltiplos de 16 batidas); 0 sem esses dados
    a_apple_phrase = 0.03 if (a.phrase_boundaries and _near_phrase(a, cue_out)) else 0.0

    pb = b.profile.slice_beats(cue_in, cue_in + n_beats)
    eb_win = float(np.mean(ctx.eb_full[cue_in : min(nb, cue_in + n_beats)]))

    voc_ov = float(np.mean(pa.vocal_activity * pb.vocal_activity))
    td = float(np.mean(tonnetz_distance(pa.chroma, pb.chroma)))
    tiv_sim = float(np.mean(tiv_beatwise_similarity(pa.chroma, pb.chroma)))
    rhythm_align = strong_weak_beat_alignment_score(a.profile, b.profile, cue_out, cue_in, n_beats)
    e_jump = eb_win - ea_win

    archetype, deliver_dist, enters_drop_b = _classify_archetype(
        a, b, cue_out, cue_in, n_beats, ctx.drops_a, ctx.drops_b,
    )

    # Bônus de alinhamento à frase de 4/8 compassos + entrega exata no drop de B
    b_phrase_dist = abs(cue_in - b.grid.snap_to_phrase(cue_in, phrase_bars=4))
    b_bar_aligned = ((cue_in - b.grid.downbeat_phase) % bpb_b) == 0
    phrase_bonus = (0.04 if a_phrase_dist <= 1 else (0.02 if a_bar_aligned else 0.0)) + (
        0.04 if (b_phrase_dist <= 1 or deliver_dist <= 1) else (0.02 if b_bar_aligned else 0.0)
    )
    if a_apple_phrase or b.phrase_boundaries:
        phrase_bonus += a_apple_phrase + (0.03 if (b.phrase_boundaries and _near_phrase(b, cue_in)) else 0.0)
    # Baixo dos dois decks juntos NÃO entra na nota: testado em 2026-11-23, uma penalidade de 0,08
    # empurrava a saída de A para buildups/breakdowns sem baixo e o DDSP piorava (Guess -> Bizarre:
    # +86% -> -245%). O grave duplo é papel do bass swap/DDSP; `bass_overlap` fica como métrica.

    drop_delivery_bonus = 0.0
    if deliver_dist == 0:
        drop_delivery_bonus = 0.22 if creativity != "subtle" else 0.10
    elif deliver_dist == 1:
        drop_delivery_bonus = 0.18 if creativity != "subtle" else 0.08
    elif deliver_dist <= 2:
        drop_delivery_bonus = 0.08

    # Turrell et al. (2025): penaliza entrada em drop que não permita >= 32 batidas de permanência;
    # em faixas curtas (< 80 batidas), evita cue_in tardio demais que comprima o trecho solo futuro
    sustain_penalty = 0.0
    if nb >= 80 and enters_drop_b:
        if not _drop_delivery_fits(nb, drop_delivery_beat(cue_in, n_beats), n_beats):
            sustain_penalty = 0.42
    elif nb >= 36 and nb < 80 and (nb - cue_in) < (n_beats + 24):
        sustain_penalty = 0.28

    # NÃO penaliza lift positivo de energia em drops; apenas colapso brusco não intencional
    if e_jump >= 0.0:
        energy_term = (
            0.11 * min(0.6, e_jump)
            if archetype in ("drop_outro_x_buildup_drop", "drop_x_drop")
            else 0.04 * min(0.5, e_jump)
        )
    else:
        thresh = -0.35 if archetype == "drop_x_intro_buildup" else -0.14
        excess_drop = max(0.0, -(e_jump - thresh))
        energy_term = -0.18 * min(1.0, excess_drop)

    arch_bonus = _ARCH_WEIGHTS[creativity].get(archetype, 0.06)
    energy_bonus = 0.08 * eb_win if ctx.mix_mode in ("quick_mix", "festival") else 0.0

    score = (
        1.0
        - 0.34 * voc_ov
        - 0.18 * td
        + 0.22 * tiv_sim
        + 0.12 * rhythm_align
        + energy_term
        + phrase_bonus
        + drop_delivery_bonus
        + arch_bonus
        + prior_bonus
        + pacing_bonus
        + energy_bonus
        - sustain_penalty
    )

    return CuePairDecision(
        cue_out_a=int(cue_out),
        cue_in_b=int(cue_in),
        transition_beats=int(n_beats),
        vocal_overlap=voc_ov,
        harmonic_clash=td,
        energy_jump=e_jump,
        score=score,
        archetype=archetype,
        tiv_similarity=tiv_sim,
    )


def _scored_cue_pairs(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    min_cue_in_a: int,
    requested_beats: int | None,
    mix_mode: MixMode,
    creativity: CreativityLevel,
    min_drop_sustain_until: int | None,
) -> list[CuePairDecision]:
    """Todos os pares candidatos com nota, na ordem de avaliação (saídas de A × entradas de B)."""
    n_beats = choose_transition_length(
        a, b, camelot_score, requested_beats=requested_beats, mix_mode=mix_mode, creativity=creativity,
    )

    na = len(a.profile)
    nb = len(b.profile)
    min_solo_pad = 12 if na >= min_cue_in_a + n_beats + 12 else 4
    min_out_a = min(na, max(min_cue_in_a + n_beats + min_solo_pad, n_beats))

    _, out_cands = _smart_excerpt_candidates(
        a, n_beats, mix_mode=mix_mode, min_cue_in=min_cue_in_a, creativity=creativity,
    )
    out_cands = [c for c in out_cands if min_out_a <= c <= na]

    drops_a = _track_drops(a)
    drops_b = _track_drops(b)

    sustain_floor = _sustain_floor(a, drops_a, n_beats, min_cue_in_a, min_drop_sustain_until)
    if sustain_floor is not None and na >= sustain_floor + n_beats:
        sustained_out = [c for c in out_cands if c - n_beats >= sustain_floor]
        if sustained_out:
            out_cands = sustained_out
        else:
            sustained_exit = [c for c in out_cands if c >= sustain_floor]
            if sustained_exit:
                out_cands = sustained_exit
            else:
                out_cands.append(min(na, max(min_out_a, a.grid.snap_to_bar(sustain_floor + n_beats, "ceil"))))

    if not out_cands:
        out_cands = [max(min_out_a, a.grid.snap_to_bar(na - a.grid.beats_per_bar, "floor"))]

    in_cands, _ = _smart_excerpt_candidates(b, n_beats, mix_mode=mix_mode, min_cue_in=0, creativity=creativity)
    in_cands = [c for c in in_cands if 0 <= c <= max(0, nb - n_beats - 4)]
    if not in_cands:
        in_cands = [min(b.grid.downbeat_phase, max(0, nb - n_beats))]
    in_cands = _deliver_drops_at_swap(b, in_cands, n_beats, drops_b)
    # Entrada tardia demais não deixa lugar para a virada de saída de B (do mesmo tamanho): as duas viradas
    # se sobreporiam (solo negativo). Só vale quando sobra alguma entrada com espaço.
    roomy = [c for c in in_cands if nb - (c + n_beats) >= n_beats + 4]
    if roomy:
        in_cands = roomy

    ctx = _PairScoring(
        n_beats=n_beats,
        min_cue_in_a=min_cue_in_a,
        drops_a=drops_a,
        drops_b=drops_b,
        ea_full=a.profile.energy_normalized(),
        eb_full=b.profile.energy_normalized(),
        target_span_a=_target_span_a(na, mix_mode, sustain_floor, n_beats, min_cue_in_a),
        mix_mode=mix_mode,
        creativity=creativity,
    )
    out: list[CuePairDecision] = []
    for idx_a, cue_out in enumerate(out_cands):
        for idx_b, cue_in in enumerate(in_cands):
            prior_bonus = 0.05 * (1.0 - idx_a / max(1, len(out_cands))) + 0.05 * (
                1.0 - idx_b / max(1, len(in_cands))
            )
            out.append(_score_pair(a, b, ctx, cue_out, cue_in, prior_bonus=prior_bonus))
    return out


def select_cue_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    min_cue_in_a: int = 0,
    requested_beats: int | None = None,
    mix_mode: MixMode = "club",
    *,
    creativity: CreativityLevel = "club",
    min_drop_sustain_until: int | None = None,
) -> CuePairDecision:
    """Avalia os 4 arquétipos empíricos de Kim (2024), TIV, ritmo forte/fraco e sustentação de drop (Turrell 2025)."""
    scored = _scored_cue_pairs(
        a, b, camelot_score, min_cue_in_a, requested_beats, mix_mode, creativity, min_drop_sustain_until,
    )
    return scored[_best_index(scored)]


def _best_index(scored: list[CuePairDecision]) -> int:
    """Índice do par de maior nota; no empate, o primeiro avaliado (sempre há ao menos um candidato)."""
    best = 0
    for k, cand in enumerate(scored):
        if cand.score > scored[best].score:
            best = k
    return best


def rank_cue_pairs(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    min_cue_in_a: int = 0,
    requested_beats: int | None = None,
    mix_mode: MixMode = "club",
    *,
    creativity: CreativityLevel = "club",
    min_drop_sustain_until: int | None = None,
) -> list[CuePairDecision]:
    """Os mesmos pares de `select_cue_pair`, da maior nota para a menor (empate: a ordem de avaliação).

    O primeiro é exatamente a escolha de `select_cue_pair`. Usado para mostrar alternativas à IA.
    """
    scored = _scored_cue_pairs(
        a, b, camelot_score, min_cue_in_a, requested_beats, mix_mode, creativity, min_drop_sustain_until,
    )
    best = _best_index(scored)
    rest = sorted(
        (c for k, c in enumerate(scored) if k != best),
        key=lambda c: -(c.score if c.score == c.score else float("-inf")),  # NaN (janela vazia) vai para o fim
    )
    return [scored[best], *rest]


def evaluate_cue_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    mix_mode: MixMode = "club",
    creativity: CreativityLevel = "club",
    min_cue_in_a: int = 0,
    min_drop_sustain_until: int | None = None,
) -> CuePairDecision:
    """Mede um par exato (escolhido fora do seletor, ex.: pela IA) com as mesmas medidas de `select_cue_pair`.

    A nota não inclui o bônus de posição na lista de candidatos (não há lista aqui).
    """
    drops_a = _track_drops(a)
    sustain_floor = _sustain_floor(a, drops_a, n_beats, min_cue_in_a, min_drop_sustain_until)
    ctx = _PairScoring(
        n_beats=int(n_beats),
        min_cue_in_a=min_cue_in_a,
        drops_a=drops_a,
        drops_b=_track_drops(b),
        ea_full=a.profile.energy_normalized(),
        eb_full=b.profile.energy_normalized(),
        target_span_a=_target_span_a(len(a.profile), mix_mode, sustain_floor, int(n_beats), min_cue_in_a),
        mix_mode=mix_mode,
        creativity=creativity,
    )
    return _score_pair(a, b, ctx, int(cue_out_a), int(cue_in_b), prior_bonus=0.0)


def select_internal_cuts(
    track: TrackAnalysis,
    solo_start: int,
    solo_end: int,
    mix_mode: MixMode = "club",
    creativity: CreativityLevel = "club",
) -> tuple[BeatCut, ...]:
    """Identifica cortes internos alinhados à frase (Hot Cue Jumps) para pular trechos parados/repetitivos.

    Só atua em faixas longas (`solo_beats >= 80`) fora do modo `full`, preservando sempre a harmonia
    (baixa distância cromática entre o compasso antes e depois do salto) e o pulso exato 4/4.
    """
    if mix_mode == "full" or creativity == "subtle":
        return ()
    solo_beats = solo_end - solo_start
    if solo_beats < 80:
        return ()

    bpb = max(1, track.grid.beats_per_bar)
    phrase = bpb * 4  # 16 batidas = 4 compassos
    e_norm = track.profile.energy_normalized()
    chroma = track.profile.chroma
    c_norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma_n = chroma / c_norms
    global_e = float(np.mean(e_norm[solo_start:solo_end]))

    max_cuts = 2 if (mix_mode == "festival" or creativity == "festival") else 1
    candidates: list[tuple[float, BeatCut]] = []

    for sec in track.sections:
        # Só corta breakdowns longos ou versos arrastados de baixa energia no miolo do solo
        if sec.label not in ("breakdown", "verse"):
            continue
        if sec.beats < phrase * 2:
            continue
        s0 = track.grid.snap_to_bar(max(solo_start + phrase, sec.start_beat + bpb * 2), "ceil")
        s1 = track.grid.snap_to_bar(min(solo_end - phrase, sec.end_beat - bpb * 2), "floor")
        # Garante salto exato de múltiplos de frase (16 batidas)
        skip_len = ((s1 - s0) // phrase) * phrase
        if skip_len < phrase:
            continue
        c_end = s0 + skip_len
        if c_end > solo_end - phrase or s0 < solo_start + phrase:
            continue

        seg_e = float(np.mean(e_norm[s0:c_end]))
        seg_voc = float(np.mean(track.profile.vocal_activity[s0:c_end]))
        # Não corta no meio de um vocal forte em modo club (evita cortar frase cantada!)
        if seg_voc > 0.42 and mix_mode == "club":
            continue
        if seg_e > global_e * (0.90 if mix_mode == "festival" else 0.80):
            continue

        # Compatibilidade harmônica na emenda do salto
        c_prev = chroma_n[:, max(0, s0 - 1)]
        c_next = chroma_n[:, min(len(e_norm) - 1, c_end)]
        harm_sim = float(np.clip(np.dot(c_prev, c_next), 0.0, 1.0))
        if harm_sim < 0.45:
            continue

        reason = (
            f"Pula {sec.label} de baixa energia ({skip_len} batidas) direto para a próxima frase"
            if sec.label == "breakdown"
            else f"Compacta trecho longo ({skip_len} batidas) mantendo ritmo de pista"
        )
        score = (global_e - seg_e) * 1.5 + 0.45 * harm_sim + 0.15 * (1.0 - seg_voc)
        candidates.append((score, BeatCut(start_beat=int(s0), end_beat=int(c_end), reason=reason)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[BeatCut] = []
    for _, cut in candidates:
        if any(not (cut.end_beat <= prev.start_beat or cut.start_beat >= prev.end_beat) for prev in chosen):
            continue
        chosen.append(cut)
        if len(chosen) >= max_cuts:
            break

    chosen.sort(key=lambda c: c.start_beat)
    return tuple(chosen)


def _choose_loop_mode(
    role: LoopRole,
    creativity: CreativityLevel,
    perc_mean: float,
    voc_mean: float,
    low_db_mean: float,
    transition_beats: int,
) -> LoopMode:
    if role == "loop_in":
        if creativity == "subtle":
            return "repeat"
        if creativity == "festival":
            if perc_mean >= 0.52 and transition_beats >= 16:
                return "roll_halving"
            if low_db_mean >= -9.5:
                return "ramp_hpf"
            return "repeat"
        if low_db_mean >= -9.0 and transition_beats >= 16:
            return "ramp_hpf"
        return "repeat"

    if creativity == "subtle":
        return "ramp_hpf" if (low_db_mean >= -8.0 and transition_beats >= 16) else "repeat"
    if creativity == "festival":
        if perc_mean >= 0.42 and transition_beats >= 8:
            return "roll_halving"
        if voc_mean >= 0.14:
            return "echo_fade"
        return "ramp_hpf"
    # club
    if low_db_mean >= -9.5 or perc_mean < 0.45:
        return "ramp_hpf"
    if perc_mean >= 0.55 and transition_beats >= 16:
        return "roll_halving"
    if voc_mean >= 0.14:
        return "echo_fade"
    return "repeat"


def find_best_loop_out(
    track: TrackAnalysis,
    cue_out: int,
    transition_beats: int,
    *,
    creativity: CreativityLevel = "club",
) -> LoopSpec | None:
    """Encontra o melhor groove instrumental (4, 8 ou 16 batidas) perto da saída com bordas livres de vocal."""
    start_tr = max(0, cue_out - transition_beats)
    bpb = max(1, track.grid.beats_per_bar)
    # 1. Prefere candidatos de loop instrumental pré-analisados próximos à zona de saída
    best_cand = None
    best_score = -1e9
    for lc in track.loop_candidates:
        if lc.kind != "instrumental_groove":
            continue
        if lc.start_beat + lc.length_beats > cue_out:
            continue
        if lc.vocal_mean >= 0.32:
            continue
        vbc = vocal_boundary_cleanliness(track.profile, lc.start_beat, lc.length_beats)
        if vbc < 0.35:
            continue
        dist = abs(lc.start_beat - start_tr)
        prox = max(0.0, 1.0 - dist / max(32.0, float(len(track.profile)) * 0.5))
        vbc_bonus = 0.25 * vbc if vbc >= 0.55 else -0.30 * (0.55 - vbc)
        sc = lc.score + 0.25 * prox - 0.35 * lc.vocal_mean + vbc_bonus
        # Groove de verdade = bateria tocando (Apple); loop sem bateria soa como pad travado
        drum_m = track.instrument_mean("drum", lc.start_beat, lc.start_beat + lc.length_beats)
        if drum_m is not None:
            sc += 0.20 * drum_m
        if sc > best_score:
            best_score = sc
            best_cand = lc

    if best_cand is not None:
        win = track.profile.slice_beats(best_cand.start_beat, best_cand.start_beat + best_cand.length_beats)
        perc_m = float(np.mean(win.percussive_ratio))
        low_m = float(np.mean(win.low_db))
        mode = _choose_loop_mode("loop_out", creativity, perc_m, best_cand.vocal_mean, low_m, transition_beats)
        reps = max(2, int(np.ceil(transition_beats / max(1, best_cand.length_beats))))
        return LoopSpec(
            at_beat=float(best_cand.start_beat),
            length_beats=float(best_cand.length_beats),
            repeats=reps,
            mode=mode,
            role="loop_out",
        )

    # 2. Fallback determinístico: varre compassos de 4/8 batidas antes de cue_out por limpeza vocal nas bordas
    n = len(track.profile)
    loop_len = bpb * 2 if transition_beats >= bpb * 4 else bpb
    lo_search = max(track.grid.downbeat_phase, start_tr - bpb * 4)
    hi_search = max(lo_search, min(cue_out - loop_len, n - loop_len))
    best_b: int | None = None
    best_v = 1e9
    for b in range(track.grid.snap_to_bar(lo_search, "ceil"), hi_search + 1, bpb):
        v = float(np.mean(track.profile.vocal_activity[b : b + loop_len]))
        p = float(np.mean(track.profile.percussive_ratio[b : b + loop_len]))
        vbc = vocal_boundary_cleanliness(track.profile, b, loop_len)
        cost = v - 0.25 * p - (0.45 * vbc if vbc >= 0.55 else 0.15 * vbc)
        drum_m = track.instrument_mean("drum", b, b + loop_len)
        if drum_m is not None:
            cost -= 0.20 * drum_m
        if cost < best_v:
            best_v = cost
            best_b = b
    if best_b is None:
        return None
    win = track.profile.slice_beats(best_b, best_b + loop_len)
    mode = _choose_loop_mode(
        "loop_out",
        creativity,
        float(np.mean(win.percussive_ratio)),
        float(np.mean(win.vocal_activity)),
        float(np.mean(win.low_db)),
        transition_beats,
    )
    reps = max(2, int(np.ceil(transition_beats / max(1, loop_len))))
    return LoopSpec(at_beat=float(best_b), length_beats=float(loop_len), repeats=reps, mode=mode, role="loop_out")


def find_best_loop_in(
    track: TrackAnalysis,
    cue_in: int,
    transition_beats: int,
    *,
    creativity: CreativityLevel = "club",
) -> LoopSpec | None:
    """Encontra um groove limpo na entrada da faixa B para Active Loop-In Tease (4 ou 8 batidas × 2)."""
    bpb = max(1, track.grid.beats_per_bar)
    if transition_beats < bpb * 3:
        return None
    n = len(track.profile)
    loop_len = bpb
    if transition_beats >= bpb * 8 and cue_in + bpb * 2 <= n:
        if vocal_boundary_cleanliness(track.profile, cue_in, bpb * 2) >= 0.55:
            loop_len = bpb * 2
    end_b = min(n, cue_in + loop_len)
    if end_b - cue_in < loop_len:
        return None

    e_win = float(np.mean(track.profile.energy_normalized()[cue_in:end_b]))
    perc_win = float(np.mean(track.profile.percussive_ratio[cue_in:end_b]))
    voc_win = float(np.mean(track.profile.vocal_activity[cue_in:end_b]))
    low_win = float(np.mean(track.profile.low_db[cue_in:end_b]))
    vbc = vocal_boundary_cleanliness(track.profile, cue_in, loop_len)

    clean_cand_near = any(
        abs(lc.start_beat - cue_in) <= bpb
        and lc.kind in ("instrumental_groove", "buildup_groove")
        and lc.vocal_mean < 0.35
        and vocal_boundary_cleanliness(track.profile, lc.start_beat, lc.length_beats) >= 0.55
        for lc in track.loop_candidates
    )

    if not ((e_win >= 0.10 and perc_win >= 0.18 and vbc >= 0.45) or clean_cand_near):
        return None
    # Sem bateria na entrada de B não há groove para "provocar" com o loop (só com dados Apple)
    drum_win = track.instrument_mean("drum", cue_in, end_b)
    if drum_win is not None and drum_win < 0.20:
        return None

    mode = _choose_loop_mode("loop_in", creativity, perc_win, voc_win, low_win, transition_beats)
    reps = 3 if (creativity == "festival" and transition_beats >= 24 and loop_len * 3 <= transition_beats - 4) else 2
    return LoopSpec(
        at_beat=float(cue_in),
        length_beats=float(loop_len),
        repeats=reps,
        mode=mode,
        role="loop_in",
    )

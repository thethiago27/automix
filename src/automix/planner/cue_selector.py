"""Seleção inteligente de trechos, pares (Cue-Out de A, Cue-In de B), cortes internos e loops DJ."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain import BeatCut, CreativityLevel, LoopSpec, MixMode, TrackAnalysis, tonnetz_distance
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
    mix_mode: MixMode = "club",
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

    # Quick-mix / Festival: viradas mais ágeis e dinâmicas (8 ou 16 batidas)
    if mix_mode in ("quick_mix", "festival"):
        if bpm_diff > 0.10 or camelot_score < 0.55:
            target = 8
        elif bpm_diff <= 0.05 and camelot_score >= 0.85 and max_beats >= 16:
            target = 16
        else:
            target = 8
        return min(target, max_beats)

    # Mudança brusca de BPM ou choque harmônico -> transição curta e decisiva (8 batidas)
    if bpm_diff > 0.12 or camelot_score < 0.50:
        target = 8
    # Música eletrônica com batida forte e boa harmonia -> mix longo de frase completa (32 ou 16 batidas)
    elif bpm_diff <= 0.05 and camelot_score >= 0.85 and perc_avg >= 0.42 and max_beats >= 32:
        target = 32 if mix_mode == "full" else 16
    else:
        target = 16

    return min(target, max_beats)


def _smart_excerpt_candidates(
    track: TrackAnalysis,
    n_beats: int,
    mix_mode: MixMode,
    min_cue_in: int = 0,
) -> tuple[list[int], list[int]]:
    """Enriquece os candidatos de Cue-In e Cue-Out de acordo com o modo de seleção de trechos."""
    n = len(track.profile)
    bpb = max(1, track.grid.beats_per_bar)
    in_cands = [c for c in track.cue_in_candidates if 0 <= c <= max(0, n - n_beats - 4)]
    out_cands = [c for c in track.cue_out_candidates if min_cue_in + n_beats + 4 <= c <= n]

    # Em faixas curtas (< 80 batidas, ex.: demos e testes), preserva candidatos originais sem cortar demais
    if mix_mode == "full" or n < 80:
        return in_cands, out_cands

    hl_in: list[int] = []
    hl_out: list[int] = []

    if mix_mode in ("quick_mix", "festival"):
        # Prioriza os melhores trechos detectados (buildup + drop principal / clímax)
        for hl in track.highlights:
            c_in = track.grid.snap_to_bar(max(0, hl.start_beat))
            # Em quick_mix/festival queremos 1 frase completa + transição (~40 a 72 batidas no total)
            target_len = 48 if mix_mode == "festival" else 64
            c_out = track.grid.snap_to_bar(min(n - bpb, max(hl.end_beat, c_in + target_len)), "floor")
            if c_in <= n - n_beats - 4:
                hl_in.append(c_in)
            if c_out >= max(min_cue_in + n_beats + 8, c_in + n_beats + 16) and c_out <= n:
                hl_out.append(c_out)

        if track.drop is not None:
            d_bar = track.grid.snap_to_bar(track.drop)
            # Entra 8-16 batidas antes do drop (buildup) e sai 32-48 batidas depois
            pre = bpb * (2 if mix_mode == "festival" else 4)
            post = bpb * (8 if mix_mode == "festival" else 12)
            c_in = max(track.grid.downbeat_phase, d_bar - pre)
            c_out = min(n, track.grid.snap_to_bar(min(n, d_bar + post), "floor"))
            if c_in <= n - n_beats - 4:
                hl_in.append(c_in)
            if c_out >= max(min_cue_in + n_beats + 8, c_in + n_beats + 16):
                hl_out.append(c_out)
    elif mix_mode == "club":
        # Modo Club: pula intros muito vazios e encerra após o pico/outro rítmico (~55% a 85% da faixa)
        for sec in track.sections:
            if sec.label in ("verse", "buildup") and sec.start_beat <= int(n * 0.35):
                c_in = track.grid.snap_to_bar(sec.start_beat)
                if c_in <= n - n_beats - 4:
                    hl_in.append(c_in)
            if sec.label in ("outro", "breakdown") and sec.start_beat >= int(n * 0.55):
                c_out = track.grid.snap_to_bar(min(n, sec.start_beat + n_beats), "floor")
                if c_out >= min_cue_in + n_beats + 16:
                    hl_out.append(c_out)

    merged_in = list(dict.fromkeys(hl_in + in_cands))
    merged_out = list(dict.fromkeys(hl_out + out_cands))
    return merged_in, merged_out


def select_cue_pair(
    a: TrackAnalysis,
    b: TrackAnalysis,
    camelot_score: float,
    min_cue_in_a: int = 0,
    requested_beats: int | None = None,
    mix_mode: MixMode = "club",
) -> CuePairDecision:
    """Avalia pares candidatos `(cue_out_a, cue_in_b)` por choque vocal, Tonnetz, energia e modo de seleção."""
    n_beats = choose_transition_length(a, b, camelot_score, requested_beats=requested_beats, mix_mode=mix_mode)

    na = len(a.profile)
    nb = len(b.profile)
    min_out_a = min(na, max(min_cue_in_a + n_beats + 4, n_beats))

    _, out_cands = _smart_excerpt_candidates(a, n_beats, mix_mode=mix_mode, min_cue_in=min_cue_in_a)
    out_cands = [c for c in out_cands if min_out_a <= c <= na]
    if not out_cands:
        out_cands = [max(min_out_a, a.grid.snap_to_bar(na - a.grid.beats_per_bar, "floor"))]

    in_cands, _ = _smart_excerpt_candidates(b, n_beats, mix_mode=mix_mode, min_cue_in=0)
    in_cands = [c for c in in_cands if 0 <= c <= max(0, nb - n_beats - 4)]
    if not in_cands:
        in_cands = [min(b.grid.downbeat_phase, max(0, nb - n_beats))]

    best: CuePairDecision | None = None
    ea_full = a.profile.energy_normalized()
    eb_full = b.profile.energy_normalized()

    # Alvo de duração solo da faixa A dependendo do mix_mode (apenas para faixas longas)
    target_span_a: float | None = None
    if na >= 80:
        if mix_mode == "festival":
            target_span_a = 56.0
        elif mix_mode == "quick_mix":
            target_span_a = 72.0
        elif mix_mode == "club":
            target_span_a = max(80.0, na * 0.68)

    for idx_a, cue_out in enumerate(out_cands):
        pa = a.profile.slice_beats(cue_out - n_beats, cue_out)
        ea_win = float(np.mean(ea_full[max(0, cue_out - n_beats) : cue_out]))

        pacing_bonus = 0.0
        if target_span_a is not None:
            span = float(cue_out - min_cue_in_a)
            pacing_bonus = 0.14 * max(0.0, 1.0 - abs(span - target_span_a) / max(32.0, target_span_a))

        for idx_b, cue_in in enumerate(in_cands):
            pb = b.profile.slice_beats(cue_in, cue_in + n_beats)
            eb_win = float(np.mean(eb_full[cue_in : min(nb, cue_in + n_beats)]))

            # Choque vocal simultâneo na janela (queremos próximo de 0)
            voc_ov = float(np.mean(pa.vocal_activity * pb.vocal_activity))
            # Dissonância harmônica local Tonnetz
            td = float(np.mean(tonnetz_distance(pa.chroma, pb.chroma)))
            # Salto de energia entre o fim da A e o início da B
            e_jump = eb_win - ea_win

            # Bônus estrutural (os primeiros candidatos já vêm ranqueados por seção/highlight)
            prior_bonus = 0.08 * (1.0 - idx_a / max(1, len(out_cands))) + 0.08 * (1.0 - idx_b / max(1, len(in_cands)))

            # Em modos rápidos/festival, entrar perto de um highlight/drop ganha bônus energético
            energy_bonus = 0.08 * eb_win if mix_mode in ("quick_mix", "festival") else 0.0

            score = (
                1.0
                - 0.45 * voc_ov
                - 0.30 * td
                - 0.20 * min(1.0, abs(e_jump))
                + prior_bonus
                + pacing_bonus
                + energy_bonus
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


def find_best_loop_out(
    track: TrackAnalysis,
    cue_out: int,
    transition_beats: int,
) -> LoopSpec | None:
    """Encontra o melhor groove instrumental (4 ou 8 batidas) perto da saída da faixa para Loop-Out na virada."""
    start_tr = max(0, cue_out - transition_beats)
    bpb = max(1, track.grid.beats_per_bar)
    # 1. Prefere candidatos de loop instrumental pré-analisados próximos à zona de saída
    best_cand = None
    best_score = -1.0
    for lc in track.loop_candidates:
        if lc.kind != "instrumental_groove":
            continue
        if lc.start_beat + lc.length_beats > cue_out:
            continue
        # Proximidade ao início da transição dá bônus (mais natural!)
        dist = abs(lc.start_beat - start_tr)
        prox = max(0.0, 1.0 - dist / max(32.0, float(len(track.profile)) * 0.5))
        sc = lc.score + 0.25 * prox - 0.35 * lc.vocal_mean
        if sc > best_score and lc.vocal_mean < 0.32:
            best_score = sc
            best_cand = lc

    if best_cand is not None:
        reps = max(2, int(np.ceil(transition_beats / max(1, best_cand.length_beats))))
        return LoopSpec(
            at_beat=float(best_cand.start_beat),
            length_beats=float(best_cand.length_beats),
            repeats=reps,
            mode="repeat",
            role="loop_out",
        )

    # 2. Fallback determinístico: varre compassos de 4 batidas antes de cue_out pelo menor nível vocal
    n = len(track.profile)
    loop_len = bpb * 2 if transition_beats >= bpb * 4 else bpb
    lo_search = max(track.grid.downbeat_phase, start_tr - bpb * 4)
    hi_search = max(lo_search, min(cue_out - loop_len, n - loop_len))
    best_b: int | None = None
    best_v = 1e9
    for b in range(track.grid.snap_to_bar(lo_search, "ceil"), hi_search + 1, bpb):
        v = float(np.mean(track.profile.vocal_activity[b : b + loop_len]))
        p = float(np.mean(track.profile.percussive_ratio[b : b + loop_len]))
        cost = v - 0.25 * p
        if cost < best_v:
            best_v = cost
            best_b = b
    if best_b is None:
        return None
    reps = max(2, int(np.ceil(transition_beats / max(1, loop_len))))
    return LoopSpec(at_beat=float(best_b), length_beats=float(loop_len), repeats=reps, mode="repeat", role="loop_out")


def find_best_loop_in(
    track: TrackAnalysis,
    cue_in: int,
    transition_beats: int,
) -> LoopSpec | None:
    """Encontra um groove limpo na entrada da faixa B para Loop-In Teaser (4 batidas × 2)."""
    bpb = max(1, track.grid.beats_per_bar)
    if transition_beats < bpb * 3:
        return None
    loop_len = bpb
    end_b = min(len(track.profile), cue_in + loop_len)
    if end_b - cue_in < loop_len:
        return None
    e_win = float(np.mean(track.profile.energy_normalized()[cue_in:end_b]))
    perc_win = float(np.mean(track.profile.percussive_ratio[cue_in:end_b]))
    if e_win < 0.18 or perc_win < 0.30:
        return None
    return LoopSpec(
        at_beat=float(cue_in),
        length_beats=float(loop_len),
        repeats=2,
        mode="repeat",
        role="loop_in",
    )

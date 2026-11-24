"""Análise estrutural pura (sem I/O): Matriz de Auto-Similaridade (SSM), Novidade de Foote
(Checkerboard Kernel), detecção de drops/risers/impactos e ranqueamento de Cue-In / Cue-Out.

Segue o princípio do `reelbeat`: todas as funções operam exclusivamente sobre vetores por batida,
permitindo testes unitários determinísticos em milissegundos.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..domain import BeatGrid, BeatSpectralProfile, HighlightSegment, LoopCandidate, Section, SectionLabel


def self_similarity_matrix(features: np.ndarray) -> np.ndarray:
    """Calcula a Matriz de Auto-Similaridade (SSM) por cosseno a partir de `features` (N, D)."""
    x = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    xn = x / norms
    ssm = xn @ xn.T
    return np.clip(ssm, -1.0, 1.0)


def checkerboard_kernel(half_width: int) -> np.ndarray:
    """Constrói o kernel xadrez Gaussiano de Foote (2L+1) x (2L+1)."""
    w = max(2, int(half_width))
    ax = np.arange(-w, w + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    board = np.sign(xx) * np.sign(yy)
    sigma = max(1.0, w / 2.0)
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel = board * gauss
    norm = np.sum(np.abs(kernel))
    return kernel / norm if norm > 0 else kernel


def foote_novelty(ssm: np.ndarray, half_width: int = 8) -> np.ndarray:
    """Convoluciona o kernel xadrez de Foote ao longo da diagonal principal da SSM.

    Picos da curva resultante correspondem a fronteiras estruturais entre seções musicais.
    """
    n = ssm.shape[0]
    if n < 4:
        return np.zeros(n, dtype=np.float64)
    w = min(half_width, max(2, n // 4))
    kernel = checkerboard_kernel(w)
    padded = np.pad(ssm, w, mode="edge")
    nov = np.zeros(n, dtype=np.float64)
    span = 2 * w + 1
    for i in range(n):
        patch = padded[i : i + span, i : i + span]
        nov[i] = float(np.sum(patch * kernel))
    nov = np.maximum(0.0, nov)
    m = float(np.max(nov))
    return nov / m if m > 1e-8 else nov


# --- Drops ---
# Yadati, Larson, Liem & Hanjalic (ISMIR 2014): o drop vem depois de um trecho de tensão (buildup) e traz de
# volta o grave cheio; o anotador deles pulava 30 s depois de cada drop por ser improvável outro tão perto, e
# o conjunto de EDM tinha 1,9 drop por faixa. Antes bastava uma subida de 12% no RMS (ou +4 dB no grave): em
# 27 faixas reais saíam 5 drops por faixa (mediana), até 11. Agora o drop exige as três coisas abaixo, mais
# a separação mínima e o piso relativo de `detect_all_drops`. Calibração e números em
# docs/research/2026-11-23-drops-voz-bpm-regra-da-rede.md.
DROP_WINDOW_BEATS = 8
# 1. Trecho calmo nas 8 batidas anteriores: RMS abaixo de 0,75 × p85 da faixa OU grave abaixo de 0,5 × p90
#    (breakdown, ou buildup em que o grave sai e a caixa sobe).
DROP_CALM_RMS = 0.75
DROP_CALM_LOW = 0.50
# 2. As 8 batidas seguintes chegam ao topo da faixa: RMS >= 0,85 × p85 E grave >= 0,6 × p90.
DROP_TOP_RMS = 0.85
DROP_TOP_LOW = 0.60
# 3. Salto de verdade: RMS × 1,25 OU grave +6 dB (4 batidas antes × 4 depois).
DROP_MIN_RMS_JUMP = 1.25
DROP_MIN_LOW_JUMP_DB = 6.0
DROP_MIN_SCORE = 1.20
DROP_MIN_SEPARATION = 32  # batidas entre dois drops
DROP_RELATIVE_FLOOR = 0.60  # nota mínima em relação ao drop mais forte da faixa


def _score_drop_candidates(
    profile: BeatSpectralProfile,
    grid: BeatGrid | None = None,
) -> np.ndarray:
    """Pontua cada batida como candidata a `drop`: trecho calmo antes, topo da faixa depois e salto real."""
    n = len(profile)
    scores = np.zeros(n, dtype=np.float64)
    if n < 24:
        return scores

    w = DROP_WINDOW_BEATS
    rms = profile.rms.astype(np.float64)
    low_lin = 10.0 ** (np.clip(profile.low_db, -80.0, 0.0) / 20.0)
    p85_rms = float(np.percentile(rms, 85)) + 1e-8
    p90_low = float(np.percentile(low_lin, 90)) + 1e-8
    bpb = max(1, grid.beats_per_bar) if grid is not None else 4
    phase = grid.downbeat_phase if grid is not None else 0

    for b in range(w, n - w):
        prev_rms = float(np.mean(rms[b - w : b])) + 1e-8
        post_rms = float(np.mean(rms[b : b + w]))
        rms_ratio = post_rms / prev_rms

        prev_low = float(np.mean(low_lin[b - w : b])) + 1e-8
        post_low = float(np.mean(low_lin[b : b + w]))
        low_ratio = post_low / prev_low

        imm_prev_low = float(np.mean(low_lin[b - 4 : b])) + 1e-8
        imm_post_low = float(np.mean(low_lin[b : b + 4]))
        sharp_low_ratio = imm_post_low / imm_prev_low
        low_db_jump = float(np.mean(profile.low_db[b : b + 4])) - float(np.mean(profile.low_db[b - 4 : b]))

        calm_before = prev_rms <= DROP_CALM_RMS * p85_rms or prev_low <= DROP_CALM_LOW * p90_low
        top_after = post_rms >= DROP_TOP_RMS * p85_rms and post_low >= DROP_TOP_LOW * p90_low
        real_jump = rms_ratio >= DROP_MIN_RMS_JUMP or low_db_jump >= DROP_MIN_LOW_JUMP_DB
        if not (calm_before and top_after and real_jump):
            continue

        score = (
            0.45 * min(3.5, rms_ratio)
            + 0.35 * min(3.5, low_ratio)
            + 0.20 * min(3.5, sharp_low_ratio)
        )
        if grid is not None and (b - phase) % bpb == 0:
            score += 0.03
        if score >= DROP_MIN_SCORE:
            scores[b] = score
    return scores


def _ranked_drops(
    profile: BeatSpectralProfile,
    grid: BeatGrid | None,
    min_separation: int,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Drops escolhidos (em ordem de batida) e a nota de cada batida."""
    n = len(profile)
    scores = _score_drop_candidates(profile, grid=grid)
    if n < 24:
        return (), scores
    ranked = sorted(
        (b for b in range(DROP_WINDOW_BEATS, n - DROP_WINDOW_BEATS) if scores[b] > 0.0),
        key=lambda b: (-scores[b], b),
    )
    if not ranked:
        return (), scores
    floor = DROP_RELATIVE_FLOOR * float(scores[ranked[0]])
    chosen: list[int] = []
    for b in ranked:
        if float(scores[b]) < floor:
            break
        if all(abs(b - prev) >= min_separation for prev in chosen):
            chosen.append(b)
    return tuple(sorted(chosen)), scores


def detect_all_drops(
    profile: BeatSpectralProfile,
    grid: BeatGrid | None = None,
    min_separation: int = DROP_MIN_SEPARATION,
) -> tuple[int, ...]:
    """Detecta os drops da faixa inteira: cada um a pelo menos `min_separation` batidas dos outros."""
    return _ranked_drops(profile, grid, min_separation)[0]


def strongest_drop(
    profile: BeatSpectralProfile,
    drops: Sequence[int],
    grid: BeatGrid | None = None,
) -> int | None:
    """O drop de maior nota entre `drops` (empate: o mais cedo); `None` sem drops."""
    if not drops:
        return None
    scores = _score_drop_candidates(profile, grid=grid)
    n = len(scores)
    return int(max(drops, key=lambda b: (float(scores[b]) if 0 <= b < n else 0.0, -b)))


def detect_events(
    profile: BeatSpectralProfile,
    rise: float = 1.12,
    peak_factor: float = 1.15,
    riser_brightness: float = 1.05,
    *,
    grid: BeatGrid | None = None,
    drops: Sequence[int] | None = None,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], int | None]:
    """Detecta impactos (`hits`), subidas Gestalt 4-16b (`risers`) e o `drop` principal em toda a faixa.

    O drop principal é o mais forte de `detect_all_drops(profile, grid)` (ou de `drops`, se já calculados):
    sempre um dos drops da faixa, nunca um vizinho quase duplicado dele.
    """
    n = len(profile)
    rms = profile.rms
    peak = profile.peak
    cent = profile.centroid
    flat = profile.flatness
    high_db = profile.high_db
    low_lin = 10.0 ** (np.clip(profile.low_db, -80.0, 0.0) / 20.0)

    hits: list[int] = []
    for b in range(3, n - 2):
        after = float(np.mean(rms[b : b + 2]))
        before = float(np.mean(rms[b - 3 : b]))
        if before <= 1e-8:
            continue
        med_peak = float(np.median(peak[max(0, b - 16) : b + 16]))
        strong = peak[b] >= peak_factor * med_peak
        if (after / before >= rise and strong) or peak[b] >= 1.55 * med_peak:
            hits.append(b)

    # Remove impactos muito colados (mantém o mais forte em vizinhança de 2 batidas)
    clean: list[int] = []
    for h in hits:
        if clean and h - clean[-1] <= 2:
            if peak[h] > peak[clean[-1]]:
                clean[-1] = h
        else:
            clean.append(h)

    # Subidas (risers) de 4 a 16 batidas usando tríade Gestalt (Biliousis & Dahl 2026) + corte de grave
    risers: list[tuple[int, int]] = []
    for h in clean:
        if h < 8:
            continue
        lo = max(0, h - 16)
        if lo >= 4:
            base_lo, base_hi = max(0, lo - 8), lo
        else:
            base_lo, base_hi = 0, max(1, h - 4)

        ref_cent = float(np.median(cent[base_lo:base_hi]))
        ref_flat = float(np.median(flat[base_lo:base_hi]))
        ref_high = float(np.median(high_db[base_lo:base_hi]))
        ref_peak = float(np.median(peak[base_lo:base_hi]))
        ref_low = float(np.median(low_lin[base_lo:base_hi]))

        ref_cent_4 = float(np.median(cent[max(0, h - 16) : h - 4]))
        bright_count = int(np.sum(cent[h - 4 : h] > riser_brightness * ref_cent_4)) if ref_cent_4 > 0 else 0
        pre_low = float(np.mean(low_lin[h - 4 : h]))
        post_low = float(np.mean(low_lin[h : min(n, h + 4)]))
        bass_drop = pre_low > 1e-8 and (post_low / pre_low) >= 1.35

        span_len = h - lo
        g = np.zeros(span_len, dtype=np.float64)
        for idx, t in enumerate(range(lo, h)):
            c_sc = min(1.0, max(0.0, (float(cent[t]) / max(1e-6, ref_cent) - 1.0) / 0.35)) if ref_cent > 0 else 0.0
            f_sc = max(
                min(1.0, max(0.0, (float(flat[t]) / max(1e-6, ref_flat) - 1.0) / 0.40)) if ref_flat > 0 else 0.0,
                min(1.0, max(0.0, (float(high_db[t]) - ref_high) / 6.0)),
            )
            p_sc = min(1.0, max(0.0, (float(peak[t]) / max(1e-6, ref_peak) - 1.0) / 0.35)) if ref_peak > 0 else 0.0
            l_sc = min(1.0, max(0.0, (1.0 - float(low_lin[t]) / max(1e-6, ref_low)) / 0.35)) if ref_low > 0 else 0.0
            g[idx] = 0.35 * c_sc + 0.25 * f_sc + 0.20 * p_sc + 0.20 * l_sc

        tail_gestalt = float(np.mean(g[-4:])) >= 0.20
        if not (tail_gestalt or bright_count >= 3 or bass_drop):
            continue

        start = h - 4
        for t in range(h - 5, lo - 1, -1):
            idx = t - lo
            active = (
                g[idx] >= 0.14
                or (ref_cent > 0 and float(cent[t]) > riser_brightness * ref_cent)
                or (ref_flat > 0 and float(flat[t]) > 1.15 * ref_flat)
                or (ref_peak > 0 and float(peak[t]) > 1.10 * ref_peak)
                or (ref_low > 0 and float(low_lin[t]) < 0.78 * ref_low)
            )
            if active:
                start = t
            else:
                break
        risers.append((int(start), int(h)))

    # Drop principal: o mais forte entre os drops da faixa, em QUALQUER parte dela (sem trava de 55%)
    all_drops = tuple(drops) if drops is not None else detect_all_drops(profile, grid)
    drop = strongest_drop(profile, all_drops, grid)

    return tuple(clean), tuple(risers), drop


def _pick_novelty_peaks(novelty: np.ndarray, min_distance: int = 8, threshold: float = 0.22) -> list[int]:
    n = len(novelty)
    peaks: list[int] = []
    for i in range(min_distance, n - min_distance):
        val = float(novelty[i])
        if val < threshold:
            continue
        left = novelty[max(0, i - min_distance // 2) : i]
        right = novelty[i + 1 : min(n, i + min_distance // 2 + 1)]
        if (len(left) == 0 or val >= float(np.max(left))) and (len(right) == 0 or val > float(np.max(right))):
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)
            elif val > novelty[peaks[-1]]:
                peaks[-1] = i
    return peaks


def _rbf_ssm(features: np.ndarray) -> np.ndarray:
    """SSM por núcleo Gaussiano RBF sobre vetores de dinâmica/bandas (Vande Veire & De Bie 2018)."""
    x = np.asarray(features, dtype=np.float64)
    diff = x[:, None, :] - x[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    nz = d2[d2 > 1e-12]
    sigma2 = max(0.05, float(np.median(nz))) if len(nz) else 1.0
    return np.exp(-d2 / (2.0 * sigma2))


def _opt_beat_array(arr: np.ndarray | Sequence[float] | None, n: int) -> np.ndarray | None:
    if arr is None or len(arr) != n:
        return None
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1 or not np.any(np.isfinite(a)):
        return None
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def segment_structure(
    profile: BeatSpectralProfile,
    grid: BeatGrid,
    drop_beat: int | None = None,
    drops: tuple[int, ...] | None = None,
    section_boundaries: Sequence[int] | None = None,
    pace_by_beat: np.ndarray | Sequence[float] | None = None,
    bass_activity: np.ndarray | Sequence[float] | None = None,
    drum_activity: np.ndarray | Sequence[float] | None = None,
) -> tuple[Section, ...]:
    """Segmenta a música em seções funcionais usando SSM geométrica (RMS × MFCC) e fraseamento de 4/8 compassos."""
    n = len(profile)
    if n < 8:
        e = float(np.mean(profile.energy_normalized())) if n else 0.0
        return (Section(0, max(1, n), "verse", e),)

    bpb = max(1, grid.beats_per_bar)
    e_norm = profile.energy_normalized()
    low_n = np.clip((profile.low_db + 60.0) / 60.0, 0.0, 1.0)
    mid_n = np.clip((profile.mid_db + 60.0) / 60.0, 0.0, 1.0)
    high_n = np.clip((profile.high_db + 60.0) / 60.0, 0.0, 1.0)

    rms_feats = np.stack([e_norm, low_n, mid_n, high_n], axis=1)
    ssm_rms = _rbf_ssm(rms_feats)

    mfcc_t = profile.mfcc.T
    if float(np.std(mfcc_t)) > 1e-6:
        mfcc_std = np.std(mfcc_t, axis=0, keepdims=True) + 1e-6
        mfcc_z = (mfcc_t - np.mean(mfcc_t, axis=0, keepdims=True)) / mfcc_std
        ssm_mfcc = self_similarity_matrix(np.concatenate([profile.to_feature_matrix()[:, 9:], 0.45 * mfcc_z], axis=1))
    else:
        ssm_mfcc = self_similarity_matrix(profile.to_feature_matrix())

    hw_4bar = bpb * 2 if n < 128 else bpb * 4
    hw_8bar = bpb * 4 if n < 128 else bpb * 8

    def _geom_nov(hw: int) -> np.ndarray:
        nr = foote_novelty(ssm_rms, half_width=hw)
        nm = foote_novelty(ssm_mfcc, half_width=hw)
        if float(np.max(nr)) > 1e-8 and float(np.max(nm)) > 1e-8:
            g = np.sqrt(np.maximum(0.0, nr) * np.maximum(0.0, nm))
            mg = float(np.max(g))
            return g / mg if mg > 1e-8 else g
        return nr if float(np.max(nr)) >= float(np.max(nm)) else nm

    nov_4 = _geom_nov(hw_4bar)
    nov_8 = _geom_nov(hw_8bar)
    novelty = 0.45 * nov_4 + 0.55 * nov_8
    max_nov = float(np.max(novelty))
    if max_nov > 1e-8:
        novelty = novelty / max_nov

    raw_peaks = _pick_novelty_peaks(novelty, min_distance=max(8, bpb * 2), threshold=0.22)

    # Alinhamento à frase de 4 compassos dentro de ±1 compasso, preservando inícios irregulares agudos (EDM-CUE)
    ssm_snapped: set[int] = set()
    for p in raw_peaks:
        b_bar = grid.snap_to_bar(p)
        b_phrase = grid.snap_to_phrase(p, phrase_bars=4)
        if abs(b_bar - b_phrase) <= bpb:
            is_sharp_irregular = b_bar != b_phrase and float(novelty[b_bar]) >= 0.72 and float(novelty[b_phrase]) < 0.25
            b = b_bar if is_sharp_irregular else b_phrase
        else:
            b = b_bar
        if 4 <= b <= n - 4:
            ssm_snapped.add(b)

    all_drops = drops if drops is not None else detect_all_drops(profile, grid)
    drop_anchors = set(all_drops)
    if drop_beat is not None:
        drop_anchors.add(drop_beat)
    snapped_drops: set[int] = set()
    for d in drop_anchors:
        db = grid.snap_to_bar(d)
        if 4 <= db <= n - 4:
            snapped_drops.add(db)

    min_sec = bpb * 2
    if section_boundaries:
        apple_anchors: set[int] = set()
        for sb in section_boundaries:
            ab = grid.snap_to_bar(int(sb))
            if min_sec <= ab <= n - min_sec:
                apple_anchors.add(ab)

        # Prioriza âncoras de drop e seções Apple antes de incorporar picos SSM adicionais distantes
        chosen: list[int] = []
        for b in sorted(snapped_drops):
            if min_sec <= b <= n - min_sec and all(abs(b - prev) >= min_sec for prev in chosen):
                chosen.append(b)
        for b in sorted(apple_anchors):
            if all(abs(b - prev) >= min_sec for prev in chosen):
                chosen.append(b)
        for b in sorted(ssm_snapped):
            if min_sec <= b <= n - min_sec and all(abs(b - prev) >= min_sec for prev in chosen):
                chosen.append(b)
        merged = [0, *sorted(chosen), n]
    else:
        snapped = {0, n} | ssm_snapped | snapped_drops
        bounds = sorted(snapped)
        # Funde seções muito curtas (< 2 compassos) com a vizinha
        merged = [bounds[0]]
        for b in bounds[1:-1]:
            if b - merged[-1] >= min_sec and (bounds[-1] - b) >= min_sec:
                merged.append(b)
        merged.append(bounds[-1])

    low_lin = 10.0 ** (profile.low_db / 20.0)
    low_norm = low_lin / (float(np.percentile(low_lin, 90)) + 1e-8)
    global_e = float(np.mean(e_norm))

    pace_arr = _opt_beat_array(pace_by_beat, n)
    global_pace = (
        float(np.mean(pace_arr[pace_arr > 0]))
        if (pace_arr is not None and np.any(pace_arr > 0))
        else (float(np.mean(pace_arr)) if pace_arr is not None else 0.0)
    )
    bass_arr = _opt_beat_array(bass_activity, n)
    if bass_arr is not None:
        bass_arr = np.clip(bass_arr, 0.0, 1.0)
    global_bass = float(np.mean(bass_arr)) if bass_arr is not None else 0.0

    drum_arr = _opt_beat_array(drum_activity, n)
    if drum_arr is not None:
        drum_arr = np.clip(drum_arr, 0.0, 1.0)
    global_drum = float(np.mean(drum_arr)) if drum_arr is not None else 0.0

    sections: list[Section] = []
    n_secs = len(merged) - 1
    for i in range(n_secs):
        s0, s1 = merged[i], merged[i + 1]
        seg_e = float(np.mean(e_norm[s0:s1]))
        seg_low = float(np.mean(low_norm[s0:s1]))
        seg_slope = float(e_norm[s1 - 1] - e_norm[s0]) if (s1 - s0) >= 4 else 0.0
        next_s0, next_s1 = (merged[i + 1], merged[i + 2]) if i + 1 < n_secs else (s0, s1)
        next_e = float(np.mean(e_norm[next_s0:next_s1])) if i + 1 < n_secs else seg_e
        has_drop = any(s0 <= d < s1 for d in drop_anchors)

        seg_pace = float(np.mean(pace_arr[s0:s1])) if pace_arr is not None else None
        next_pace = float(np.mean(pace_arr[next_s0:next_s1])) if (pace_arr is not None and i + 1 < n_secs) else None
        pace_slope = 0.0
        if pace_arr is not None and (s1 - s0) >= 4 and global_pace > 1e-6:
            mid_idx = (s0 + s1) // 2
            pace_slope = (float(np.mean(pace_arr[mid_idx:s1])) - float(np.mean(pace_arr[s0:mid_idx]))) / global_pace

        seg_bass = float(np.mean(bass_arr[s0:s1])) if bass_arr is not None else None
        next_bass = float(np.mean(bass_arr[next_s0:next_s1])) if (bass_arr is not None and i + 1 < n_secs) else None
        seg_drum = float(np.mean(drum_arr[s0:s1])) if drum_arr is not None else None

        no_rhythm_section = (
            seg_bass is not None and seg_drum is not None and seg_bass < 0.20 and seg_drum < 0.20
        )
        apple_drop = (
            seg_bass is not None
            and seg_drum is not None
            and seg_bass >= max(0.55, global_bass * 1.15)
            and seg_drum >= max(0.55, global_drum * 1.10)
            and seg_e >= global_e * 1.00
            and (seg_pace is None or global_pace <= 1e-6 or seg_pace >= global_pace * 0.95)
        )
        apple_buildup = i < n_secs - 1 and (
            pace_slope > 0.10
            or (
                next_bass is not None
                and seg_bass is not None
                and (next_bass - seg_bass) >= 0.30
                and seg_drum is not None
                and seg_drum >= 0.30
            )
            or (
                next_pace is not None
                and seg_pace is not None
                and global_pace > 1e-6
                and (next_pace - seg_pace) / global_pace >= 0.18
                and next_pace >= global_pace * 0.95
                and next_e >= seg_e
                and seg_e >= global_e * 0.65
            )
        )
        apple_breakdown = (
            seg_drum is not None
            and seg_drum < 0.28
            and (seg_bass is None or seg_bass < 0.30)
            and seg_e < global_e * 0.98
        ) or (
            seg_pace is not None
            and global_pace > 1e-6
            and seg_pace < global_pace * 0.78
            and seg_e < global_e * 0.92
            and (seg_drum is None or seg_drum < 0.45)
        )

        label: SectionLabel
        if i == 0 and (seg_e < global_e * 0.95 or s1 <= min(64, int(n * 0.25))):
            label = "intro"
        elif i == n_secs - 1 and (seg_e < global_e * 0.95 or (n - s0) <= min(64, int(n * 0.25))):
            label = "outro"
        elif has_drop and seg_e >= global_e * 0.90 and not (apple_buildup and seg_bass is not None and seg_bass < 0.25):
            label = "drop"
        elif (not no_rhythm_section and seg_e >= global_e * 1.08 and seg_low >= 0.72) or apple_drop:
            label = "drop"
        elif ((seg_slope > 0.12 or next_e > seg_e * 1.25) and i < n_secs - 1) or apple_buildup:
            label = "buildup"
        elif (seg_e < global_e * 0.78 and seg_low < 0.65) or apple_breakdown:
            label = "breakdown"
        else:
            label = "verse"

        sections.append(Section(start_beat=s0, end_beat=s1, label=label, energy=seg_e))

    return tuple(sections)


def find_cue_candidates(
    profile: BeatSpectralProfile,
    sections: tuple[Section, ...],
    grid: BeatGrid,
    transition_beats: int = 16,
    max_candidates: int = 5,
    phrase_boundaries: Sequence[int] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Ranqueia os melhores pontos candidatos de Cue-In (entrada) e Cue-Out (saída) em batidas.

    Critérios musicais & de engenharia de som:
    - Alinhamento a início de compasso/frase (múltiplos de 4/8/16 batidas ou `phrase_boundaries` da Apple).
    - Baixa atividade vocal na janela de entrada/saída (evita vocal clash!).
    - Presença rítmica (percussive_ratio) facilita beatmatching limpo.
    - Preferência por seções `intro`/`verse` para Cue-In e `outro`/`breakdown`/fim de `drop` para Cue-Out.
    """
    n = len(profile)
    bpb = grid.beats_per_bar
    win = min(transition_beats, max(4, n // 4))
    e_norm = profile.energy_normalized()

    # Mapeia cada batida ao rótulo de seção
    sec_label: list[str] = ["verse"] * n
    sec_starts: set[int] = set()
    for sec in sections:
        sec_starts.add(sec.start_beat)
        for b in range(sec.start_beat, min(n, sec.end_beat)):
            sec_label[b] = sec.label

    apple_phrase_set: set[int] = set()
    if phrase_boundaries:
        for pb in phrase_boundaries:
            pb_int = int(pb)
            apple_phrase_set.add(pb_int)
            snapped_pb = grid.snap_to_bar(pb_int)
            if abs(snapped_pb - pb_int) <= 1:
                apple_phrase_set.add(snapped_pb)

    # Candidatos de Cue-In: primeira metade da música, alinhados ao compasso
    in_limit = max(bpb * 2, min(n - win - bpb, int(n * 0.45)))
    in_scored: list[tuple[float, int]] = []
    for b in range(grid.downbeat_phase, max(grid.downbeat_phase + 1, in_limit), bpb):
        if b + win > n:
            break
        w_voc = float(np.mean(profile.vocal_activity[b : b + win]))
        w_perc = float(np.mean(profile.percussive_ratio[b : b + win]))
        w_e = float(np.mean(e_norm[b : b + win]))
        # Silêncio puro no começo não é bom cue-in (queremos música audível)
        if w_e < 0.06:
            continue
        is_phrase = 1.0 if ((b - grid.downbeat_phase) % (bpb * 4) == 0) else 0.0
        is_apple_phrase = 1.0 if (apple_phrase_set and b in apple_phrase_set) else 0.0
        is_sec = 1.0 if b in sec_starts else 0.0
        lbl_bonus = 0.25 if sec_label[b] == "intro" else (0.12 if sec_label[b] in ("verse", "buildup") else 0.0)
        early_bonus = 0.20 * (1.0 - b / max(1.0, float(in_limit)))
        score = (
            0.35 * (1.0 - w_voc)
            + 0.20 * w_perc
            + 0.15 * is_phrase
            + 0.18 * is_apple_phrase
            + 0.20 * is_sec
            + lbl_bonus
            + early_bonus
        )
        in_scored.append((score, b))

    in_scored.sort(key=lambda x: x[0], reverse=True)
    cue_in: list[int] = []
    for _, b in in_scored:
        if all(abs(b - prev) >= bpb * 2 for prev in cue_in):
            cue_in.append(b)
        if len(cue_in) >= max_candidates:
            break
    if not cue_in:
        cue_in = [grid.downbeat_phase]

    # Candidatos de Cue-Out: segunda metade da música, onde termina a transição
    out_start = max(win + bpb, int(n * 0.50))
    out_end = max(out_start + 1, n - bpb)
    out_scored: list[tuple[float, int]] = []
    for b in range(grid.snap_to_bar(out_start, "ceil"), min(n, out_end + 1), bpb):
        if b - win < 0:
            continue
        w_voc = float(np.mean(profile.vocal_activity[b - win : b]))
        w_perc = float(np.mean(profile.percussive_ratio[b - win : b]))
        w_e = float(np.mean(e_norm[b - win : b]))
        if w_e < 0.05:
            continue
        is_phrase = 1.0 if ((b - grid.downbeat_phase) % (bpb * 4) == 0) else 0.0
        is_apple_phrase = (
            1.0 if (apple_phrase_set and (b in apple_phrase_set or (b - win) in apple_phrase_set)) else 0.0
        )
        is_sec = 1.0 if (b in sec_starts or (b - win) in sec_starts) else 0.0
        lbl = sec_label[min(n - 1, max(0, b - 1))]
        lbl_bonus = 0.30 if lbl == "outro" else (0.18 if lbl == "breakdown" else 0.05)
        # Preferimos deixar tocar boa parte da música (~70% a 95%)
        pos_ratio = b / max(1.0, float(n))
        pos_bonus = 0.20 * (1.0 - abs(pos_ratio - 0.85) / 0.35)
        score = (
            0.35 * (1.0 - w_voc)
            + 0.15 * w_perc
            + 0.15 * is_phrase
            + 0.18 * is_apple_phrase
            + 0.20 * is_sec
            + lbl_bonus
            + max(0.0, pos_bonus)
        )
        out_scored.append((score, b))

    out_scored.sort(key=lambda x: x[0], reverse=True)
    cue_out: list[int] = []
    for _, b in out_scored:
        if all(abs(b - prev) >= bpb * 2 for prev in cue_out):
            cue_out.append(b)
        if len(cue_out) >= max_candidates:
            break
    if not cue_out:
        cue_out = [max(grid.downbeat_phase + bpb * 2, grid.snap_to_bar(n - bpb, "floor"))]

    return tuple(cue_in), tuple(cue_out)


def strong_weak_beat_alignment_score(
    profile_a: BeatSpectralProfile,
    profile_b: BeatSpectralProfile,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
) -> float:
    """Correlação cruzada [0, 1] de potência grave+média (<1500 Hz) entre batidas (Ishizaki 2009)."""
    if n_beats <= 0 or len(profile_a) == 0 or len(profile_b) == 0:
        return 0.0
    pa = profile_a.slice_beats(cue_out_a - n_beats, cue_out_a)
    pb = profile_b.slice_beats(cue_in_b, cue_in_b + n_beats)

    pow_a = (
        10.0 ** (np.clip(pa.low_db, -80.0, 0.0) / 20.0)
        + 0.5 * 10.0 ** (np.clip(pa.mid_db, -80.0, 0.0) / 20.0)
    ) ** 2
    pow_b = (
        10.0 ** (np.clip(pb.low_db, -80.0, 0.0) / 20.0)
        + 0.5 * 10.0 ** (np.clip(pb.mid_db, -80.0, 0.0) / 20.0)
    ) ** 2

    da = pow_a.astype(np.float64) - float(np.mean(pow_a))
    db = pow_b.astype(np.float64) - float(np.mean(pow_b))
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na <= 1e-8 and nb <= 1e-8:
        return 1.0
    if na <= 1e-8 or nb <= 1e-8:
        return 0.5
    r = float(np.dot(da, db) / (na * nb))
    return float(np.clip(0.5 * (r + 1.0), 0.0, 1.0))


def vocal_boundary_cleanliness(
    profile: BeatSpectralProfile,
    start_beat: int,
    length_beats: int,
) -> float:
    """Avalia quão livres de vocal e saltos bruscos estão as bordas `[start_beat, start_beat + length_beats - 1]`."""
    n = len(profile)
    end_beat = start_beat + length_beats - 1
    if n == 0 or length_beats <= 0 or start_beat < 0 or end_beat >= n:
        return 0.0

    v = np.clip(profile.vocal_activity.astype(np.float64), 0.0, 1.0)
    v_start = float(v[start_beat])
    v_end = float(v[end_beat])
    max_voc = max(v_start, v_end)
    edge_voc = 0.5 * (v_start + v_end)

    seam_grad = abs(v_end - v_start)
    prev_grad = abs(v_start - float(v[start_beat - 1])) if start_beat > 0 else 0.0
    next_grad = abs(float(v[end_beat + 1]) - v_end) if end_beat + 1 < n else 0.0
    edge_grad = max(seam_grad, prev_grad, next_grad)

    penalty = 0.70 * min(1.0, max_voc * 1.25) + 0.20 * edge_voc + 0.15 * min(1.0, edge_grad)
    return float(np.clip(1.0 - penalty, 0.0, 1.0))


def _structural_repetition_fitness(
    sim: np.ndarray,
    start_beat: int,
    length_beats: int,
    bar_positions: list[int],
    tau: float = 0.72,
) -> float:
    """Fitness estrutural de loopabilidade φ(α) = 2σ̄γ̄ / (σ̄ + γ̄) (Müller, Jiang & Grosche 2013)."""
    n = sim.shape[0]
    if length_beats <= 0 or n <= length_beats:
        return 0.0
    diag_matches: list[tuple[float, int]] = []
    for j in bar_positions:
        if j + length_beats > n:
            continue
        if not (j + length_beats <= start_beat or j >= start_beat + length_beats):
            continue
        diag_sim = float(np.mean(sim[start_beat + np.arange(length_beats), j + np.arange(length_beats)]))
        if diag_sim >= tau:
            diag_matches.append((diag_sim, j))
    if not diag_matches:
        return 0.0

    diag_matches.sort(key=lambda item: item[0], reverse=True)
    chosen_sims: list[float] = []
    occupied: list[int] = []
    for s_val, j in diag_matches:
        if any(not (j + length_beats <= p or j >= p + length_beats) for p in occupied):
            continue
        occupied.append(j)
        chosen_sims.append(s_val)

    if not chosen_sims:
        return 0.0
    sigma_bar = float(np.mean(chosen_sims))
    gamma_bar = min(1.0, float(len(chosen_sims) * length_beats) / float(max(1, n - length_beats)))
    denom = sigma_bar + gamma_bar
    return (2.0 * sigma_bar * gamma_bar / denom) if denom > 1e-9 else 0.0


def find_loop_candidates(
    profile: BeatSpectralProfile,
    sections: tuple[Section, ...],
    grid: BeatGrid,
    max_candidates: int = 12,
) -> tuple[LoopCandidate, ...]:
    """Identifica os melhores trechos em potências de 2 (4, 8, 16, 32 batidas) para loops DJ.

    Inclui fitness de repetição estrutural φ(α) (Müller et al. 2013), guarda de fronteira vocal
    para não fatiar sílabas/palavras nas bordas, e cotas por categoria (`instrumental_groove`,
    `buildup_groove`, `vocal_hook`).
    """
    n = len(profile)
    bpb = max(1, grid.beats_per_bar)
    if n < bpb:
        return ()

    e_norm = profile.energy_normalized()
    chroma = profile.chroma.astype(np.float64)
    c_norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma_n = chroma / c_norms
    s_chroma = np.clip(chroma_n.T @ chroma_n, 0.0, 1.0)

    mfcc = profile.mfcc.astype(np.float64)
    if float(np.std(mfcc)) > 1e-6:
        mfcc_std = np.std(mfcc, axis=1, keepdims=True) + 1e-6
        mfcc_z = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / mfcc_std
        mfcc_n = mfcc_z / (np.linalg.norm(mfcc_z, axis=0, keepdims=True) + 1e-8)
        s_mfcc = np.clip(0.5 * (mfcc_n.T @ mfcc_n + 1.0), 0.0, 1.0)
        sim = 0.60 * s_chroma + 0.40 * s_mfcc
    else:
        sim = s_chroma

    sec_label: list[str] = ["verse"] * n
    for sec in sections:
        for b in range(sec.start_beat, min(n, sec.end_beat)):
            sec_label[b] = sec.label

    lengths = [L for L in (bpb, bpb * 2, bpb * 4, bpb * 8) if L <= n]
    if not lengths:
        lengths = [bpb]
    bar_positions = list(range(grid.downbeat_phase, n, bpb))

    scored: list[LoopCandidate] = []
    for length in lengths:
        for b in range(grid.downbeat_phase, n - length + 1, bpb):
            # Guarda de fronteira vocal: rejeita loops que cortam vocal ativo (> 0.35) nas bordas
            if float(profile.vocal_activity[b]) > 0.35 or float(profile.vocal_activity[b + length - 1]) > 0.35:
                continue

            e_win = e_norm[b : b + length]
            mean_e = float(np.mean(e_win))
            if mean_e < 0.14:
                continue

            voc_mean = float(np.mean(profile.vocal_activity[b : b + length]))
            perc_mean = float(np.mean(profile.percussive_ratio[b : b + length]))
            rms_std = float(np.std(e_win))

            # Continuidade de costura + limpeza vocal de borda
            e_seam = 1.0 - min(1.0, abs(float(e_win[-1]) - float(e_win[0])) * 1.8)
            c_seam = float(np.clip(np.dot(chroma_n[:, b + length - 1], chroma_n[:, b]), 0.0, 1.0))
            steadiness = float(np.clip(1.0 - rms_std * 2.2, 0.0, 1.0))
            vbc = vocal_boundary_cleanliness(profile, b, length)
            seam_quality = 0.35 * e_seam + 0.25 * c_seam + 0.20 * steadiness + 0.20 * vbc

            phi = _structural_repetition_fitness(sim, b, length, bar_positions)
            lbl = sec_label[b]
            len_bonus = (
                0.06 if length == bpb * 2 else (0.04 if length == bpb * 4 else (0.02 if length == bpb * 8 else 0.0))
            )

            if lbl == "buildup":
                kind = "buildup_groove"
                score = 0.34 * mean_e + 0.24 * perc_mean + 0.24 * seam_quality + 0.18 * phi + len_bonus
            elif voc_mean >= 0.25 and mean_e >= 0.35:
                kind = "vocal_hook"
                score = 0.32 * voc_mean + 0.26 * mean_e + 0.24 * seam_quality + 0.18 * phi + len_bonus
            else:
                kind = "instrumental_groove"
                lbl_bonus = 0.12 if lbl in ("outro", "intro") else (0.08 if lbl == "drop" else 0.0)
                score = (
                    0.32 * (1.0 - voc_mean)
                    + 0.22 * perc_mean
                    + 0.22 * seam_quality
                    + 0.08 * min(1.0, mean_e * 1.2)
                    + 0.16 * phi
                    + lbl_bonus
                    + len_bonus
                )

            scored.append(LoopCandidate(
                start_beat=int(b),
                length_beats=int(length),
                kind=kind,  # type: ignore[arg-type]
                score=float(np.clip(score, 0.0, 1.2)),
                vocal_mean=voc_mean,
                energy=mean_e,
            ))

    scored.sort(key=lambda c: c.score, reverse=True)

    def _conflicts(cand: LoopCandidate, prev: LoopCandidate) -> bool:
        if cand.kind != prev.kind:
            return False
        c_end = cand.start_beat + cand.length_beats
        p_end = prev.start_beat + prev.length_beats
        inter = max(0, min(c_end, p_end) - max(cand.start_beat, prev.start_beat))
        if cand.length_beats == prev.length_beats:
            return abs(cand.start_beat - prev.start_beat) < bpb or inter > (
                prev.length_beats // 2 if prev.length_beats >= bpb * 8 else 0
            )
        return cand.start_beat == prev.start_beat or (inter / max(cand.length_beats, prev.length_beats)) > 0.75

    # Cotas por categoria para evitar que grooves instrumentais expulsem vocal_hook / buildup_groove
    kinds_order = ("instrumental_groove", "buildup_groove", "vocal_hook")
    by_kind: dict[str, list[LoopCandidate]] = {k: [c for c in scored if c.kind == k] for k in kinds_order}
    present_kinds = [k for k in kinds_order if by_kind[k]]

    chosen: list[LoopCandidate] = []
    if present_kinds and max_candidates > 0:
        quota = max(1, max_candidates // max(3, len(present_kinds) + 1))
        kind_counts = {k: 0 for k in present_kinds}
        for _ in range(quota):
            for k in present_kinds:
                if len(chosen) >= max_candidates:
                    break
                for cand in by_kind[k]:
                    if cand in chosen:
                        continue
                    if not any(_conflicts(cand, prev) for prev in chosen):
                        chosen.append(cand)
                        kind_counts[k] += 1
                        break

    for cand in scored:
        if len(chosen) >= max_candidates:
            break
        if cand in chosen or any(_conflicts(cand, prev) for prev in chosen):
            continue
        chosen.append(cand)

    chosen.sort(key=lambda c: c.score, reverse=True)
    return tuple(chosen)


def find_highlights(
    profile: BeatSpectralProfile,
    sections: tuple[Section, ...],
    grid: BeatGrid,
    drop_beat: int | None = None,
    max_highlights: int = 4,
    drops: tuple[int, ...] | None = None,
) -> tuple[HighlightSegment, ...]:
    """Encontra os trechos mais empolgantes (highlights / Hot Cues) da música para seleção inteligente."""
    n = len(profile)
    bpb = max(1, grid.beats_per_bar)
    if n < bpb * 4:
        return ()

    e_norm = profile.energy_normalized()
    low_lin = 10.0 ** (profile.low_db / 20.0)
    low_norm = low_lin / (float(np.percentile(low_lin, 95)) + 1e-8)

    candidates: list[HighlightSegment] = []

    # 1. Highlight principal ancorado nos drops detectados (buildup + 32-48 batidas de drop)
    drop_list = list(drops) if drops else ([drop_beat] if drop_beat is not None else [])
    if drop_beat is not None and drop_beat not in drop_list:
        drop_list.insert(0, drop_beat)
    for d_idx in drop_list:
        d_bar = grid.snap_to_bar(d_idx)
        pre = min(d_bar, bpb * 2)
        h_start = max(grid.downbeat_phase, d_bar - pre)
        h_end = min(n, grid.snap_to_bar(min(n, d_bar + bpb * 10), "floor"))
        if h_end - h_start >= bpb * 4:
            seg_e = float(np.mean(e_norm[h_start:h_end]))
            seg_l = float(np.mean(low_norm[d_bar : min(n, d_bar + bpb * 4)]))
            candidates.append(HighlightSegment(
                start_beat=int(h_start),
                end_beat=int(h_end),
                label="buildup_to_drop",
                score=float(np.clip(0.55 * seg_e + 0.35 * min(1.0, seg_l) + 0.20, 0.0, 1.2)),
                energy=seg_e,
            ))

    # 2. Seções de drop / clímax individuais
    for sec in sections:
        if sec.beats < bpb * 3:
            continue
        seg_e = float(np.mean(e_norm[sec.start_beat : sec.end_beat]))
        seg_perc = float(np.mean(profile.percussive_ratio[sec.start_beat : sec.end_beat]))
        if sec.label == "drop":
            candidates.append(HighlightSegment(
                start_beat=sec.start_beat,
                end_beat=sec.end_beat,
                label="main_drop",
                score=float(np.clip(0.65 * seg_e + 0.25 * seg_perc + 0.15, 0.0, 1.2)),
                energy=seg_e,
            ))
        elif sec.label in ("verse", "buildup") and seg_e >= 0.55:
            candidates.append(HighlightSegment(
                start_beat=sec.start_beat,
                end_beat=sec.end_beat,
                label="peak_chorus" if sec.label == "verse" else "buildup_groove",
                score=float(np.clip(0.60 * seg_e + 0.30 * seg_perc, 0.0, 1.1)),
                energy=seg_e,
            ))

    # 3. Janela deslizante de 32 batidas de maior energia combinada (caso não haja drop explícito)
    win = min(bpb * 8, max(bpb * 4, n // 2))
    best_w_score = -1.0
    best_w_start = grid.downbeat_phase
    for b in range(grid.downbeat_phase, max(grid.downbeat_phase + 1, n - win + 1), bpb):
        w_e = float(np.mean(e_norm[b : b + win]))
        w_p = float(np.mean(profile.percussive_ratio[b : b + win]))
        sc = 0.70 * w_e + 0.30 * w_p
        if sc > best_w_score:
            best_w_score = sc
            best_w_start = b
    if best_w_score > 0:
        candidates.append(HighlightSegment(
            start_beat=int(best_w_start),
            end_beat=int(min(n, best_w_start + win)),
            label="peak_energy",
            score=float(best_w_score),
            energy=float(np.mean(e_norm[best_w_start : min(n, best_w_start + win)])),
        ))

    candidates.sort(key=lambda h: h.score, reverse=True)
    selected: list[HighlightSegment] = []
    for cand in candidates:
        if any(abs(cand.start_beat - prev.start_beat) < bpb * 2 and abs(cand.end_beat - prev.end_beat) < bpb * 2
               for prev in selected):
            continue
        selected.append(cand)
        if len(selected) >= max_highlights:
            break
    return tuple(selected)

"""Análise estrutural pura (sem I/O): Matriz de Auto-Similaridade (SSM), Novidade de Foote
(Checkerboard Kernel), detecção de drops/risers/impactos e ranqueamento de Cue-In / Cue-Out.

Segue o princípio do `reelbeat`: todas as funções operam exclusivamente sobre vetores por batida,
permitindo testes unitários determinísticos em milissegundos.
"""

from __future__ import annotations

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


def detect_events(
    profile: BeatSpectralProfile,
    rise: float = 1.12,
    peak_factor: float = 1.15,
    riser_brightness: float = 1.05,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], int | None]:
    """Detecta impactos (`hits`), subidas (`risers`) e o `drop` principal (evolução do `reelbeat`)."""
    n = len(profile)
    rms = profile.rms
    peak = profile.peak
    cent = profile.centroid
    low_lin = 10.0 ** (profile.low_db / 20.0)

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

    # Subidas (risers): aumento de brilho ou flatness nos 4-8 batimentos antes de um impacto
    risers: list[tuple[int, int]] = []
    for h in clean:
        if h < 8:
            continue
        ref_cent = float(np.median(cent[max(0, h - 16) : h - 4]))
        win_cent = cent[h - 4 : h]
        bright_count = int(np.sum(win_cent > riser_brightness * ref_cent)) if ref_cent > 0 else 0
        # Alternativa: queda momentânea de grave seguida de explosão (típico de build-up eletrônico)
        pre_low = float(np.mean(low_lin[h - 4 : h]))
        post_low = float(np.mean(low_lin[h : min(n, h + 4)]))
        bass_drop = pre_low > 1e-8 and (post_low / pre_low) >= 1.35
        if bright_count >= 3 or bass_drop:
            risers.append((h - 4, h))

    # Drop principal: maior salto combinado de RMS + sub-grave na primeira metade da música
    drop: int | None = None
    if n >= 24:
        best_score = 0.0
        limit = max(12, min(n - 8, int(n * 0.55)))
        for b in range(8, limit):
            prev_rms = float(np.mean(rms[b - 8 : b])) + 1e-8
            post_rms = float(np.mean(rms[b : b + 8]))
            rms_ratio = post_rms / prev_rms

            prev_low = float(np.mean(low_lin[b - 8 : b])) + 1e-8
            post_low = float(np.mean(low_lin[b : b + 8]))
            low_ratio = post_low / prev_low

            score = 0.6 * rms_ratio + 0.4 * min(3.0, low_ratio)
            if score > best_score:
                best_score = score
                drop = b
        if best_score < 1.18:
            drop = None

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


def segment_structure(
    profile: BeatSpectralProfile,
    grid: BeatGrid,
    drop_beat: int | None = None,
) -> tuple[Section, ...]:
    """Segmenta a música em seções funcionais alinhadas a compassos usando SSM + Foote multi-escala."""
    n = len(profile)
    if n < 8:
        e = float(np.mean(profile.energy_normalized())) if n else 0.0
        return (Section(0, max(1, n), "verse", e),)

    # Matriz de características combinando timbre (MFCC) + harmonia (chroma) + dinâmica
    mfcc_t = profile.mfcc.T
    mfcc_std = np.std(mfcc_t, axis=0, keepdims=True) + 1e-6
    mfcc_z = (mfcc_t - np.mean(mfcc_t, axis=0, keepdims=True)) / mfcc_std
    feat = np.concatenate([profile.to_feature_matrix(), 0.35 * mfcc_z], axis=1)

    ssm = self_similarity_matrix(feat)
    nov_short = foote_novelty(ssm, half_width=8)
    nov_long = foote_novelty(ssm, half_width=16)
    novelty = 0.45 * nov_short + 0.55 * nov_long

    raw_peaks = _pick_novelty_peaks(novelty, min_distance=max(8, grid.beats_per_bar * 2), threshold=0.22)
    # Alinha fronteiras aos downbeats (compassos) e adiciona o drop se existir
    snapped = {0, n}
    for p in raw_peaks:
        b = grid.snap_to_bar(p)
        if 4 <= b <= n - 4:
            snapped.add(b)
    if drop_beat is not None:
        db = grid.snap_to_bar(drop_beat)
        if 4 <= db <= n - 4:
            snapped.add(db)

    bounds = sorted(snapped)
    # Funde seções muito curtas (< 2 compassos) com a vizinha
    min_sec = grid.beats_per_bar * 2
    merged = [bounds[0]]
    for b in bounds[1:-1]:
        if b - merged[-1] >= min_sec and (bounds[-1] - b) >= min_sec:
            merged.append(b)
    merged.append(bounds[-1])

    e_norm = profile.energy_normalized()
    low_lin = 10.0 ** (profile.low_db / 20.0)
    low_norm = low_lin / (float(np.percentile(low_lin, 90)) + 1e-8)
    global_e = float(np.mean(e_norm))

    sections: list[Section] = []
    n_secs = len(merged) - 1
    for i in range(n_secs):
        s0, s1 = merged[i], merged[i + 1]
        seg_e = float(np.mean(e_norm[s0:s1]))
        seg_low = float(np.mean(low_norm[s0:s1]))
        seg_slope = float(e_norm[s1 - 1] - e_norm[s0]) if (s1 - s0) >= 4 else 0.0
        next_e = float(np.mean(e_norm[merged[i + 1] : merged[i + 2]])) if i + 1 < n_secs else seg_e

        label: SectionLabel
        if i == 0 and (seg_e < global_e * 0.95 or s1 <= min(64, int(n * 0.25))):
            label = "intro"
        elif i == n_secs - 1 and (seg_e < global_e * 0.95 or (n - s0) <= min(64, int(n * 0.25))):
            label = "outro"
        elif drop_beat is not None and s0 <= drop_beat < s1:
            label = "drop"
        elif seg_e >= global_e * 1.08 and seg_low >= 0.72:
            label = "drop"
        elif (seg_slope > 0.12 or next_e > seg_e * 1.25) and i < n_secs - 1:
            label = "buildup"
        elif seg_e < global_e * 0.78 and seg_low < 0.65:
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
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Ranqueia os melhores pontos candidatos de Cue-In (entrada) e Cue-Out (saída) em batidas.

    Critérios musicais & de engenharia de som:
    - Alinhamento a início de compasso/frase (múltiplos de 4/8/16 batidas).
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
        is_sec = 1.0 if b in sec_starts else 0.0
        lbl_bonus = 0.25 if sec_label[b] == "intro" else (0.12 if sec_label[b] in ("verse", "buildup") else 0.0)
        early_bonus = 0.20 * (1.0 - b / max(1.0, float(in_limit)))
        score = (
            0.35 * (1.0 - w_voc)
            + 0.20 * w_perc
            + 0.15 * is_phrase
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


def find_loop_candidates(
    profile: BeatSpectralProfile,
    sections: tuple[Section, ...],
    grid: BeatGrid,
    max_candidates: int = 8,
) -> tuple[LoopCandidate, ...]:
    """Identifica os melhores trechos de 4 ou 8 batidas para loops DJ (groove instrumental, vocal hook e buildup).

    Critérios de engenharia DJ:
    - Alinhamento estrito ao compasso (`downbeat_phase + k * beats_per_bar`);
    - Continuidade na costura (energia e croma do fim do loop combinando com o início para virar sem degrau);
    - Estabilidade rítmica (`percussive_ratio` consistente);
    - Classificação de papel: `instrumental_groove` (sem voz, ideal para Loop-Out/Loop-In),
      `vocal_hook` (gancho vocal marcante) ou `buildup_groove` (tensão pré-drop).
    """
    n = len(profile)
    bpb = max(1, grid.beats_per_bar)
    if n < bpb * 2:
        return ()

    e_norm = profile.energy_normalized()
    chroma = profile.chroma  # (12, N)
    c_norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma_n = chroma / c_norms

    sec_label: list[str] = ["verse"] * n
    for sec in sections:
        for b in range(sec.start_beat, min(n, sec.end_beat)):
            sec_label[b] = sec.label

    scored: list[LoopCandidate] = []
    lengths = [bpb, bpb * 2] if n >= bpb * 4 else [bpb]

    for length in lengths:
        for b in range(grid.downbeat_phase, n - length + 1, bpb):
            e_win = e_norm[b : b + length]
            mean_e = float(np.mean(e_win))
            if mean_e < 0.14:
                continue

            voc_mean = float(np.mean(profile.vocal_activity[b : b + length]))
            perc_mean = float(np.mean(profile.percussive_ratio[b : b + length]))
            rms_std = float(np.std(e_win))

            # Continuidade de costura: quão bem o final do loop emenda no início
            e_seam = 1.0 - min(1.0, abs(float(e_win[-1]) - float(e_win[0])) * 1.8)
            c_seam = float(np.clip(np.dot(chroma_n[:, b + length - 1], chroma_n[:, b]), 0.0, 1.0))
            steadiness = float(np.clip(1.0 - rms_std * 2.2, 0.0, 1.0))
            seam_quality = 0.45 * e_seam + 0.30 * c_seam + 0.25 * steadiness

            lbl = sec_label[b]
            if lbl == "buildup":
                kind = "buildup_groove"
                score = 0.40 * mean_e + 0.30 * perc_mean + 0.30 * seam_quality
            elif voc_mean >= 0.35 and mean_e >= 0.42:
                kind = "vocal_hook"
                score = 0.40 * voc_mean + 0.35 * mean_e + 0.25 * seam_quality
            else:
                kind = "instrumental_groove"
                lbl_bonus = 0.14 if lbl in ("outro", "intro") else (0.08 if lbl == "drop" else 0.0)
                len_bonus = 0.05 if length == bpb * 2 else 0.0
                score = (
                    0.38 * (1.0 - voc_mean)
                    + 0.26 * perc_mean
                    + 0.26 * seam_quality
                    + 0.10 * min(1.0, mean_e * 1.2)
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
    # Seleciona candidatos diversos sem sobrepor o mesmo compasso
    chosen: list[LoopCandidate] = []
    for cand in scored:
        if any(abs(cand.start_beat - prev.start_beat) < bpb and cand.kind == prev.kind for prev in chosen):
            continue
        chosen.append(cand)
        if len(chosen) >= max_candidates:
            break

    return tuple(chosen)


def find_highlights(
    profile: BeatSpectralProfile,
    sections: tuple[Section, ...],
    grid: BeatGrid,
    drop_beat: int | None = None,
    max_highlights: int = 4,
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

    # 1. Highlight principal ancorado no drop (inclui 8 batidas de buildup antes + 32-48 batidas de drop)
    if drop_beat is not None:
        d_bar = grid.snap_to_bar(drop_beat)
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

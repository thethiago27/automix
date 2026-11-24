"""Sequenciamento ótimo de setlist DJ via teoria de grafos (Held-Karp exato + 2-opt).

Combina:
- Compatibilidade de BPM (incluindo relação half-time / double-time);
- Compatibilidade harmônica na Roda de Camelot;
- Similaridade timbral por embeddings espectrais;
- Arco de energia desejado ao longo do set (`warmup_peak_cooldown`, `ascending`, `club_peak`, `chill`).

Com análise Apple MusicUnderstanding, a energia também considera a intensidade rítmica (`pace`) e a
harmonia usa o tom real das pontas (fim de A, começo de B) quando a faixa modula. Sem esses dados
o cálculo é exatamente o de antes.
"""

from __future__ import annotations

import math

import numpy as np

from ..domain import EnergyArc, TrackAnalysis, harmonic_compatibility


def effective_bpm_distance(bpm_a: float, bpm_b: float) -> float:
    """Distância de andamento `|ln(bpm_b / bpm_a)|`, a menor entre 1×, 0,5× e 2× (estes com +0,04).

    É uma distância logarítmica, não uma razão: 0 para o mesmo BPM e ~0,0198 para 2% de diferença
    (`exp(d) - 1` volta à diferença relativa).
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return 1.0
    ratios = [
        abs(math.log(bpm_b / bpm_a)),
        abs(math.log((bpm_b * 2.0) / bpm_a)) + 0.04,   # leve penalidade para half/double-time
        abs(math.log((bpm_b * 0.5) / bpm_a)) + 0.04,
    ]
    return float(min(ratios))


def bpm_compatibility(bpm_a: float, bpm_b: float) -> float:
    """Pontuação [0, 1] de facilidade de beatmatching entre duas faixas."""
    diff = effective_bpm_distance(bpm_a, bpm_b)
    # Queda suave exponencial: 0% -> 1.0, 4% -> 0.85, 8% -> 0.65, 16% -> 0.30
    return float(math.exp(-((diff / 0.13) ** 1.6)))


def timbre_similarity(emb_a: tuple[float, ...], emb_b: tuple[float, ...]) -> float:
    """Similaridade de cosseno normalizada em [0, 1] entre assinaturas timbrais."""
    if not emb_a or not emb_b or len(emb_a) != len(emb_b):
        return 0.5
    va = np.asarray(emb_a, dtype=np.float64)
    vb = np.asarray(emb_b, dtype=np.float64)
    cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8))
    return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))


# Janela das pontas usada para o tom local (16 compassos de 4/4): a virada acontece ali
_EDGE_KEY_BEATS = 64


def track_energy(a: TrackAnalysis) -> float:
    """Energia [0, 1] para o arco do set: `mean_energy`, misturada com o `pace` da Apple quando existe.

    `mean_energy` vem de RMS/LUFS/percussão e não separa um breakdown calmo de um drop no mesmo
    volume; a intensidade rítmica (`pace` normalizado pela taxa de compassos) separa.
    """
    pace = a.mean_pace_intensity
    if pace is None:
        return a.mean_energy
    return 0.65 * a.mean_energy + 0.35 * pace


def edge_harmonic_score(a: TrackAnalysis, b: TrackAnalysis, allow_pitch_shift: bool = True) -> float:
    """Compatibilidade harmônica A -> B; com modulação, metade do peso vai para o tom das pontas."""
    s_global = harmonic_compatibility(a.key, b.key, allow_pitch_shift=allow_pitch_shift).score
    if not (a.has_modulation or b.has_modulation):
        return s_global
    na, nb = len(a.profile), len(b.profile)
    key_a_tail = a.key_at_range(max(0, na - _EDGE_KEY_BEATS), na)
    key_b_head = b.key_at_range(0, min(nb, _EDGE_KEY_BEATS))
    s_edge = harmonic_compatibility(key_a_tail, key_b_head, allow_pitch_shift=allow_pitch_shift).score
    return 0.5 * s_global + 0.5 * s_edge


def transition_edge_score(
    a: TrackAnalysis,
    b: TrackAnalysis,
    allow_pitch_shift: bool = True,
) -> float:
    """Qualidade global [0, 1] da transição direcionada A -> B sem punir lifts positivos em drops."""
    s_bpm = bpm_compatibility(a.bpm, b.bpm)
    s_harm = edge_harmonic_score(a, b, allow_pitch_shift=allow_pitch_shift)
    s_timbre = timbre_similarity(a.embedding, b.embedding)
    e_jump = track_energy(b) - track_energy(a)
    if e_jump >= 0.0:
        # Lift energético positivo (ex.: entrada em drop) é desejável e não é penalizado
        s_energy = max(0.75, 1.0 - max(0.0, e_jump - 0.45) * 0.5)
    else:
        # Pequenos respiros/contrastes entre faixas são musicais; colapso brusco recebe penalidade maior
        s_energy = max(0.0, 1.0 - max(0.0, (-e_jump) - 0.18) * 1.4)
    return 0.36 * s_bpm + 0.36 * s_harm + 0.16 * s_timbre + 0.12 * s_energy


def target_energy_curve(n: int, arc: EnergyArc) -> np.ndarray:
    """Energia alvo [0, 1] com ciclos macro de tensão/contraste por posição do setlist."""
    if n <= 1:
        return np.array([0.7], dtype=np.float64)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    cycles = max(1.0, n / 4.0)
    if arc == "ascending":
        base = 0.30 + 0.65 * u
        if n <= 4:
            return base
        wave = 0.07 * np.sin(2.0 * np.pi * cycles * u)
        return np.clip(0.30 + 0.62 * u + wave, 0.20, 0.98)
    if arc == "club_peak":
        wave = 0.16 * np.sin(2.0 * np.pi * cycles * u - 0.35) + 0.06 * np.sin(np.pi * u)
        return np.clip(0.76 + wave, 0.45, 0.98)
    if arc == "chill":
        wave = 0.12 * np.sin(2.0 * np.pi * cycles * u) + 0.06 * np.sin(np.pi * u)
        return np.clip(0.36 + wave, 0.20, 0.62)
    # warmup_peak_cooldown: sobe até o clímax em ~68% com ondas de contraste em sets >= 5 faixas
    base = 0.35 + 0.60 * np.exp(-((u - 0.68) ** 2) / (2.0 * 0.28 ** 2))
    if n >= 5:
        wave = 0.09 * np.sin(2.0 * np.pi * max(1.5, cycles) * u)
        return np.clip(base + wave, 0.25, 0.98)
    return base


def _sequence_held_karp(
    edge_cost: np.ndarray,
    slot_cost: np.ndarray,
) -> list[int]:
    """Programação dinâmica exata (Held-Karp) para caminho Hamiltoniano de custo mínimo (N <= 12)."""
    n = edge_cost.shape[0]
    full_mask = (1 << n) - 1
    inf = 1e18

    dp = np.full((1 << n, n), inf, dtype=np.float64)
    parent = np.full((1 << n, n), -1, dtype=np.int32)

    for i in range(n):
        dp[1 << i, i] = slot_cost[0, i]

    for mask in range(1, full_mask + 1):
        pos = mask.bit_count()  # próximo slot a preencher
        if pos >= n:
            continue
        for last in range(n):
            cur = dp[mask, last]
            if cur >= inf * 0.5:
                continue
            rem = full_mask ^ mask
            while rem:
                lsb = rem & -rem
                nxt = lsb.bit_length() - 1
                rem ^= lsb
                cand = cur + edge_cost[last, nxt] + slot_cost[pos, nxt]
                nmask = mask | lsb
                if cand < dp[nmask, nxt]:
                    dp[nmask, nxt] = cand
                    parent[nmask, nxt] = last

    best_last = int(np.argmin(dp[full_mask]))
    order = [0] * n
    mask = full_mask
    cur = best_last
    for idx in range(n - 1, -1, -1):
        order[idx] = cur
        prev = int(parent[mask, cur])
        mask ^= 1 << cur
        cur = prev
    return order


def _path_cost(order: list[int], edge_cost: np.ndarray, slot_cost: np.ndarray) -> float:
    total = sum(float(slot_cost[pos, idx]) for pos, idx in enumerate(order))
    total += sum(float(edge_cost[order[i], order[i + 1]]) for i in range(len(order) - 1))
    return total


def _sequence_greedy_2opt(edge_cost: np.ndarray, slot_cost: np.ndarray) -> list[int]:
    """Heurística multi-start gulosa + refinamento 2-opt para bibliotecas maiores (N > 12)."""
    n = edge_cost.shape[0]
    best_order: list[int] = list(range(n))
    best_cost = float("inf")

    for start in range(n):
        order = [start]
        unused = set(range(n)) - {start}
        for pos in range(1, n):
            last = order[-1]
            nxt = min(unused, key=lambda j: edge_cost[last, j] + slot_cost[pos, j])
            order.append(nxt)
            unused.remove(nxt)
        c = _path_cost(order, edge_cost, slot_cost)
        if c < best_cost:
            best_cost = c
            best_order = order

    # Refinamento 2-opt (inversão de subsegmentos) até ótimo local
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n + 1):
                cand = best_order[:i] + best_order[i:j][::-1] + best_order[j:]
                c = _path_cost(cand, edge_cost, slot_cost)
                if c + 1e-9 < best_cost:
                    best_cost = c
                    best_order = cand
                    improved = True
    return best_order


def sequence_tracks(
    analyses: list[TrackAnalysis],
    arc: EnergyArc = "warmup_peak_cooldown",
    allow_pitch_shift: bool = True,
) -> list[TrackAnalysis]:
    """Retorna a ordem ótima das faixas para um set contínuo e harmônico."""
    n = len(analyses)
    if n <= 1 or arc == "keep_order":
        return list(analyses)

    edge_cost = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                edge_cost[i, j] = 1e6
            else:
                score = transition_edge_score(analyses[i], analyses[j], allow_pitch_shift=allow_pitch_shift)
                edge_cost[i, j] = 1.0 - score

    # Normaliza energias relativas da playlist para encaixar no arco desejado
    energies = np.array([track_energy(a) for a in analyses], dtype=np.float64)
    e_min, e_max = float(np.min(energies)), float(np.max(energies))
    if e_max - e_min > 1e-4:
        e_rel = 0.25 + 0.70 * (energies - e_min) / (e_max - e_min)
    else:
        e_rel = np.full(n, 0.65, dtype=np.float64)

    arc_target = target_energy_curve(n, arc)
    slot_cost = np.zeros((n, n), dtype=np.float64)
    for pos in range(n):
        for idx in range(n):
            slot_cost[pos, idx] = 0.22 * abs(e_rel[idx] - arc_target[pos])

    order = _sequence_held_karp(edge_cost, slot_cost) if n <= 12 else _sequence_greedy_2opt(edge_cost, slot_cost)
    return [analyses[i] for i in order]

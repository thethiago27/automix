"""Pipeline de treinamento da `TransitionPolicyNet` via Differentiable DJ Mixer.

Dois tipos de exemplo alimentam a rede:

1. **Pares sorteados da biblioteca** (com data augmentation de andamento, transposição cromática e
   janelamento). O rótulo de estilo vem da regra fixa do planner (`rule_style_for_window`).
2. **Transições revisadas pela IA** (`ReviewedTransition`): janelas reais de mixes em que a revisão
   por LLM melhorou ou manteve a nota da auditoria. O rótulo é o estilo que ficou depois da revisão.
   Valem mais no treino (`reviewed_weight`) porque foram conferidas pela auditoria. As trocas de
   estilo "forçadas por bandeira" (a IA aplicou o protocolo do prompt para uma bandeira da auditoria)
   ficam fora do treino por padrão: ensinariam as regras do prompt, não o gosto de DJs.

Nos dois casos a cabeça de curvas aprende propagando gradientes da `PsychoacousticMixLoss` (com os
pesos do estilo de cada exemplo, os mesmos usados na otimização DDSP) através do `DifferentiableDJMixer`.

Avaliação e escolha do número de rodadas (docs/research/2026-11-21-correcoes-concorrencia-estilos-treino.md,
tópico 3):

- A cabeça de estilo usa peso por classe "balanced" (scikit-learn, `n_samples / (n_classes * bincount)`)
  calculado sobre os rótulos que a perda realmente vê (regra + revisadas, com o peso de cada exemplo) e
  normalizado para média 1 nesse conjunto, para `_CLS_WEIGHT` manter a escala.
- As transições revisadas são avaliadas por validação cruzada por PAR DE MÚSICAS: com poucas revisões,
  cada dobra treina sem um par (nem as revisões nem os exemplos sorteados daquele par) e mede nele
  (LeaveOneGroupOut); com revisões suficientes, um conjunto separado de pares (`_split_by_pair`).
  O relatório traz o acordo rede × revisão pareado com o acordo regra × revisão nas mesmas transições,
  com intervalo de confiança exato (Clopper-Pearson). Com poucas dezenas de exemplos o intervalo é largo:
  é indicação, não decisão.
- O número de rodadas é o que minimiza a PERDA média nas dobras de revisadas (não a acurácia, que anda em
  degraus grandes com poucos exemplos); o modelo salvo é treinado de novo com todos os dados por esse
  número de rodadas (Goodfellow et al., Alg. 7.2). Sem revisadas, a parada usa a perda nos pares de
  validação da regra e devolve os pesos da melhor rodada (Alg. 7.1).
- Os exemplos da regra também são separados por par `(a, b)`: o mesmo par não fica dos dois lados.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta as beta_dist

from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import TRANSITION_STYLES, CreativityLevel, TrackAnalysis, TransitionStyle, harmonic_compatibility
from .ddsp_mixer import DifferentiableDJMixer, TransitionContext, build_transition_context
from .losses import PsychoacousticMixLoss, style_weight_table
from .policy_net import TransitionPolicyNet
from .review_dataset import ReviewedTransition, pair_group_key, pair_with_analyses

_STYLE_IDX: dict[str, int] = {s: i for i, s in enumerate(TRANSITION_STYLES)}
_CLS_WEIGHT = 0.35

# A partir daqui, as revisadas são avaliadas num conjunto separado de pares de músicas (20% para teste:
# 25 transições de 5 pares dão pelo menos 5 transições e 2 pares que o modelo nunca viu). Abaixo, a
# avaliação é por validação cruzada deixando um par de fora em cada dobra.
MIN_REVIEWED_FOR_VALIDATION = 25
MIN_REVIEWED_PAIRS_FOR_VALIDATION = 5
# Cada dobra treina um modelo inteiro. Com mais pares que isto (abaixo do mínimo acima), os pares são
# agrupados em dobras (GroupKFold) em vez de um por dobra. O plano estima "5–10 pares" como viável.
MAX_CV_FOLDS = 10


# --- Custo de estiramento (Ishizaki, Hoashi & Takishima, ISMIR 2009) ---

# Eq. 1: L_dc(f) = a(f − 1) se f > 1 (acelerar); b(1/f − 1) se f < 1 (desacelerar).
ISHIZAKI_SPEEDUP_SLOPE = 0.765
ISHIZAKI_SLOWDOWN_SLOPE = 1.000


def stretch_discomfort(factor: float) -> float:
    """Desconforto de tocar uma faixa com a velocidade multiplicada por `factor` (Ishizaki 2009, Eq. 1)."""
    f = max(1e-6, float(factor))
    if f >= 1.0:
        return ISHIZAKI_SPEEDUP_SLOPE * (f - 1.0)
    return ISHIZAKI_SLOWDOWN_SLOPE * (1.0 / f - 1.0)


def transition_stretch_cost(bpm_a: float, bpm_b: float, *, split: bool = False) -> float:
    """Desconforto de estiramento na virada segundo Ishizaki et al. (ISMIR 2009).

    - `split=False` (padrão, como o motor de render atual faz): a rampa vai de `bpm_a` a `bpm_b`,
      então A termina em `bpm_b / bpm_a` e B começa em `bpm_a / bpm_b`. Uma das duas sempre
      desacelera pela razão inteira e domina o `max()`, reduzindo-se a `max(a/b, b/a) - 1`.
    - `split=True` (ajuste dividido entre as duas faixas, Ishizaki §5.3.1): encontra o BPM
      intermediário que iguala o desconforto de aceleração da mais lenta (`0.765 * (m/lo - 1)`)
      com o de desaceleração da mais rápida (`1.0 * (hi/m - 1)`), exercitando ambos os pesos.
    """
    a = max(1e-6, float(bpm_a))
    b = max(1e-6, float(bpm_b))
    if not split:
        return max(stretch_discomfort(b / a), stretch_discomfort(a / b))
    lo, hi = min(a, b), max(a, b)
    if abs(hi - lo) < 1e-9:
        return 0.0
    quad_a = ISHIZAKI_SPEEDUP_SLOPE / lo
    quad_b = ISHIZAKI_SLOWDOWN_SLOPE - ISHIZAKI_SPEEDUP_SLOPE
    quad_c = ISHIZAKI_SLOWDOWN_SLOPE * hi
    mid = (-quad_b + math.sqrt(quad_b * quad_b + 4.0 * quad_a * quad_c)) / (2.0 * quad_a)
    return max(stretch_discomfort(mid / lo), stretch_discomfort(mid / hi))


# Limites PROVISÓRIOS, sem fonte primária: são os antigos 9% / 12% / 16% de diferença de BPM relidos como
# estiramento por faixa (no sentido que mais incomoda, desacelerar), que o plano considera compatíveis com
# Kim et al. 2020 e Ishizaki et al. 2009 (§2.7). Ainda precisam ser validados por audição.
STRETCH_COST_SHORT = stretch_discomfort(1.0 / 1.09)  # acima: nada de blend longo (eco ou filtro)
STRETCH_COST_BACKSPIN = stretch_discomfort(1.0 / 1.12)  # acima, com salto de energia: backspin
STRETCH_COST_CUT = stretch_discomfort(1.0 / 1.16)  # acima: corte (backspin / freio / eco)


def infer_acoustic_style_target(
    bpm_a: float,
    bpm_b: float,
    vocal_overlap: float,
    perc_avg: float,
    energy_jump: float,
    has_loop_out: bool = False,
    *,
    creativity: CreativityLevel = "club",
    archetype: str = "outro_intro",
    has_loop_in: bool = False,
    has_stems: bool = False,
    tiv_similarity: float = 0.7,
) -> TransitionStyle:
    """Rótulo acústico-musical de referência para supervisionar a cabeça de classificação de estilo.

    Quebra o funil de `bass_swap` roteando arquétipos estruturais reais (Kim 2024), oportunidades
    de loops (`loop_out_blend`), stems vocais (`stem_vocal_bridge`) e filtros/ecos (`filter_sweep` /
    `echo_out`) sem limiares contraditórios, preservando 100% de compatibilidade posicional.
    """
    cost = transition_stretch_cost(bpm_a, bpm_b)
    if cost > STRETCH_COST_CUT:
        if energy_jump > 0.22:
            return "backspin_cut"
        return "vinyl_brake_cut" if energy_jump > 0.12 else "echo_out"
    if cost > STRETCH_COST_SHORT:
        if cost > STRETCH_COST_BACKSPIN and energy_jump > 0.18:
            return "backspin_cut"
        return "echo_out" if vocal_overlap > 0.25 else "filter_sweep"

    if archetype in ("drop_outro_x_buildup_drop", "drop_buildup", "buildup_drop"):
        return "drop_swap" if (creativity == "subtle" and energy_jump < 0.08) else "riser_drop_swap"
    if archetype == "drop_x_drop":
        if creativity == "festival" and energy_jump > 0.12:
            return "riser_drop_swap"
        return "drop_swap"
    if archetype == "drop_x_intro_buildup" and energy_jump > 0.10 and perc_avg >= 0.40:
        return "riser_drop_swap" if creativity == "festival" else "drop_swap"

    if has_stems and (vocal_overlap > 0.12 or (tiv_similarity < 0.55 and creativity != "subtle")):
        return "stem_vocal_bridge"
    if vocal_overlap > 0.20:
        if has_loop_out and creativity != "subtle":
            return "loop_out_blend"
        return "stem_vocal_bridge"

    if creativity in ("club", "festival") and (
        (has_loop_out and has_loop_in)
        or (has_loop_out and (creativity == "festival" or perc_avg >= 0.38 or vocal_overlap > 0.10))
        or (has_loop_in and creativity == "festival" and perc_avg >= 0.35)
    ):
        return "loop_out_blend"

    if energy_jump > 0.20 and perc_avg > 0.40:
        return "riser_drop_swap"
    if energy_jump > 0.12 and perc_avg > 0.40:
        return "drop_swap"

    if creativity != "subtle" and tiv_similarity < 0.50:
        return "echo_out" if vocal_overlap > 0.12 else "filter_sweep"
    if creativity == "festival" and energy_jump < -0.15:
        return "echo_out"
    if creativity == "club" and abs(energy_jump) > 0.08 and perc_avg >= 0.35 and tiv_similarity < 0.65:
        return "filter_sweep"

    return "bass_swap"


def rule_style_for_window(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    bpm_a: float,
    bpm_b: float,
    allow_loops: bool = True,
) -> TransitionStyle:
    """Estilo que a regra fixa do planner escolhe para esta janela, sem rede treinada.

    Usa as mesmas medidas de `select_cue_pair` + `AutoMixPlanner` (choque vocal na janela, energia
    normalizada pela faixa inteira, proporção percussiva e disponibilidade de loop instrumental na saída),
    para que "a regra" do treino e da comparação seja a que escolhe o estilo daquela transição. (A regra
    de variedade para 3 `bass_swap` consecutivos do `AutoMixPlanner` atua no nível do setlist, não na
    janela isolada.)
    """
    pa = a.profile.slice_beats(cue_out_a - n_beats, cue_out_a)
    pb = b.profile.slice_beats(cue_in_b, cue_in_b + n_beats)
    voc_ov = float(np.mean(pa.vocal_activity * pb.vocal_activity))
    perc_avg = 0.5 * (float(np.mean(pa.percussive_ratio)) + float(np.mean(pb.percussive_ratio)))

    ea_full = a.profile.energy_normalized()
    eb_full = b.profile.energy_normalized()
    ea_win = ea_full[max(0, cue_out_a - n_beats) : cue_out_a]
    eb_win = eb_full[cue_in_b : min(len(eb_full), cue_in_b + n_beats)]
    e_jump = (float(np.mean(eb_win)) if len(eb_win) else 0.0) - (float(np.mean(ea_win)) if len(ea_win) else 0.0)

    has_loop_out = False
    if allow_loops:
        from ..planner.cue_selector import find_best_loop_out

        has_loop_out = find_best_loop_out(a, cue_out_a, n_beats) is not None

    return infer_acoustic_style_target(bpm_a, bpm_b, voc_ov, perc_avg, e_jump, has_loop_out=has_loop_out)


# --- Estatística ---


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo de confiança exato (Clopper-Pearson) de uma proporção binomial."""
    if n <= 0:
        return 0.0, 1.0
    k = int(successes)
    low = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


def balanced_class_weights(
    labels: Sequence[int],
    sample_weights: Sequence[float],
    n_classes: int,
) -> torch.Tensor:
    """Peso por classe "balanced" com pesos de exemplo, um valor para cada uma das `n_classes`.

    `w_c = N / (C * n_c)` (scikit-learn, `compute_class_weight('balanced')` com `sample_weight`), em que
    `N` e `n_c` somam os pesos dos exemplos e `C` conta só as classes presentes. Depois os pesos são
    normalizados para média 1 sobre os exemplos (`Σ s_n w_{y_n} / Σ s_n = 1`): com `reduction="none"` o
    termo de classe de cada exemplo é multiplicado por `w[y]` sem renormalização, e essa normalização
    mantém a escala de `_CLS_WEIGHT`. Classes ausentes ficam com 1,0 (nunca entram na perda).
    """
    w = torch.ones(n_classes, dtype=torch.float32)
    lab = np.asarray(list(labels), dtype=np.int64)
    sw = np.asarray(list(sample_weights), dtype=np.float64)
    if lab.size == 0:
        return w
    per_class = np.bincount(lab, weights=sw, minlength=n_classes)
    present = per_class > 0
    total = float(sw.sum())
    raw = np.ones(n_classes, dtype=np.float64)
    raw[present] = total / (int(present.sum()) * per_class[present])
    mean = float((sw * raw[lab]).sum() / max(1e-12, total))
    raw[present] /= max(1e-12, mean)
    return torch.tensor(raw, dtype=torch.float32)


# --- Exemplos ---


@dataclass
class _Sample:
    ctx: TransitionContext
    label: int
    rule_label: int
    weight: float = 1.0
    group: str = ""  # par de músicas sem ordem (`pair_group_key`)


def _collate_contexts(items: list[TransitionContext], device: torch.device) -> TransitionContext:
    return TransitionContext(
        low_a=torch.cat([x.low_a for x in items], dim=0).to(device),
        mid_a=torch.cat([x.mid_a for x in items], dim=0).to(device),
        high_a=torch.cat([x.high_a for x in items], dim=0).to(device),
        low_b=torch.cat([x.low_b for x in items], dim=0).to(device),
        mid_b=torch.cat([x.mid_b for x in items], dim=0).to(device),
        high_b=torch.cat([x.high_b for x in items], dim=0).to(device),
        vocal_a=torch.cat([x.vocal_a for x in items], dim=0).to(device),
        vocal_b=torch.cat([x.vocal_b for x in items], dim=0).to(device),
        tonnetz_dist=torch.cat([x.tonnetz_dist for x in items], dim=0).to(device),
        seq_features=torch.cat([x.seq_features for x in items], dim=0).to(device),
    )


def _sample_training_pairs(
    analyses: list[TrackAnalysis],
    n_samples: int,
    n_points: int = 33,
    seed: int = 42,
) -> list[_Sample]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    samples: list[_Sample] = []

    if not analyses:
        raise ValueError("precisa de pelo menos 1 faixa analisada para treinar")

    for _ in range(n_samples):
        a = rng.choice(analyses)
        b = rng.choice(analyses)
        n_beats = rng.choice([8, 16, 16, 32])
        n_beats = min(n_beats, max(4, len(a.profile) // 2), max(4, len(b.profile) // 2))

        cue_out = rng.choice(a.cue_out_candidates) if a.cue_out_candidates else max(n_beats, len(a.profile) - 4)
        cue_in = rng.choice(b.cue_in_candidates) if b.cue_in_candidates else 0
        # Pequeno jitter de frase (+0 ou ±4 batidas) como data augmentation
        cue_out = int(np.clip(cue_out + rng.choice([-4, 0, 0, 4]), n_beats, len(a.profile)))
        cue_in = int(np.clip(cue_in + rng.choice([0, 0, 4, 8]), 0, max(0, len(b.profile) - n_beats)))

        # Augmentation de BPM e transposição harmônica virtual
        bpm_a = a.bpm * float(np_rng.uniform(0.96, 1.04))
        bpm_b = b.bpm * float(np_rng.uniform(0.92, 1.08))
        shift = rng.randint(0, 11)
        hm = harmonic_compatibility(a.key, b.key.transpose(shift), allow_pitch_shift=False)

        ctx = build_transition_context(
            a.profile, b.profile,
            cue_out_a=cue_out, cue_in_b=cue_in, n_beats=n_beats,
            bpm_a=bpm_a, bpm_b=bpm_b, camelot_score=hm.score,
            n_points=n_points, device="cpu",
        )
        target = _STYLE_IDX[rule_style_for_window(a, b, cue_out, cue_in, n_beats, bpm_a=bpm_a, bpm_b=bpm_b)]
        samples.append(_Sample(ctx=ctx, label=target, rule_label=target, group=pair_group_key(a.file, b.file)))

    return samples


def _reviewed_samples(
    pairs: Sequence[tuple[ReviewedTransition, TrackAnalysis, TrackAnalysis]],
    n_points: int,
    weight: float,
) -> list[_Sample]:
    out: list[_Sample] = []
    for ex, a, b in pairs:
        ctx = build_transition_context(
            a.profile, b.profile,
            cue_out_a=ex.cue_out_a, cue_in_b=ex.cue_in_b, n_beats=ex.beats,
            bpm_a=ex.bpm_a, bpm_b=ex.bpm_b, camelot_score=ex.camelot_score,
            n_points=n_points, device="cpu",
        )
        rule = rule_style_for_window(a, b, ex.cue_out_a, ex.cue_in_b, ex.beats, bpm_a=ex.bpm_a, bpm_b=ex.bpm_b)
        out.append(_Sample(
            ctx=ctx, label=_STYLE_IDX[ex.style], rule_label=_STYLE_IDX[rule], weight=weight, group=ex.pair_key,
        ))
    return out


# --- Separações treino / validação (sempre por par de músicas) ---


def _split_by_group(
    samples: list[_Sample],
    fraction: float,
    rng: random.Random,
    *,
    exclude_groups: frozenset[str] = frozenset(),
) -> tuple[list[_Sample], list[_Sample]]:
    """Separa ~`fraction` dos exemplos da regra para validação, por par de músicas inteiro.

    Os pares da regra são sorteados com reposição: separar exemplo por exemplo deixaria o mesmo par
    dos dois lados. Sem pelo menos 2 pares (ou sem pares elegíveis fora de `exclude_groups`), não há
    validação. Pares em `exclude_groups` ficam sempre no treino, evitando vazamento quando entram como
    exemplos revisados no treino final.
    """
    groups: dict[str, list[_Sample]] = {}
    for s in samples:
        groups.setdefault(s.group, []).append(s)
    eligible = [k for k in sorted(groups) if k not in exclude_groups]
    if fraction <= 0.0 or len(groups) < 2 or not eligible:
        return list(samples), []
    rng.shuffle(eligible)
    target = max(1, int(round(len(samples) * fraction)))
    candidates = eligible[:-1] if len(eligible) == len(groups) else eligible
    val_keys: list[str] = []
    n_val = 0
    for k in candidates:
        if n_val >= target:
            break
        val_keys.append(k)
        n_val += len(groups[k])
    held = set(val_keys)
    return [s for s in samples if s.group not in held], [s for s in samples if s.group in held]


def _split_by_pair(
    samples: list[_Sample],
    fraction: float,
    rng: random.Random,
) -> tuple[list[_Sample], list[_Sample]]:
    """Separa pares de músicas INTEIROS para validação: nenhum par de teste aparece no treino.

    Separar janela por janela deixaria o mesmo par no treino e no teste, e o modelo "acertaria" só por
    decorar o estilo daquele par. Sem transições ou pares suficientes, tudo vai para o treino.
    """
    groups: dict[str, list[_Sample]] = {}
    for s in samples:
        groups.setdefault(s.group, []).append(s)
    if (
        fraction <= 0.0
        or len(samples) < MIN_REVIEWED_FOR_VALIDATION
        or len(groups) < MIN_REVIEWED_PAIRS_FOR_VALIDATION
    ):
        return list(samples), []

    keys = sorted(groups)
    rng.shuffle(keys)
    target = max(1, int(round(len(samples) * fraction)))
    min_pairs = max(2, int(round(len(keys) * fraction)))
    max_pairs = len(keys) - max(1, len(keys) // 2)  # pelo menos metade dos pares fica no treino
    val_keys: list[str] = []
    n_val = 0
    for k in keys:
        if len(val_keys) >= max_pairs or (n_val >= target and len(val_keys) >= min_pairs):
            break
        val_keys.append(k)
        n_val += len(groups[k])
    held = set(val_keys)
    train = [s for k in keys if k not in held for s in groups[k]]
    val = [s for k in val_keys for s in groups[k]]
    return train, val


@dataclass(frozen=True)
class _Fold:
    held: frozenset[str]  # pares de músicas fora do treino desta dobra
    val: tuple[_Sample, ...]


def _reviewed_folds(
    reviewed: list[_Sample],
    fraction: float,
    rng: random.Random,
) -> tuple[str | None, list[_Fold]]:
    """Dobras de avaliação das transições revisadas, sempre por par de músicas.

    - Revisões suficientes (`MIN_REVIEWED_*`): um conjunto separado de pares (`"holdout"`).
    - Abaixo disso, com 2+ pares: um par por dobra (`"leave_one_pair_out"`), ou pares agrupados em
      `MAX_CV_FOLDS` dobras (`"group_kfold"`) quando há mais pares que isso.
    """
    if fraction <= 0.0 or not reviewed:
        return None, []
    groups: dict[str, list[_Sample]] = {}
    for s in reviewed:
        groups.setdefault(s.group, []).append(s)

    if len(reviewed) >= MIN_REVIEWED_FOR_VALIDATION and len(groups) >= MIN_REVIEWED_PAIRS_FOR_VALIDATION:
        _, val = _split_by_pair(reviewed, fraction, rng)
        return "holdout", [_Fold(held=frozenset(s.group for s in val), val=tuple(val))]
    if len(groups) < 2:
        return None, []

    keys = sorted(groups)
    if len(keys) <= MAX_CV_FOLDS:
        return "leave_one_pair_out", [_Fold(held=frozenset({k}), val=tuple(groups[k])) for k in keys]

    # GroupKFold: maior par primeiro, sempre na dobra com menos exemplos
    buckets: list[list[str]] = [[] for _ in range(MAX_CV_FOLDS)]
    sizes = [0] * MAX_CV_FOLDS
    for k in sorted(keys, key=lambda g: (-len(groups[g]), g)):
        i = min(range(MAX_CV_FOLDS), key=lambda j: (sizes[j], j))
        buckets[i].append(k)
        sizes[i] += len(groups[k])
    return "group_kfold", [
        _Fold(held=frozenset(b), val=tuple(s for k in b for s in groups[k])) for b in buckets if b
    ]


def _fold_train_set(rule_train: Sequence[_Sample], reviewed: Sequence[_Sample], fold: _Fold) -> list[_Sample]:
    """Treino de uma dobra: tudo menos os pares fora dela, tanto as revisadas quanto os exemplos da regra.

    Deixar os exemplos sorteados do par de teste no treino vazaria o áudio daquele par para o modelo.
    """
    return [s for s in rule_train if s.group not in fold.held] + [s for s in reviewed if s.group not in fold.held]


# --- Treino ---


def _forward_batch(
    model: TransitionPolicyNet,
    mixer: DifferentiableDJMixer,
    loss_fn: PsychoacousticMixLoss,
    weight_table: torch.Tensor,
    batch: list[_Sample],
    dev: torch.device,
    class_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perda total `(B,)`, perda de estilo `(B,)`, logits de estilo, rótulos e pesos dos exemplos.

    Com `class_weight`, o termo de classe de cada exemplo é multiplicado por `class_weight[y]`
    (`reduction="none"`: o PyTorch não renormaliza; ver `balanced_class_weights`).
    """
    ctxs = _collate_contexts([s.ctx for s in batch], dev)
    labels = torch.tensor([s.label for s in batch], dtype=torch.long, device=dev)
    weights = torch.tensor([s.weight for s in batch], dtype=torch.float32, device=dev)

    style_logits, curves = model(ctxs.seq_features, allow_filter=True)
    mix = mixer(ctxs, curves)
    terms = loss_fn.per_sample_terms(ctxs, curves, mix)
    # Cada exemplo usa os pesos psicoacústicos do seu estilo, como na otimização DDSP do planner
    mix_loss = loss_fn.weighted_per_sample(terms, weight_table[labels])
    cls_loss = F.cross_entropy(style_logits, labels, weight=class_weight, reduction="none")
    return mix_loss + _CLS_WEIGHT * cls_loss, cls_loss, style_logits, labels, weights


@torch.no_grad()
def _predict(
    model: TransitionPolicyNet,
    mixer: DifferentiableDJMixer,
    loss_fn: PsychoacousticMixLoss,
    weight_table: torch.Tensor,
    samples: Sequence[_Sample],
    dev: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(perda total, perda de estilo, estilo previsto)` sem atualizar a rede (sem peso por classe)."""
    model.eval()
    losses: list[np.ndarray] = []
    cls_losses: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    items = list(samples)
    for i in range(0, len(items), batch_size):
        per_loss, cls_loss, logits, _, _ = _forward_batch(
            model, mixer, loss_fn, weight_table, items[i : i + batch_size], dev,
        )
        losses.append(per_loss.detach().cpu().numpy())
        cls_losses.append(cls_loss.detach().cpu().numpy())
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    if not losses:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.concatenate(losses), np.concatenate(cls_losses), np.concatenate(preds)


def _evaluate(
    model: TransitionPolicyNet,
    mixer: DifferentiableDJMixer,
    loss_fn: PsychoacousticMixLoss,
    weight_table: torch.Tensor,
    samples: Sequence[_Sample],
    dev: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    """`(perda média, acerto de estilo)` sem atualizar a rede."""
    losses, _, preds = _predict(model, mixer, loss_fn, weight_table, samples, dev, batch_size)
    if losses.size == 0:
        return 0.0, 0.0
    labels = np.asarray([s.label for s in samples])
    return float(losses.mean()), float((preds == labels).mean())


@dataclass
class _RunResult:
    model: TransitionPolicyNet
    class_weight: torch.Tensor
    initial_loss: float
    final_loss: float
    final_acc: float


def _train_run(
    train_set: Sequence[_Sample],
    *,
    schedule_epochs: int,
    stop_at: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    dev: torch.device,
    seed: int,
    parts: tuple[DifferentiableDJMixer, PsychoacousticMixLoss, torch.Tensor],
    after_epoch: Callable[[int, TransitionPolicyNet, float, float], bool | None] | None = None,
    should_cancel: CancelCheck | None = None,
) -> _RunResult:
    """Treina um modelo novo por até `stop_at` rodadas de um agendamento cosseno de `schedule_epochs`."""
    mixer, loss_fn, weight_table = parts
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TransitionPolicyNet(in_features=48, hidden_dim=hidden_dim).to(dev)
    class_weight = balanced_class_weights(
        [s.label for s in train_set], [s.weight for s in train_set], len(TRANSITION_STYLES),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, schedule_epochs))

    items = list(train_set)
    initial_loss = final_loss = final_acc = 0.0
    for ep in range(stop_at):
        raise_if_cancelled(should_cancel)
        model.train()
        rng.shuffle(items)
        ep_loss = 0.0
        ep_weight = 0.0
        correct = 0
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            opt.zero_grad()
            per_loss, _, style_logits, labels, weights = _forward_batch(
                model, mixer, loss_fn, weight_table, batch, dev, class_weight=class_weight,
            )
            loss = (per_loss * weights).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

            ep_loss += float((per_loss * weights).sum().item())
            ep_weight += float(weights.sum().item())
            correct += int((style_logits.argmax(dim=-1) == labels).sum().item())
        sched.step()
        avg_loss = ep_loss / max(1e-9, ep_weight)
        acc = correct / max(1, len(items))
        if ep == 0:
            initial_loss = avg_loss
        final_loss, final_acc = avg_loss, acc
        if after_epoch is not None and after_epoch(ep + 1, model, avg_loss, acc):
            break
    return _RunResult(model, class_weight, initial_loss, final_loss, final_acc)


@dataclass
class TrainReport:
    epochs: int  # rodadas do modelo salvo (a escolhida pela validação, quando houve escolha)
    initial_loss: float
    final_loss: float
    style_accuracy: float  # acerto nos exemplos de treino (frações 0..1)
    checkpoint_path: str | None = None
    # Imitação da regra: perda e acerto nos exemplos sorteados de pares de músicas fora do treino.
    # Mede quanto a rede reproduz a regra fixa, não quanto reproduz as revisões.
    val_loss: float | None = None
    val_style_accuracy: float | None = None
    rule_val_examples: int = 0
    rule_val_pairs: int = 0
    max_epochs: int = 0  # rodadas pedidas
    best_epoch: int | None = None
    epoch_selection: str = "none"  # "reviewed" (perda nas dobras de revisadas) | "rule_val" | "none"
    selection_curve: list[float] = field(default_factory=list)  # perda média de validação por rodada
    reviewed_examples: int = 0  # transições revisadas usadas (treino + validação)
    reviewed_style_changed: int = 0  # dessas, quantas a IA mudou de estilo
    reviewed_skipped: int = 0  # descartadas por falta de análise ou janela inválida
    reviewed_forced: int = 0  # trocas forçadas por bandeira da auditoria encontradas
    reviewed_forced_excluded: int = 0  # dessas, quantas ficaram fora do treino
    reviewed_free: int = 0  # trocas livres (nenhuma bandeira mandava o estilo escolhido)
    reviewed_unknown: int = 0  # trocas de revisões antigas, sem registro das bandeiras
    reviewed_val_scheme: str | None = None  # "leave_one_pair_out" | "group_kfold" | "holdout"
    reviewed_val_folds: int = 0
    reviewed_val_examples: int = 0
    reviewed_val_pairs: int = 0  # pares de músicas avaliados (cada um fora do treino da sua dobra)
    reviewed_val_net_agreement: float | None = None  # rede concorda com a revisão (validação)
    reviewed_val_rule_agreement: float | None = None  # regra fixa concorda com a revisão (validação)
    reviewed_val_net_ci: tuple[float, float] | None = None  # IC 95% (Clopper-Pearson)
    reviewed_val_rule_ci: tuple[float, float] | None = None
    # Acordo pareado nas mesmas transições: as duas acertam / só a rede / só a regra / nenhuma
    reviewed_val_both: int = 0
    reviewed_val_net_only: int = 0
    reviewed_val_rule_only: int = 0
    reviewed_val_neither: int = 0
    class_weights: dict[str, float] = field(default_factory=dict)  # classes presentes no treino final
    notes: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict:
        return {
            "epochs": self.epochs,
            "max_epochs": self.max_epochs,
            "best_epoch": self.best_epoch,
            "epoch_selection": self.epoch_selection,
            "final_loss": self.final_loss,
            "style_accuracy": self.style_accuracy,
            "val_loss": self.val_loss,
            "val_style_accuracy": self.val_style_accuracy,
            "rule_val_examples": self.rule_val_examples,
            "rule_val_pairs": self.rule_val_pairs,
            "reviewed_examples": self.reviewed_examples,
            "reviewed_style_changed": self.reviewed_style_changed,
            "reviewed_forced": self.reviewed_forced,
            "reviewed_forced_excluded": self.reviewed_forced_excluded,
            "reviewed_free": self.reviewed_free,
            "reviewed_unknown": self.reviewed_unknown,
            "reviewed_val_scheme": self.reviewed_val_scheme,
            "reviewed_val_folds": self.reviewed_val_folds,
            "reviewed_val_examples": self.reviewed_val_examples,
            "reviewed_val_pairs": self.reviewed_val_pairs,
            "reviewed_val_net_agreement": self.reviewed_val_net_agreement,
            "reviewed_val_rule_agreement": self.reviewed_val_rule_agreement,
            "reviewed_val_net_ci": list(self.reviewed_val_net_ci) if self.reviewed_val_net_ci else None,
            "reviewed_val_rule_ci": list(self.reviewed_val_rule_ci) if self.reviewed_val_rule_ci else None,
            "reviewed_val_both": self.reviewed_val_both,
            "reviewed_val_net_only": self.reviewed_val_net_only,
            "reviewed_val_rule_only": self.reviewed_val_rule_only,
            "reviewed_val_neither": self.reviewed_val_neither,
            "class_weights": dict(self.class_weights),
        }


def train_policy_net(
    analyses: list[TrackAnalysis],
    output_path: str | Path | None = None,
    epochs: int = 30,
    n_pairs: int = 256,
    batch_size: int = 32,
    lr: float = 2e-3,
    hidden_dim: int = 64,
    n_points: int = 33,
    device: str = "auto",
    seed: int = 42,
    on_epoch: Callable[[int, int, float, float], None] | None = None,
    reviewed_examples: Sequence[ReviewedTransition] | None = None,
    reviewed_weight: float = 4.0,
    val_fraction: float = 0.2,
    include_flag_forced: bool = False,
    patience: int | None = 8,
    on_fold_epoch: Callable[[int, int, int, int, float], None] | None = None,
    should_cancel: CancelCheck | None = None,
) -> tuple[TransitionPolicyNet, TrainReport]:
    """Treina `TransitionPolicyNet` ponta a ponta via DDSP.

    `reviewed_examples`: transições revisadas pela IA (ver `load_reviewed_transitions`). Faixas que não
    estão em `analyses` são carregadas do `.analysis.json` guardado no exemplo, quando existe.
    `include_flag_forced`: usa também as trocas de estilo forçadas por bandeira da auditoria.
    `patience`: quantas rodadas sem melhora esperar na parada antecipada sem revisadas (`None` desativa).
    `on_epoch(rodada, total, perda, acerto)`: progresso do treino do modelo salvo.
    `on_fold_epoch(dobra, n_dobras, rodada, total, perda_validação)`: progresso da validação cruzada.
    `should_cancel`: conferido entre rodadas (levanta `OperationCancelled`).
    """
    if device == "auto":
        auto_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(auto_name)
    else:
        dev = torch.device(device)
    epochs = max(1, int(epochs))

    all_pairs, reviewed_skipped = pair_with_analyses(list(reviewed_examples or ()), analyses)
    origins = [ex.label_origin for ex, _, _ in all_pairs]
    n_forced = origins.count("forced")
    pairs = [p for p in all_pairs if include_flag_forced or p[0].label_origin != "forced"]
    reviewed = _reviewed_samples(pairs, n_points=n_points, weight=reviewed_weight)

    rule_samples = _sample_training_pairs(analyses, n_samples=n_pairs, n_points=n_points, seed=seed)
    reviewed_groups = frozenset(s.group for s in reviewed)
    rule_train, rule_val = _split_by_group(
        rule_samples, val_fraction, random.Random(seed), exclude_groups=reviewed_groups,
    )

    parts = (
        DifferentiableDJMixer().to(dev),
        PsychoacousticMixLoss().to(dev),
        style_weight_table().to(dev),
    )
    mixer, loss_fn, weight_table = parts
    run_kw = {"batch_size": batch_size, "lr": lr, "hidden_dim": hidden_dim, "dev": dev, "parts": parts}

    report = TrainReport(
        epochs=epochs,
        initial_loss=0.0,
        final_loss=0.0,
        style_accuracy=0.0,
        max_epochs=epochs,
        rule_val_examples=len(rule_val),
        rule_val_pairs=len({s.group for s in rule_val}),
        reviewed_examples=len(reviewed),
        reviewed_style_changed=sum(1 for ex, _, _ in pairs if ex.style_changed),
        reviewed_skipped=reviewed_skipped,
        reviewed_forced=n_forced,
        reviewed_forced_excluded=0 if include_flag_forced else n_forced,
        reviewed_free=sum(1 for ex, _, _ in pairs if ex.label_origin == "free"),
        reviewed_unknown=sum(1 for ex, _, _ in pairs if ex.label_origin == "unknown"),
    )

    # 1. Avaliação das revisadas por par de músicas (cada dobra é um treino completo e independente)
    scheme, folds = _reviewed_folds(reviewed, val_fraction, random.Random(seed))
    stop_at = epochs
    if folds:
        curves = np.zeros((len(folds), epochs), dtype=np.float64)
        fold_preds: list[list[np.ndarray]] = []
        for k, fold in enumerate(folds):
            fold_train = _fold_train_set(rule_train, reviewed, fold)
            preds_k: list[np.ndarray] = []

            def _after(ep: int, model: TransitionPolicyNet, _loss: float, _acc: float, *, k=k, fold=fold,
                       preds_k=preds_k) -> None:
                _, cls_losses, preds = _predict(model, mixer, loss_fn, weight_table, fold.val, dev, batch_size)
                val_cls = float(cls_losses.mean())
                curves[k, ep - 1] = val_cls
                preds_k.append(preds)
                if on_fold_epoch is not None:
                    on_fold_epoch(k + 1, len(folds), ep, epochs, val_cls)

            _train_run(
                fold_train, schedule_epochs=epochs, stop_at=epochs, seed=seed, after_epoch=_after,
                should_cancel=should_cancel, **run_kw,
            )
            fold_preds.append(preds_k)

        mean_curve = curves.mean(axis=0)
        best = int(np.argmin(mean_curve))  # primeira rodada com a menor perda média de estilo
        stop_at = best + 1
        report.epoch_selection = "reviewed"
        report.best_epoch = stop_at
        report.selection_curve = [round(float(v), 6) for v in mean_curve]

        val_samples = [s for f in folds for s in f.val]
        labels = np.asarray([s.label for s in val_samples])
        rule_hits = np.asarray([s.rule_label == s.label for s in val_samples])
        net_hits = np.concatenate([fold_preds[k][best] for k in range(len(folds))]) == labels
        n_val = len(val_samples)
        report.reviewed_val_scheme = scheme
        report.reviewed_val_folds = len(folds)
        report.reviewed_val_examples = n_val
        report.reviewed_val_pairs = len({s.group for s in val_samples})
        report.reviewed_val_net_agreement = float(net_hits.mean())
        report.reviewed_val_rule_agreement = float(rule_hits.mean())
        report.reviewed_val_net_ci = clopper_pearson(int(net_hits.sum()), n_val)
        report.reviewed_val_rule_ci = clopper_pearson(int(rule_hits.sum()), n_val)
        report.reviewed_val_both = int((net_hits & rule_hits).sum())
        report.reviewed_val_net_only = int((net_hits & ~rule_hits).sum())
        report.reviewed_val_rule_only = int((~net_hits & rule_hits).sum())
        report.reviewed_val_neither = int((~net_hits & ~rule_hits).sum())
        report.notes.append(
            f"Acordo com a revisão medido em {n_val} transição(ões) de {report.reviewed_val_pairs} par(es) de "
            f"músicas, cada par fora do treino da sua dobra ({scheme}, {len(folds)} dobra(s)). Com tão poucos "
            "exemplos o intervalo de confiança é largo e o número de rodadas também foi escolhido nessas dobras "
            "(pode haver leve viés otimista): leia como indicação, não como decisão."
        )
    elif reviewed:
        report.notes.append(
            f"{len(reviewed)} transição(ões) revisada(s) usada(s) no treino, todas do mesmo par de músicas: "
            "a comparação com a regra precisa de pelo menos 2 pares diferentes."
        )
    if n_forced and not include_flag_forced:
        report.notes.append(
            f"{n_forced} troca(s) de estilo forçada(s) por bandeira da auditoria ficaram fora do treino."
        )

    # 2. Modelo salvo: todos os dados (regra de treino + todas as revisadas)
    final_set = rule_train + reviewed
    best_state: dict[str, object] = {"loss": float("inf"), "state": None, "epoch": 0, "no_improve": 0}
    use_rule_val = not reviewed and bool(rule_val)
    selection_curve: list[float] = []

    def _after_final(ep: int, model: TransitionPolicyNet, loss: float, acc: float) -> bool:
        stop_early = False
        if use_rule_val:
            v_loss, _ = _evaluate(model, mixer, loss_fn, weight_table, rule_val, dev, batch_size)
            selection_curve.append(round(float(v_loss), 6))
            if v_loss < float(best_state["loss"]) - 1e-4:  # type: ignore[arg-type]
                best_state.update(
                    loss=v_loss, state=copy.deepcopy(model.state_dict()), epoch=ep,
                    train_loss=loss, train_acc=acc, no_improve=0,
                )
            else:
                best_state["no_improve"] = int(best_state["no_improve"]) + 1  # type: ignore[arg-type]
            if patience is not None and int(best_state["no_improve"]) >= patience:  # type: ignore[arg-type]
                stop_early = True
        if on_epoch is not None:
            on_epoch(ep, stop_at, loss, acc)
        return stop_early

    run = _train_run(
        final_set, schedule_epochs=epochs, stop_at=stop_at, seed=seed, after_epoch=_after_final,
        should_cancel=should_cancel, **run_kw,
    )
    model = run.model
    report.initial_loss = run.initial_loss
    report.final_loss = run.final_loss
    report.style_accuracy = run.final_acc
    report.epochs = stop_at
    if use_rule_val and best_state["state"] is not None:
        # Alg. 7.1: devolve os pesos da rodada com a menor perda de validação
        model.load_state_dict(best_state["state"])  # type: ignore[arg-type]
        report.epoch_selection = "rule_val"
        report.best_epoch = report.epochs = int(best_state["epoch"])  # type: ignore[arg-type]
        report.final_loss = float(best_state["train_loss"])  # type: ignore[arg-type]
        report.style_accuracy = float(best_state["train_acc"])  # type: ignore[arg-type]
        report.selection_curve = selection_curve
    present = {s.label for s in final_set}
    report.class_weights = {
        TRANSITION_STYLES[i]: round(float(run.class_weight[i].item()), 4) for i in sorted(present)
    }
    if rule_val:
        report.val_loss, report.val_style_accuracy = _evaluate(
            model, mixer, loss_fn, weight_table, rule_val, dev, batch_size,
        )

    raise_if_cancelled(should_cancel)
    if output_path is not None:
        model.cpu()
        report.checkpoint_path = str(model.save_checkpoint(output_path, metadata=report.to_metadata()))

    return model, report

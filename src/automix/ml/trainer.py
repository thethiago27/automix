"""Pipeline de treinamento da `TransitionPolicyNet` via Differentiable DJ Mixer.

Dois tipos de exemplo alimentam a rede:

1. **Pares sorteados da biblioteca** (com data augmentation de andamento, transposição cromática e
   janelamento). O rótulo de estilo vem da regra fixa do planner (`rule_style_for_window`).
2. **Transições revisadas pela IA** (`ReviewedTransition`): janelas reais de mixes em que a revisão
   por LLM melhorou ou manteve a nota da auditoria. O rótulo é o estilo que ficou depois da revisão.
   Valem mais no treino (`reviewed_weight`) porque foram conferidas pela auditoria.

Nos dois casos a cabeça de curvas aprende propagando gradientes da `PsychoacousticMixLoss` (com os
pesos do estilo de cada exemplo, os mesmos usados na otimização DDSP) através do `DifferentiableDJMixer`.

Parte dos exemplos fica fora do treino para medir o resultado: com transições revisadas suficientes,
o relatório compara quantas vezes a rede e a regra fixa concordam com a escolha da revisão.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle, harmonic_compatibility
from .ddsp_mixer import DifferentiableDJMixer, TransitionContext, build_transition_context
from .losses import PsychoacousticMixLoss, style_weight_table
from .policy_net import TransitionPolicyNet
from .review_dataset import ReviewedTransition, pair_with_analyses

_STYLE_IDX: dict[str, int] = {s: i for i, s in enumerate(TRANSITION_STYLES)}
_CLS_WEIGHT = 0.35

# Abaixo disso, todas as transições revisadas vão para o treino e a comparação com a regra fica sem número.
# A validação separa PARES DE MÚSICAS inteiros (janelas do mesmo par se parecem demais): com 20% para teste,
# 25 transições de 5 pares diferentes dão pelo menos 5 transições e 2 pares que o modelo nunca viu.
MIN_REVIEWED_FOR_VALIDATION = 25
MIN_REVIEWED_PAIRS_FOR_VALIDATION = 5


def infer_acoustic_style_target(
    bpm_a: float,
    bpm_b: float,
    camelot_score: float,
    vocal_overlap: float,
    perc_avg: float,
    energy_jump: float,
    has_loop_out: bool = False,
) -> TransitionStyle:
    """Rótulo acústico-musical de referência para supervisionar a cabeça de classificação de estilo."""
    bpm_diff_pct = abs(bpm_b - bpm_a) / max(1.0, bpm_a)
    if bpm_diff_pct > 0.16:
        if energy_jump > 0.22:
            return "backspin_cut"
        return "vinyl_brake_cut" if energy_jump > 0.12 else "echo_out"
    if bpm_diff_pct > 0.09 or camelot_score < 0.50:
        if bpm_diff_pct > 0.12 and energy_jump > 0.18:
            return "backspin_cut"
        return "echo_out" if vocal_overlap > 0.25 else "filter_sweep"
    if vocal_overlap > 0.30:
        return "loop_out_blend" if has_loop_out else "stem_vocal_bridge"
    if energy_jump > 0.28 and perc_avg > 0.45:
        return "riser_drop_swap"
    if energy_jump > 0.20 and perc_avg > 0.45:
        return "drop_swap"
    if perc_avg >= 0.42:
        return "bass_swap"
    if camelot_score >= 0.85:
        return "eq_blend"
    return "filter_sweep"


def rule_style_for_window(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    bpm_a: float,
    bpm_b: float,
    camelot_score: float,
) -> TransitionStyle:
    """Estilo que a regra fixa do planner escolhe para esta janela, sem rede treinada.

    Usa as mesmas medidas de `select_cue_pair` + `AutoMixPlanner` (choque vocal na janela, energia
    normalizada pela faixa inteira, proporção percussiva), para que "a regra" do treino e da
    comparação seja exatamente a que roda ao criar um mix sem modelo.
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

    return infer_acoustic_style_target(bpm_a, bpm_b, camelot_score, voc_ov, perc_avg, e_jump)


@dataclass
class _Sample:
    ctx: TransitionContext
    label: int
    rule_label: int
    weight: float = 1.0
    group: str = ""  # par de músicas (só nas transições revisadas)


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
        target = _STYLE_IDX[rule_style_for_window(
            a, b, cue_out, cue_in, n_beats, bpm_a=bpm_a, bpm_b=bpm_b, camelot_score=hm.score,
        )]
        samples.append(_Sample(ctx=ctx, label=target, rule_label=target))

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
        rule = rule_style_for_window(
            a, b, ex.cue_out_a, ex.cue_in_b, ex.beats,
            bpm_a=ex.bpm_a, bpm_b=ex.bpm_b, camelot_score=ex.camelot_score,
        )
        out.append(_Sample(
            ctx=ctx, label=_STYLE_IDX[ex.style], rule_label=_STYLE_IDX[rule], weight=weight, group=ex.pair_key,
        ))
    return out


def _split(
    samples: list[_Sample],
    fraction: float,
    min_total: int,
    rng: random.Random,
) -> tuple[list[_Sample], list[_Sample]]:
    """Separa `fraction` dos exemplos para validação (nenhum quando há menos de `min_total`)."""
    if fraction <= 0.0 or len(samples) < min_total:
        return list(samples), []
    items = list(samples)
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * fraction)))
    return items[n_val:], items[:n_val]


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


def _forward_batch(
    model: TransitionPolicyNet,
    mixer: DifferentiableDJMixer,
    loss_fn: PsychoacousticMixLoss,
    weight_table: torch.Tensor,
    batch: list[_Sample],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perda por exemplo `(B,)`, logits de estilo, rótulos e pesos dos exemplos."""
    ctxs = _collate_contexts([s.ctx for s in batch], dev)
    labels = torch.tensor([s.label for s in batch], dtype=torch.long, device=dev)
    weights = torch.tensor([s.weight for s in batch], dtype=torch.float32, device=dev)

    style_logits, curves = model(ctxs.seq_features, allow_filter=True)
    mix = mixer(ctxs, curves)
    terms = loss_fn.per_sample_terms(ctxs, curves, mix)
    # Cada exemplo usa os pesos psicoacústicos do seu estilo, como na otimização DDSP do planner
    mix_loss = loss_fn.weighted_per_sample(terms, weight_table[labels])
    cls_loss = F.cross_entropy(style_logits, labels, reduction="none")
    return mix_loss + _CLS_WEIGHT * cls_loss, style_logits, labels, weights


@torch.no_grad()
def _evaluate(
    model: TransitionPolicyNet,
    mixer: DifferentiableDJMixer,
    loss_fn: PsychoacousticMixLoss,
    weight_table: torch.Tensor,
    samples: list[_Sample],
    dev: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    """`(perda média, acerto de estilo)` sem atualizar a rede."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        per_loss, logits, labels, _ = _forward_batch(model, mixer, loss_fn, weight_table, batch, dev)
        loss_sum += float(per_loss.sum().item())
        correct += int((logits.argmax(dim=-1) == labels).sum().item())
    n = max(1, len(samples))
    return loss_sum / n, correct / n


@dataclass
class TrainReport:
    epochs: int
    initial_loss: float
    final_loss: float
    style_accuracy: float  # acerto nos exemplos de treino (frações 0..1)
    checkpoint_path: str | None = None
    val_loss: float | None = None
    val_style_accuracy: float | None = None  # acerto em exemplos separados do treino
    reviewed_examples: int = 0  # transições revisadas usadas (treino + validação)
    reviewed_style_changed: int = 0  # dessas, quantas a IA mudou de estilo
    reviewed_skipped: int = 0  # descartadas por falta de análise ou janela inválida
    reviewed_val_examples: int = 0
    reviewed_val_pairs: int = 0  # pares de músicas da validação (nenhum deles visto no treino)
    reviewed_val_net_agreement: float | None = None  # rede concorda com a revisão (validação)
    reviewed_val_rule_agreement: float | None = None  # regra fixa concorda com a revisão (validação)
    notes: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict:
        return {
            "epochs": self.epochs,
            "final_loss": self.final_loss,
            "style_accuracy": self.style_accuracy,
            "val_loss": self.val_loss,
            "val_style_accuracy": self.val_style_accuracy,
            "reviewed_examples": self.reviewed_examples,
            "reviewed_style_changed": self.reviewed_style_changed,
            "reviewed_val_examples": self.reviewed_val_examples,
            "reviewed_val_pairs": self.reviewed_val_pairs,
            "reviewed_val_net_agreement": self.reviewed_val_net_agreement,
            "reviewed_val_rule_agreement": self.reviewed_val_rule_agreement,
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
) -> tuple[TransitionPolicyNet, TrainReport]:
    """Treina `TransitionPolicyNet` ponta a ponta via DDSP.

    `reviewed_examples`: transições revisadas pela IA (ver `load_reviewed_transitions`). Faixas que não
    estão em `analyses` são carregadas do `.analysis.json` guardado no exemplo, quando existe.
    """
    torch.manual_seed(seed)
    if device == "auto":
        auto_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(auto_name)
    else:
        dev = torch.device(device)

    rng = random.Random(seed)
    rule_samples = _sample_training_pairs(analyses, n_samples=n_pairs, n_points=n_points, seed=seed)
    rule_train, rule_val = _split(rule_samples, val_fraction, min_total=5, rng=rng)

    pairs, reviewed_skipped = pair_with_analyses(list(reviewed_examples or ()), analyses)
    reviewed = _reviewed_samples(pairs, n_points=n_points, weight=reviewed_weight)
    rev_train, rev_val = _split_by_pair(reviewed, val_fraction, rng)

    train_set = rule_train + rev_train
    model = TransitionPolicyNet(in_features=48, hidden_dim=hidden_dim).to(dev)
    mixer = DifferentiableDJMixer().to(dev)
    loss_fn = PsychoacousticMixLoss().to(dev)
    weight_table = style_weight_table().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    initial_loss = 0.0
    final_loss = 0.0
    final_acc = 0.0

    for ep in range(epochs):
        model.train()
        rng.shuffle(train_set)
        ep_loss = 0.0
        ep_weight = 0.0
        correct = 0
        total_n = 0

        for i in range(0, len(train_set), batch_size):
            batch = train_set[i : i + batch_size]
            opt.zero_grad()
            per_loss, style_logits, labels, weights = _forward_batch(model, mixer, loss_fn, weight_table, batch, dev)
            loss = (per_loss * weights).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

            ep_loss += float((per_loss * weights).sum().item())
            ep_weight += float(weights.sum().item())
            correct += int((style_logits.argmax(dim=-1) == labels).sum().item())
            total_n += len(batch)

        sched.step()
        avg_loss = ep_loss / max(1e-9, ep_weight)
        acc = correct / max(1, total_n)
        if ep == 0:
            initial_loss = avg_loss
        final_loss = avg_loss
        final_acc = acc
        if on_epoch is not None:
            on_epoch(ep + 1, epochs, avg_loss, acc)

    report = TrainReport(
        epochs=epochs,
        initial_loss=initial_loss,
        final_loss=final_loss,
        style_accuracy=final_acc,
        reviewed_examples=len(reviewed),
        reviewed_style_changed=sum(1 for ex, _, _ in pairs if ex.style_changed),
        reviewed_skipped=reviewed_skipped,
        reviewed_val_examples=len(rev_val),
        reviewed_val_pairs=len({s.group for s in rev_val}),
    )

    if rule_val:
        report.val_loss, report.val_style_accuracy = _evaluate(
            model, mixer, loss_fn, weight_table, rule_val, dev, batch_size,
        )
    if rev_val:
        _, report.reviewed_val_net_agreement = _evaluate(
            model, mixer, loss_fn, weight_table, rev_val, dev, batch_size,
        )
        report.reviewed_val_rule_agreement = sum(s.rule_label == s.label for s in rev_val) / len(rev_val)
    elif reviewed:
        report.notes.append(
            f"{len(reviewed)} transição(ões) revisada(s) usada(s) no treino; a comparação com a regra precisa "
            f"de pelo menos {MIN_REVIEWED_FOR_VALIDATION}, de {MIN_REVIEWED_PAIRS_FOR_VALIDATION} pares de músicas."
        )

    if output_path is not None:
        model.cpu()
        report.checkpoint_path = str(model.save_checkpoint(output_path, metadata=report.to_metadata()))

    return model, report

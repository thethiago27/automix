"""Pipeline de treinamento self-supervised da `TransitionPolicyNet` via Differentiable DJ Mixer.

Treina a rede neural diretamente sobre os espectros de uma biblioteca de músicas (com data
augmentation de andamento, transposição cromática e janelamento) propagando gradientes da
`PsychoacousticMixLoss` através do `DifferentiableDJMixer` — sem precisar de um dataset rotulado manual!
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle, harmonic_compatibility
from .ddsp_mixer import DifferentiableDJMixer, TransitionContext, build_transition_context
from .losses import PsychoacousticMixLoss
from .policy_net import TransitionPolicyNet


def infer_acoustic_style_target(
    bpm_a: float,
    bpm_b: float,
    camelot_score: float,
    vocal_overlap: float,
    perc_avg: float,
    energy_jump: float,
) -> TransitionStyle:
    """Rótulo acústico-musical de referência para supervisionar a cabeça de classificação de estilo."""
    bpm_diff_pct = abs(bpm_b - bpm_a) / max(1.0, bpm_a)
    if bpm_diff_pct > 0.16:
        return "vinyl_brake_cut" if energy_jump > 0.15 else "echo_out"
    if bpm_diff_pct > 0.09 or camelot_score < 0.50:
        return "echo_out" if vocal_overlap > 0.25 else "filter_sweep"
    if vocal_overlap > 0.30:
        return "stem_vocal_bridge"
    if energy_jump > 0.25 and perc_avg > 0.45:
        return "drop_swap"
    if perc_avg >= 0.42:
        return "bass_swap"
    if camelot_score >= 0.85:
        return "eq_blend"
    return "filter_sweep"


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
) -> list[tuple[TransitionContext, int]]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    samples: list[tuple[TransitionContext, int]] = []
    style_to_idx = {s: i for i, s in enumerate(TRANSITION_STYLES)}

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

        voc_ov = float(torch.mean(ctx.vocal_a * ctx.vocal_b).item())
        perc_avg = 0.5 * (
            float(np.mean(a.profile.slice_beats(cue_out - n_beats, cue_out).percussive_ratio))
            + float(np.mean(b.profile.slice_beats(cue_in, cue_in + n_beats).percussive_ratio))
        )
        e_jump = float(
            np.mean(b.profile.slice_beats(cue_in, cue_in + n_beats).energy_normalized())
            - np.mean(a.profile.slice_beats(cue_out - n_beats, cue_out).energy_normalized())
        )
        target_style = infer_acoustic_style_target(bpm_a, bpm_b, hm.score, voc_ov, perc_avg, e_jump)
        samples.append((ctx, style_to_idx[target_style]))

    return samples


@dataclass
class TrainReport:
    epochs: int
    initial_loss: float
    final_loss: float
    style_accuracy: float
    checkpoint_path: str | None = None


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
) -> tuple[TransitionPolicyNet, TrainReport]:
    """Treina `TransitionPolicyNet` ponta a ponta via DDSP self-supervised."""
    torch.manual_seed(seed)
    if device == "auto":
        auto_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(auto_name)
    else:
        dev = torch.device(device)

    dataset = _sample_training_pairs(analyses, n_samples=n_pairs, n_points=n_points, seed=seed)
    model = TransitionPolicyNet(in_features=48, hidden_dim=hidden_dim).to(dev)
    mixer = DifferentiableDJMixer().to(dev)
    loss_fn = PsychoacousticMixLoss().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    rng = random.Random(seed)
    initial_loss = 0.0
    final_loss = 0.0
    final_acc = 0.0

    for ep in range(epochs):
        model.train()
        rng.shuffle(dataset)
        ep_loss = 0.0
        correct = 0
        total_n = 0

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            ctxs = _collate_contexts([x[0] for x in batch], dev)
            labels = torch.tensor([x[1] for x in batch], dtype=torch.long, device=dev)

            opt.zero_grad()
            style_logits, curves = model(ctxs.seq_features, allow_filter=True)
            mix = mixer(ctxs, curves)
            mix_loss, _ = loss_fn(ctxs, curves, mix)
            cls_loss = F.cross_entropy(style_logits, labels)
            loss = mix_loss + 0.35 * cls_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

            bs = len(batch)
            ep_loss += float(loss.item()) * bs
            correct += int((style_logits.argmax(dim=-1) == labels).sum().item())
            total_n += bs

        sched.step()
        avg_loss = ep_loss / max(1, total_n)
        acc = correct / max(1, total_n)
        if ep == 0:
            initial_loss = avg_loss
        final_loss = avg_loss
        final_acc = acc
        if on_epoch is not None:
            on_epoch(ep + 1, epochs, avg_loss, acc)

    saved: str | None = None
    if output_path is not None:
        model.cpu()
        saved = str(model.save_checkpoint(output_path, metadata={
            "epochs": epochs,
            "final_loss": final_loss,
            "style_accuracy": final_acc,
        }))

    return model, TrainReport(
        epochs=epochs,
        initial_loss=initial_loss,
        final_loss=final_loss,
        style_accuracy=final_acc,
        checkpoint_path=saved,
    )

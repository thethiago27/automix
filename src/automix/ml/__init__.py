"""Camada de Machine Learning e Differentiable DSP (DDSP) do AutoMix."""

from .ddsp_mixer import (
    DecodedCurves,
    DifferentiableDJMixer,
    TransitionContext,
    build_transition_context,
    decode_mixer_params,
)
from .losses import LossWeights, PsychoacousticMixLoss, style_weight_table, weights_for_style
from .optimizer import evaluate_curves, optimize_transition_ddsp
from .policy_net import TransitionPolicyNet
from .review_dataset import (
    ReviewedTransition,
    append_reviewed_transitions,
    load_reviewed_transitions,
    pair_with_analyses,
)
from .trainer import TrainReport, infer_acoustic_style_target, rule_style_for_window, train_policy_net

__all__ = [
    "DecodedCurves",
    "DifferentiableDJMixer",
    "LossWeights",
    "PsychoacousticMixLoss",
    "ReviewedTransition",
    "TrainReport",
    "TransitionContext",
    "TransitionPolicyNet",
    "append_reviewed_transitions",
    "build_transition_context",
    "decode_mixer_params",
    "evaluate_curves",
    "infer_acoustic_style_target",
    "load_reviewed_transitions",
    "optimize_transition_ddsp",
    "pair_with_analyses",
    "rule_style_for_window",
    "style_weight_table",
    "train_policy_net",
    "weights_for_style",
]

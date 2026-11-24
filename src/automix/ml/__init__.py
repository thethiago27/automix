"""Camada de Machine Learning e Differentiable DSP (DDSP) do AutoMix."""

from .ddsp_mixer import (
    DecodedCurves,
    DifferentiableDJMixer,
    TransitionContext,
    build_transition_context,
    decode_mixer_params,
)
from .losses import LossWeights, PsychoacousticMixLoss, style_weight_table, weights_for_style
from .optimizer import evaluate_curves, evaluate_transition_curves, optimize_transition_ddsp
from .policy_net import TransitionPolicyNet
from .review_dataset import (
    ReviewedTransition,
    append_reviewed_transitions,
    load_reviewed_transitions,
    pair_group_key,
    pair_with_analyses,
)
from .trainer import (
    TrainReport,
    balanced_class_weights,
    clopper_pearson,
    infer_acoustic_style_target,
    rule_style_for_window,
    stretch_discomfort,
    train_policy_net,
    transition_stretch_cost,
)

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
    "balanced_class_weights",
    "build_transition_context",
    "clopper_pearson",
    "decode_mixer_params",
    "evaluate_curves",
    "evaluate_transition_curves",
    "infer_acoustic_style_target",
    "load_reviewed_transitions",
    "optimize_transition_ddsp",
    "pair_group_key",
    "pair_with_analyses",
    "rule_style_for_window",
    "stretch_discomfort",
    "style_weight_table",
    "train_policy_net",
    "transition_stretch_cost",
    "weights_for_style",
]

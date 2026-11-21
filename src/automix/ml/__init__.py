"""Camada de Machine Learning e Differentiable DSP (DDSP) do AutoMix."""

from .ddsp_mixer import (
    DecodedCurves,
    DifferentiableDJMixer,
    TransitionContext,
    build_transition_context,
    decode_mixer_params,
)
from .losses import LossWeights, PsychoacousticMixLoss, weights_for_style
from .optimizer import evaluate_curves, optimize_transition_ddsp
from .policy_net import TransitionPolicyNet
from .trainer import TrainReport, infer_acoustic_style_target, train_policy_net

__all__ = [
    "DecodedCurves",
    "DifferentiableDJMixer",
    "LossWeights",
    "PsychoacousticMixLoss",
    "TrainReport",
    "TransitionContext",
    "TransitionPolicyNet",
    "build_transition_context",
    "decode_mixer_params",
    "evaluate_curves",
    "infer_acoustic_style_target",
    "optimize_transition_ddsp",
    "train_policy_net",
    "weights_for_style",
]

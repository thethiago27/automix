"""Revisor e corretor automático de sets DJ com LLM via Vercel AI Gateway (`ai-sdk-python`)."""

from .agent import (
    get_gateway_status,
    resolve_gateway_model,
    resolve_model_id,
    review_mix_plan,
    review_mix_plan_async,
)
from .audit import audit_mix_plan, audit_rendered_transition, load_plan_analyses
from .dataset import DEFAULT_MIN_TRANSITION_SCORE, record_review_for_training, reviewed_transitions_from_result
from .models import (
    ALLOWED_MODEL_PREFIXES,
    DEFAULT_REVIEW_MODEL,
    PROMPT_STYLE_RULES,
    SUGGESTED_GATEWAY_MODELS,
    AudioTransitionAudit,
    AuditIssue,
    LLMReviewVerdict,
    MixAudit,
    ReviewChange,
    ReviewOptions,
    ReviewResult,
    TrackAudit,
    TransitionAudit,
    is_allowed_review_model,
    style_flag_for,
)
from .session import ReviewSession

__all__ = [
    "ALLOWED_MODEL_PREFIXES",
    "AudioTransitionAudit",
    "AuditIssue",
    "DEFAULT_MIN_TRANSITION_SCORE",
    "DEFAULT_REVIEW_MODEL",
    "PROMPT_STYLE_RULES",
    "LLMReviewVerdict",
    "MixAudit",
    "ReviewChange",
    "ReviewOptions",
    "ReviewResult",
    "ReviewSession",
    "SUGGESTED_GATEWAY_MODELS",
    "TrackAudit",
    "TransitionAudit",
    "audit_mix_plan",
    "audit_rendered_transition",
    "get_gateway_status",
    "is_allowed_review_model",
    "load_plan_analyses",
    "record_review_for_training",
    "resolve_gateway_model",
    "resolve_model_id",
    "review_mix_plan",
    "review_mix_plan_async",
    "reviewed_transitions_from_result",
    "style_flag_for",
]

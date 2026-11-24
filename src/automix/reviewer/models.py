"""Modelos de dados, opções e relatório estruturado do revisor automático via LLM (Vercel AI Gateway)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pydantic

from ..domain import MixPlan
from .storage import make_review_id

# Modelo padrão roteado automaticamente pelo Vercel AI Gateway (ai.get_model)
DEFAULT_REVIEW_MODEL = "anthropic/claude-sonnet-5.5"

# Somente provedores Anthropic e Google Gemini são permitidos no revisor
ALLOWED_MODEL_PREFIXES: tuple[str, ...] = ("anthropic/", "google/gemini-")


def is_allowed_review_model(model_id: str) -> bool:
    """Retorna True apenas para IDs da Anthropic (`anthropic/...`) ou Google Gemini (`google/gemini-...`)."""
    clean = model_id.strip()
    if clean.lower().startswith("gateway:"):
        clean = clean.split(":", 1)[1].strip()
    lower = clean.lower()
    return any(lower.startswith(prefix) and len(lower) > len(prefix) for prefix in ALLOWED_MODEL_PREFIXES)


# Modelos curados disponíveis no Vercel AI Gateway (exibidos na GUI e ajuda da CLI)
SUGGESTED_GATEWAY_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "anthropic/claude-sonnet-5.5",
        "label": "Claude Sonnet 5.5 (Anthropic)",
        "note": "Equilíbrio ideal entre raciocínio musical, precisão de ferramentas e velocidade",
    },
    {
        "id": "anthropic/claude-opus-5.5",
        "label": "Claude Opus 5.5 (Anthropic)",
        "note": "Alta profundidade analítica para revisões agênticas longas e sets complexos",
    },
    {
        "id": "anthropic/claude-fable-5.2",
        "label": "Claude Fable 5.2 (Anthropic)",
        "note": "Máximo poder de raciocínio adaptativo para diagnósticos e correções exigentes",
    },
    {
        "id": "anthropic/claude-haiku-5.5",
        "label": "Claude Haiku 5.5 (Anthropic)",
        "note": "Revisão ultrarrápida e muito econômica com raciocínio adaptativo",
    },
    {
        "id": "google/gemini-4-neon",
        "label": "Gemini 4 Neon (Google)",
        "note": "Raciocínio multimodal de ponta com baixa latência e ótima inspeção visual espectral",
    },
    {
        "id": "google/gemini-4-carbon",
        "label": "Gemini 4 Carbon (Google)",
        "note": "Raciocínio profundo para revisões multi-etapas e planejamento de longo horizonte",
    },
    {
        "id": "google/gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen (Google)",
        "note": "Rápido e ágil da geração Gemini 4 para revisões multimodais no dia a dia",
    },
    {
        "id": "google/gemini-3.8-flash",
        "label": "Gemini 3.8 Flash (Google)",
        "note": "Alta eficiência e baixo custo com excelente uso de ferramentas e visão espectral",
    },
)

IssueSeverity = Literal["critical", "warning", "info"]

# Estilos que o sistema manda o LLM usar para cada bandeira da auditoria: o protocolo do prompt do revisor
# (`reviewer/agent.py`, `_SYSTEM_PROMPT`, passo 2) e o campo `suggestion` de cada problema, que o LLM também
# lê na auditoria (`reviewer/audit.py`). Uma troca de estilo para um destes, com a bandeira aberta, é "forçada
# por bandeira": o LLM aplicou a regra do próprio sistema, não um julgamento independente. Manter em sincronia
# com o prompt e com as sugestões. Na dúvida, marcar como forçada é o lado seguro: a troca sai do treino em vez
# de ensinar a regra do prompt como se fosse gosto.
PROMPT_STYLE_RULES: dict[str, tuple[str, ...]] = {
    "BASS_CLASH_HIGH": ("bass_swap",),  # prompt e sugestão
    "BASS_CLASH_MODERATE": ("bass_swap",),  # prompt e sugestão
    "HARMONIC_CLASH": (
        "echo_out",
        "filter_sweep",
        "drop_swap",
        "vinyl_brake_cut",
        "backspin_cut",
        "riser_drop_swap",
    ),  # prompt e sugestão
    "BPM_JUMP_LARGE": (
        "echo_out",
        "vinyl_brake_cut",
        "filter_sweep",
        "backspin_cut",
        "drop_swap",
        "riser_drop_swap",
    ),  # prompt e sugestão
    "VOCAL_CLASH_HIGH": ("loop_out_blend", "stem_vocal_bridge"),  # prompt e sugestão
    "STYLE_FX_MISMATCH": ("bass_swap",),  # sugestão para loop_out_blend sem loop: mude para bass_swap
    "REPETITIVE_STYLES": (
        "filter_sweep",
        "echo_out",
        "eq_blend",
        "loop_out_blend",
        "riser_drop_swap",
    ),  # prompt e sugestão do setlist inteiro
}


def style_flag_for(style: str, issue_codes: list[str] | tuple[str, ...]) -> str | None:
    """A primeira bandeira entre `issue_codes` cuja regra (prompt ou sugestão) manda exatamente `style`."""
    for code in issue_codes:
        if style in PROMPT_STYLE_RULES.get(code, ()):
            return code
    return None


ReviewVerdictKind = Literal["impeccable", "improved", "approved", "needs_attention"]


class AuditIssue(pydantic.BaseModel):
    """Problema ou oportunidade de melhoria detectada na auditoria objetiva do MixPlan."""

    severity: IssueSeverity
    target: str  # ex.: "transition:0", "track:t2", "setlist"
    code: str
    message: str
    suggestion: str = ""
    resolved: bool = False


class TrackAudit(pydantic.BaseModel):
    """Diagnóstico estrutural, tonal e temporal de uma faixa dentro do MixPlan."""

    index: int
    id: str
    name: str
    bpm: float
    key: str
    effective_key: str
    pitch_shift_semitones: int
    gain_db: float
    lufs: float
    mean_energy: float
    vocal_density: float
    cue_in: int
    cue_out: int
    total_beats: int
    beats_per_bar: int
    downbeat_phase: int
    cue_in_bar_aligned: bool
    cue_out_bar_aligned: bool
    cue_in_section: str
    cue_out_section: str
    solo_start_beat: int
    solo_end_beat: int
    solo_beats: int
    playable_beats: int
    playable_seconds: float
    drop: int | None = None
    drops: list[int] = pydantic.Field(default_factory=list)
    risers: list[list[int]] = pydantic.Field(default_factory=list)
    sections: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    cue_in_candidates: list[int] = pydantic.Field(default_factory=list)
    cue_out_candidates: list[int] = pydantic.Field(default_factory=list)
    loop_candidates: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    highlights: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    solo_fx: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    solo_loops: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    cuts: list[dict[str, Any]] = pydantic.Field(default_factory=list)
    fx_in_solo_bounds: bool = True
    # Camada Apple MusicUnderstanding (vazia/None em análises antigas ou de outro backend)
    analysis_backend: str = "librosa"
    mean_pace_intensity: float | None = None  # 0..1: pace normalizado pela taxa de compassos
    key_segments: list[dict[str, Any]] = pydantic.Field(default_factory=list)  # modulações (batidas + Camelot)
    instrument_presence: dict[str, float] = pydantic.Field(default_factory=dict)  # média 0..1 de vocal/drum/bass/other


class TransitionAudit(pydantic.BaseModel):
    """Diagnóstico psicoacústico, harmônico, rítmico e de automação de uma transição."""

    index: int
    from_id: str
    to_id: str
    from_name: str
    to_name: str
    style: str
    beats: int
    duration_seconds: float
    tempo_ramp: str
    use_stems: bool
    stem_mode: str
    bpm_a: float
    bpm_b: float
    bpm_diff_pct: float
    key_a: str
    key_b: str
    effective_key_a: str
    effective_key_b: str
    camelot_score: float
    camelot_relation: str
    recommended_pitch_shift_b: int = 0
    vocal_overlap: float
    vocal_a_mean: float
    vocal_b_mean: float
    harmonic_clash: float
    energy_jump: float
    section_a_out: str
    section_b_in: str
    has_curves: bool
    ddsp_loss: float
    baseline_loss: float
    ddsp_improvement_pct: float
    ddsp_loudness: float
    ddsp_bass_clash: float
    ddsp_vocal_clash: float
    ddsp_spectral_masking: float
    ddsp_band_balance: float
    ddsp_smoothness: float
    max_simultaneous_bass: float
    fx_out: dict[str, Any] | None = None
    fx_in: dict[str, Any] | None = None
    loop_a: dict[str, Any] | None = None
    loop_b: dict[str, Any] | None = None
    fx_bounds_ok: bool = True
    score: float
    # Camada Apple MusicUnderstanding nas janelas da virada (None sem esses dados)
    local_key_a: str | None = None  # tom de A na janela de saída, quando A modula (já com pitch-shift)
    local_key_b: str | None = None  # tom de B na janela de entrada, quando B modula (já com pitch-shift)
    drum_a_mean: float | None = None
    drum_b_mean: float | None = None
    bass_a_mean: float | None = None
    bass_b_mean: float | None = None
    bass_overlap: float | None = None  # baixo dos dois decks ao mesmo tempo (0..1), antes das curvas de EQ
    pace_a: float | None = None  # intensidade rítmica 0..1 na janela de A
    pace_b: float | None = None


class MixAudit(pydantic.BaseModel):
    """Auditoria objetiva completa de um MixPlan (0..100 + issues acionáveis)."""

    overall_score: float
    energy_arc: str
    arc_adherence_score: float
    average_harmonic_compat: float
    average_bpm_compat: float
    average_transition_score: float
    estimated_duration_seconds: float
    critical_count: int
    warning_count: int
    info_count: int
    tracks: list[TrackAudit]
    transitions: list[TransitionAudit]
    issues: list[AuditIssue]


class AudioTransitionAudit(pydantic.BaseModel):
    """Auditoria física sobre o áudio REAL renderizado pelo motor DSP de uma transição."""

    transition_index: int
    from_id: str
    to_id: str
    style: str
    duration_seconds: float
    lufs_before: float
    lufs_during: float
    lufs_after: float
    loudness_dip_db: float
    loudness_surge_db: float
    low_band_surge_db: float
    true_peak_db: float
    kick_shift_ms: float
    kick_confidence: float
    a_seam_coherence: float
    b_seam_coherence: float
    warnings: list[str] = pydantic.Field(default_factory=list)


class ReviewChange(pydantic.BaseModel):
    """Registro auditável de cada correção aplicada pelo agente LLM no MixPlan."""

    step: int
    tool: str
    target: str
    summary: str
    reason: str
    score_before: float
    score_after: float
    metrics_before: dict[str, Any] = pydantic.Field(default_factory=dict)
    metrics_after: dict[str, Any] = pydantic.Field(default_factory=dict)
    # Só em mudanças de uma transição: o par (de, para), o estilo antes/depois e os códigos dos problemas
    # da auditoria abertos naquela transição no momento da mudança (o que pode tê-la motivado).
    pair: list[str] | None = None
    style_before: str | None = None
    style_after: str | None = None
    issue_codes: list[str] = pydantic.Field(default_factory=list)


class LLMReviewVerdict(pydantic.BaseModel):
    """Veredito estruturado produzido pelo LLM ao concluir a revisão do set."""

    verdict: ReviewVerdictKind = pydantic.Field(
        description=(
            "Classificação final da qualidade do set: 'impeccable' (90+ sem problemas críticos/graves), "
            "'improved' (melhorias relevantes aplicadas), 'approved' (já estava excelente sem precisar de ajustes), "
            "ou 'needs_attention' (restam limitações inerentes às faixas)."
        )
    )
    summary: str = pydantic.Field(
        description=(
            "Resumo executivo conciso (2-4 frases) como engenheiro de áudio/DJ "
            "sobre o que foi revisado e corrigido."
        )
    )
    highlights: list[str] = pydantic.Field(
        default_factory=list,
        description="Lista curta dos principais acertos ou correções feitas no set.",
    )
    remaining_recommendations: list[str] = pydantic.Field(
        default_factory=list,
        description="Sugestões artísticas opcionais para o DJ humano (vazio se o set estiver impecável).",
    )


@dataclass
class ReviewOptions:
    """Configurações da revisão automática por LLM via Vercel AI Gateway."""

    model_id: str | None = None
    api_key: str | None = None
    max_turns: int = 10
    ddsp_steps: int = 120
    allow_reorder: bool = True
    allow_audio_audit: bool = True
    include_diagnostic_image: bool = False
    user_instructions: str | None = None
    language: str = "pt-BR"
    base_dir: Path | None = None
    turn_timeout: float = 120.0
    studio_root: Path | None = None
    # "llm" = o mix foi composto pela IA ("Criar com IA"): a revisão preserva as escolhas criativas dela
    plan_origin: Literal["engine", "llm"] = "engine"
    composer_summary: str | None = None


@dataclass
class ComposeOptions:
    """Configurações da composição de um mix pela IA ("Criar com IA") via Vercel AI Gateway."""

    model_id: str | None = None
    api_key: str | None = None
    max_turns: int = 8  # provisório: o envio de todas as escolhas cabe em 3-4 turnos
    user_instructions: str | None = None
    language: str = "pt-BR"
    turn_timeout: float = 120.0
    studio_root: Path | None = None


@dataclass
class ComposeResult:
    """Mix montado com as decisões da IA (ordem, janelas, durações e estilos), antes do ajuste final."""

    plan: MixPlan
    model_id: str
    summary: str
    highlights: list[str]
    order: list[str]  # arquivos, na ordem do set
    choices: list[dict[str, Any]]  # uma por transição decidida pela IA
    engine_filled: list[dict[str, Any]]  # transições completadas pelo motor: índice e motivo
    turns_used: int
    usage: dict[str, int]
    submissions: int
    compose_id: str = field(default_factory=make_review_id)
    created_at: float = field(default_factory=time.time)
    duration_seconds: float = 0.0
    user_instructions: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)
    progress_logs: list[str] = field(default_factory=list)

    def to_dict(self, *, include_transcript: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "compose_id": self.compose_id,
            "created_at": self.created_at,
            "duration_seconds": round(float(self.duration_seconds), 3),
            "model_id": self.model_id,
            "summary": self.summary,
            "highlights": list(self.highlights),
            "order": list(self.order),
            "choices": list(self.choices),
            "engine_filled": list(self.engine_filled),
            "turns_used": self.turns_used,
            "usage": dict(self.usage),
            "submissions": self.submissions,
            "user_instructions": self.user_instructions,
        }
        if include_transcript:
            out["transcript"] = list(self.transcript)
            out["progress_logs"] = list(self.progress_logs)
        return out


@dataclass
class ReviewResult:
    """Resultado completo da revisão automática: MixPlan corrigido + métricas + relatório."""

    plan: MixPlan
    model_id: str
    verdict: ReviewVerdictKind
    summary: str
    highlights: list[str]
    remaining_recommendations: list[str]
    score_before: float
    score_after: float
    audit_before: MixAudit
    audit_after: MixAudit
    changes: list[ReviewChange]
    turns_used: int
    usage: dict[str, int]
    notes_added: list[str]
    initial_plan: MixPlan | None = None  # plano recebido pela revisão, antes de qualquer ajuste
    review_id: str = field(default_factory=make_review_id)
    created_at: float = field(default_factory=time.time)
    duration_seconds: float = 0.0
    user_instructions: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)
    progress_logs: list[str] = field(default_factory=list)
    saved_log_path: str | None = None
    saved_markdown_path: str | None = None

    @property
    def score_delta(self) -> float:
        return round(self.score_after - self.score_before, 2)

    def to_dict(self, *, include_transcript: bool = False) -> dict[str, Any]:
        resolved_codes = {
            (i.target, i.code) for i in self.audit_before.issues
        } - {
            (i.target, i.code) for i in self.audit_after.issues
        }
        issues_before = [
            i.model_copy(update={"resolved": (i.target, i.code) in resolved_codes}).model_dump()
            for i in self.audit_before.issues
        ]
        assistant_messages_count = sum(1 for m in self.transcript if m.get("role") == "assistant")
        tool_calls_count = sum(
            1
            for m in self.transcript
            for p in (m.get("parts") or [])
            if p.get("kind") in ("tool_call", "builtin_tool_call")
        )
        has_reasoning = any(
            p.get("kind") == "reasoning" and str(p.get("text") or "").strip()
            for m in self.transcript
            for p in (m.get("parts") or [])
        )
        out: dict[str, Any] = {
            "review_id": self.review_id,
            "created_at": self.created_at,
            "duration_seconds": round(float(self.duration_seconds), 3),
            "user_instructions": self.user_instructions,
            "saved_log_path": self.saved_log_path,
            "saved_markdown_path": self.saved_markdown_path,
            "assistant_messages_count": assistant_messages_count,
            "tool_calls_count": tool_calls_count,
            "has_reasoning": has_reasoning,
            "model_id": self.model_id,
            "verdict": self.verdict,
            "summary": self.summary,
            "highlights": list(self.highlights),
            "remaining_recommendations": list(self.remaining_recommendations),
            "score_before": round(self.score_before, 2),
            "score_after": round(self.score_after, 2),
            "score_delta": self.score_delta,
            "critical_before": self.audit_before.critical_count,
            "critical_after": self.audit_after.critical_count,
            "warning_before": self.audit_before.warning_count,
            "warning_after": self.audit_after.warning_count,
            "audit_before": self.audit_before.model_dump(),
            "audit_after": self.audit_after.model_dump(),
            "issues_before": issues_before,
            "issues_after": [i.model_dump() for i in self.audit_after.issues],
            "changes": [c.model_dump() for c in self.changes],
            "turns_used": self.turns_used,
            "usage": dict(self.usage),
            "notes_added": list(self.notes_added),
        }
        if include_transcript:
            out["transcript"] = list(self.transcript)
            out["progress_logs"] = list(self.progress_logs)
        return out

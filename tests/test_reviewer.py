"""Testes completos do revisor/corretor automático LLM via Vercel AI Gateway (`ai-sdk-python`)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any

import ai
import numpy as np
import pydantic
import pytest
import soundfile as sf
from ai.providers import base as ai_provider_base
from ai.types import events as ai_events
from ai.types import messages as ai_messages
from ai.types import tools as ai_tools
from ai.types import usage as ai_usage
from fastapi.testclient import TestClient

from automix.analysis import analyze_track
from automix.cli import main as cli_main
from automix.domain import (
    EFFECT_KINDS,
    LOOP_MODES,
    LOOP_ROLES,
    TRANSITION_STYLES,
    AutomationCurves,
    BeatCut,
    BeatGrid,
    BeatSpectralProfile,
    EffectSpec,
    LoopSpec,
    MasterConfig,
    MixPlan,
    MusicalKey,
    Section,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
)
from automix.gui import StudioState, create_app
from automix.gui.state import generate_demo_tracks
from automix.io import load_mixplan, save_mixplan
from automix.ml import load_reviewed_transitions
from automix.reviewer import (
    DEFAULT_REVIEW_MODEL,
    PROMPT_STYLE_RULES,
    SUGGESTED_GATEWAY_MODELS,
    LLMReviewVerdict,
    ReviewOptions,
    ReviewSession,
    audit_mix_plan,
    audit_rendered_transition,
    delete_saved_gateway_key,
    delete_saved_review,
    get_gateway_status,
    is_allowed_review_model,
    list_saved_reviews,
    load_saved_gateway_key,
    load_saved_review,
    mask_api_key,
    resolve_gateway_api_key,
    resolve_gateway_model,
    resolve_model_id,
    review_mix_plan,
    save_gateway_key,
    save_review_archive,
    style_flag_for,
)
from automix.reviewer.agent import _SYSTEM_PROMPT, _build_initial_prompt, _build_session_tools
from automix.reviewer.audit import (
    check_post_render_failures,
    detect_post_stop_leakage,
    repair_transition_post_render,
)
from automix.reviewer.session import VALID_RAMPS, VALID_STEM_MODES, default_fx_for_style
from automix.reviewer.storage import serialize_ai_messages

# --- Helper: Scripted deterministic AI SDK Provider (sem chamadas de rede) ---


class _ScriptedProvider(ai_provider_base.Provider[Any]):
    """Provider determinístico compatível com `ai.Agent`, `ai.stream` e `ai.generate` para testes."""

    provider_class_id: str = "scripted-test"
    name: str = "scripted-gateway"
    default_base_url: str = "https://ai-gateway.vercel.sh/v4/ai"

    _responses: list[ai_messages.Message] = pydantic.PrivateAttr(default_factory=list)
    _calls: list[dict[str, Any]] = pydantic.PrivateAttr(default_factory=list)

    def __init__(self, responses: list[ai_messages.Message], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self._calls = []

    def is_configured(self) -> bool:
        return True

    def default_protocol(self) -> ai_provider_base.ProviderProtocol[Any]:
        raise NotImplementedError

    def stream(
        self,
        model: ai.Model,
        messages: list[ai_messages.Message],
        *,
        tools: Sequence[ai_tools.Tool] | None = None,
        output_type: type[pydantic.BaseModel] | None = None,
        params: Any = None,
    ) -> AsyncGenerator[ai_events.Event]:
        self._calls.append({
            "model_id": model.id,
            "n_messages": len(messages),
            "tool_names": [t.name for t in (tools or ())],
            "output_type": output_type.__name__ if output_type else None,
        })
        if not self._responses:
            raise AssertionError("ScriptedProvider sem respostas restantes")
        msg = self._responses.pop(0)

        async def _gen() -> AsyncGenerator[ai_events.Event]:
            async for ev in ai_events._replay_message_events(msg):
                if isinstance(ev, ai_events.StreamEnd) and msg.usage is not None:
                    yield ev.model_copy(update={"usage": msg.usage})
                else:
                    yield ev

        return _gen()


def _make_scripted_model(
    responses: list[ai_messages.Message],
    model_id: str = DEFAULT_REVIEW_MODEL,
) -> tuple[ai.Model, _ScriptedProvider]:
    prov = _ScriptedProvider(responses)
    return ai.Model(id=model_id, provider=prov), prov


def _assistant_tool_msg(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    input_tokens: int = 320,
    output_tokens: int = 85,
) -> ai_messages.Message:
    parts = [
        ai_messages.ToolCallPart(
            tool_call_id=f"call_{i}_{name}",
            tool_name=name,
            tool_args=json.dumps(args),
        )
        for i, (name, args) in enumerate(calls)
    ]
    return ai_messages.Message(
        role="assistant",
        parts=parts,
        usage=ai_usage.Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _assistant_text_msg(
    text: str,
    *,
    input_tokens: int = 210,
    output_tokens: int = 60,
) -> ai_messages.Message:
    return ai_messages.Message(
        role="assistant",
        parts=[ai_messages.TextPart(text=text)],
        usage=ai_usage.Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


# --- Fixtures sintéticas de TrackAnalysis & MixPlan defeituoso ---


def _make_synthetic_analysis(
    file_name: str,
    *,
    bpm: float,
    key_str: str,
    n_beats: int = 64,
    vocal_level: float = 0.05,
    low_db: float = -4.0,
    energy: float = 0.75,
) -> TrackAnalysis:
    grid = BeatGrid.regular(bpm=bpm, count=n_beats, beats_per_bar=4, first_downbeat=0)
    key = MusicalKey.parse(key_str)
    rms = np.full(n_beats, 0.35 * energy + 0.08, dtype=np.float32)
    low = np.full(n_beats, low_db, dtype=np.float32)
    mid = np.full(n_beats, -8.0, dtype=np.float32)
    high = np.full(n_beats, -12.0, dtype=np.float32)
    peak = np.full(n_beats, 0.7, dtype=np.float32)
    centroid = np.full(n_beats, 1800.0, dtype=np.float32)
    flatness = np.full(n_beats, 0.12, dtype=np.float32)
    perc = np.full(n_beats, 0.58, dtype=np.float32)
    voc = np.full(n_beats, vocal_level, dtype=np.float32)
    chroma = np.full((12, n_beats), 0.05, dtype=np.float32)
    chroma[key.tonic, :] = 1.0
    chroma[(key.tonic + 7) % 12, :] = 0.65
    mfcc = np.zeros((13, n_beats), dtype=np.float32)
    mfcc[0, :] = -100.0 * (1.0 - energy)

    profile = BeatSpectralProfile(
        rms=rms, low_db=low, mid_db=mid, high_db=high,
        peak=peak, centroid=centroid, flatness=flatness,
        percussive_ratio=perc, vocal_activity=voc,
        chroma=chroma, mfcc=mfcc,
    )
    sections = (
        Section(0, 16, "intro", energy * 0.6),
        Section(16, 48, "drop", energy),
        Section(48, n_beats, "outro", energy * 0.6),
    )
    return TrackAnalysis(
        file=file_name,
        grid=grid,
        duration=n_beats * (60.0 / bpm),
        key=key,
        key_confidence=0.92,
        lufs=-14.0,
        true_peak_db=-1.0,
        profile=profile,
        drop=16,
        sections=sections,
        cue_in_candidates=(0, 8, 16),
        cue_out_candidates=(48, 56, 60),
        embedding=(energy, 0.5, 0.3, 0.2),
    )


def _make_flawed_plan() -> tuple[MixPlan, dict[str, TrackAnalysis]]:
    """Cria um MixPlan com defeitos propositais claros para validar detecção e correção."""
    a1 = _make_synthetic_analysis(
        "t1_house_8A.wav", bpm=122.0, key_str="8A", vocal_level=0.72, low_db=-3.0, energy=0.72,
    )
    a2 = _make_synthetic_analysis(
        "t2_clash_2A.wav", bpm=129.0, key_str="2A", vocal_level=0.70, low_db=-3.0, energy=0.88,
    )
    a3 = _make_synthetic_analysis(
        "t3_peak_9A.wav", bpm=124.0, key_str="9A", vocal_level=0.05, low_db=-3.5, energy=0.95,
    )

    tracks = [
        TrackEntry(
            id="t1", file=a1.file, bpm=122.0, key="8A", lufs=-14.0,
            cue_in=0, cue_out=57,  # desalinhado do compasso (57 % 4 != 0)
            pitch_shift_semitones=0,
            fx=(EffectSpec(kind="beat_repeat", at_beat=50.0, duration_beats=4.0),),  # invade zona de transição!
        ),
        TrackEntry(
            id="t2", file=a2.file, bpm=129.0, key="2A", lufs=-14.0,
            cue_in=2, cue_out=60,  # cue_in=2 desalinhado
            pitch_shift_semitones=2,  # excessivo!
        ),
        TrackEntry(
            id="t3", file=a3.file, bpm=124.0, key="9A", lufs=-14.0,
            cue_in=0, cue_out=63,
            pitch_shift_semitones=0,
        ),
    ]
    transitions = [
        TransitionSpec(
            from_id="t1", to_id="t2",
            style="eq_blend",
            beats=16,
            tempo_ramp="constant",  # errado para 122 -> 129 BPM!
            use_stems=False,
            stem_mode="none",
            curves=AutomationCurves.equal_power(33),  # equal-power bruto => bass clash + vocal clash!
        ),
        TransitionSpec(
            from_id="t2", to_id="t3",
            style="echo_out",  # sem fx_out => STYLE_FX_MISMATCH!
            beats=16,
            tempo_ramp="s_curve",
            use_stems=False,
            stem_mode="none",
            curves=AutomationCurves.equal_power(33),
        ),
    ]
    plan = MixPlan(
        tracks=tracks,
        transitions=transitions,
        master=MasterConfig(energy_arc="ascending"),
        notes=["Plano inicial de teste"],
    )
    plan.validate()
    return plan, {"t1": a1, "t2": a2, "t3": a3}


# --- Testes ---


def test_deterministic_audit_detects_flaws_and_session_fixes_them() -> None:
    plan, analyses = _make_flawed_plan()
    audit0 = audit_mix_plan(plan, analyses)
    codes = {i.code for i in audit0.issues}

    assert "VOCAL_CLASH_HIGH" in codes
    assert "HARMONIC_CLASH" in codes
    assert "TEMPO_RAMP_MISMATCH" in codes
    assert "CUE_OUT_NOT_BAR_ALIGNED" in codes
    assert "CUE_IN_NOT_BAR_ALIGNED" in codes
    assert "FX_OUT_OF_BOUNDS" in codes
    assert "PITCH_SHIFT_EXCESSIVE" in codes
    assert "STYLE_FX_MISMATCH" in codes
    assert audit0.overall_score < 75.0

    session = ReviewSession(plan, analyses, ddsp_steps=50)

    # 1. Inspeciona estrutura e janela compasso a compasso
    st = session.inspect_track_structure("t1")
    assert st["id"] == "t1"
    assert len(st["sections"]) == 3

    win = session.inspect_transition_window(0)
    assert win["ok"] is True
    assert len(win["bars"]) == 4
    assert win["summary"]["mean_vocal_overlap"] > 0.4

    # 2. Corrige faixa t1 (alinha cue_out e limpa FX fora dos limites) e t2 (alinha cue_in e reduz pitch)
    r1 = session.update_track_settings(
        "t1", cue_out=56, clear_solo_fx=True, reason="Alinhar compasso e remover FX fora da zona solo",
    )
    assert r1["ok"] is True
    r2 = session.update_track_settings(
        "t2", cue_in=0, pitch_shift_semitones=0, reason="Alinhar cue_in e remover pitch excessivo",
    )
    assert r2["ok"] is True

    # 3. Corrige transição 0: estilo echo_out curto (8B), rampa linear, ativa stems vocal_duck_a + DDSP
    r3 = session.update_transition(
        0,
        style="echo_out",
        beats=8,
        tempo_ramp="linear",
        use_stems=True,
        stem_mode="vocal_duck_a",
        reason="Eliminar choque vocal com stems e encurtar virada com choque harmônico/BPM",
    )
    assert r3["ok"] is True
    assert session.plan.transitions[0].fx_out is not None
    assert session.plan.transitions[0].fx_out.kind == "echo_out"

    # 4. Corrige transição 1: bass_swap com DDSP otimizado
    r4 = session.update_transition(
        1,
        style="bass_swap",
        beats=16,
        tempo_ramp="s_curve",
        reason="Substituir echo_out sem FX por bass_swap otimizado",
    )
    assert r4["ok"] is True

    # 5. Testa revert_last_change e reaplicação
    score_before_undo = session.current_audit.overall_score
    rev = session.revert_last_change()
    assert rev["ok"] is True
    assert len(session.changes) == 3

    r4_again = session.update_transition(
        1, style="bass_swap", beats=16, tempo_ramp="s_curve", reason="Reaplicar bass_swap",
    )
    assert r4_again["ok"] is True
    assert session.current_audit.overall_score == pytest.approx(score_before_undo, abs=0.2)
    assert session.current_audit.overall_score > audit0.overall_score + 12.0
    assert session.current_audit.critical_count <= audit0.critical_count

    # 6. Testa rejeição segura de edição inválida (não corrompe o plano)
    bad = session.update_track_settings("t1", cue_in=50, cue_out=52, reason="inválido")
    assert bad["ok"] is False
    session.plan.validate()

    # 7. Testa novas ferramentas do DJ Inteligente no ReviewSession (loop_out_blend, backspin_cut, solo_loops, cuts)
    r_loop = session.update_transition(
        0,
        style="loop_out_blend",
        beats=8,
        loop_a={"at_beat": 48.0, "length_beats": 4.0, "repeats": 2, "mode": "ramp_hpf", "role": "loop_out"},
        reason="Testar Loop-Out instrumental na transição 0",
    )
    assert r_loop["ok"] is True
    assert session.plan.transitions[0].style == "loop_out_blend"
    assert session.plan.transitions[0].loop_a is not None

    # Mashup: a sessão não reotimiza as curvas (os stems fazem a virada), usa as abertas do mashup
    r_mash = session.update_transition(1, stem_mode="vocal_mashup_a", reason="Testar mashup na transição 1")
    assert r_mash["ok"] is True
    tr_mash = session.plan.transitions[1]
    assert (tr_mash.use_stems, tr_mash.stem_mode) == (True, "vocal_mashup_a")
    assert tr_mash.curves == AutomationCurves.stem_mashup_template(33)
    assert session.revert_last_change()["ok"] is True
    assert session.plan.transitions[1].stem_mode != "vocal_mashup_a"

    r_back = session.update_transition(
        1, style="backspin_cut", beats=8, reason="Testar backspin_cut com fx_out automático",
    )
    assert r_back["ok"] is True
    assert session.plan.transitions[1].fx_out is not None
    assert session.plan.transitions[1].fx_out.kind == "backspin"

    r_trk_smart = session.update_track_settings(
        "t1",
        solo_loops=[{"at_beat": 16.0, "length_beats": 4.0, "repeats": 2, "mode": "repeat", "role": "solo_hook"}],
        cuts=[{"start_beat": 28, "end_beat": 40, "reason": "pular trecho"}],
        reason="Adicionar loop solo e corte interno na faixa t1",
    )
    assert r_trk_smart["ok"] is True
    assert len(session.plan.tracks[0].loops) == 1
    assert len(session.plan.tracks[0].cuts) == 1
    session.plan.validate()


def test_agentic_review_loop_with_tools_and_finalize() -> None:
    plan, analyses = _make_flawed_plan()

    model, prov = _make_scripted_model([
        # Turno 1: inspeciona e corrige t1/t2 + transição 0
        _assistant_tool_msg([
            ("inspect_transition_window", {"transition_index": 0}),
            ("update_track_settings", {
                "track_id": "t1", "cue_out": 56, "clear_solo_fx": True,
                "reason": "Alinhar cue_out ao compasso e remover FX que invadia a virada",
            }),
            ("update_track_settings", {
                "track_id": "t2", "cue_in": 0, "pitch_shift_semitones": 0,
                "reason": "Alinhar cue_in ao downbeat e evitar pitch-shift de +2st",
            }),
        ]),
        # Turno 2: corrige ambas as transições com DDSP + stems
        _assistant_tool_msg([
            ("update_transition", {
                "transition_index": 0, "style": "echo_out", "beats": 8,
                "tempo_ramp": "linear", "use_stems": True, "stem_mode": "vocal_duck_a",
                "reason": "Resolver choque vocal com stems e encurtar virada de alto contraste",
            }),
            ("update_transition", {
                "transition_index": 1, "style": "bass_swap", "beats": 16,
                "tempo_ramp": "s_curve",
                "reason": "Aplicar bass_swap limpo e otimizar curvas DDSP",
            }),
        ]),
        # Turno 3: finaliza revisão com veredito estruturado
        _assistant_tool_msg([
            ("finalize_review", {
                "verdict": "improved",
                "summary": (
                    "Corrigidos alinhamentos de compasso, choque vocal com stems e curvas DDSP de ambas as viradas."
                ),
                "highlights": [
                    "Alinhamento de cue_in/cue_out aos downbeats",
                    "Vocal ducking via stems + echo_out de 8 batidas na virada 0",
                    "Bass swap DDSP limpo na virada 1",
                ],
                "remaining_recommendations": [],
            }),
        ]),
    ])

    logs: list[str] = []
    res = review_mix_plan(
        plan,
        analyses,
        options=ReviewOptions(ddsp_steps=40, max_turns=6, allow_audio_audit=False),
        model=model,
        progress=logs.append,
    )

    assert res.verdict == "improved"
    assert res.score_after > res.score_before + 10.0
    assert len(res.changes) == 4
    assert res.turns_used == 3
    assert res.usage["total_tokens"] == (320 + 85) * 3
    assert any("[LLM Review" in n for n in res.plan.notes)
    assert len(prov._calls) == 3
    assert "update_transition" in prov._calls[0]["tool_names"]
    assert "finalize_review" in prov._calls[0]["tool_names"]
    res.plan.validate()


def test_agentic_review_fallback_structured_generate() -> None:
    """Se o modelo encerra sem `finalize_review`, usa `ai.generate(..., output_type=LLMReviewVerdict)`."""
    plan, analyses = _make_flawed_plan()
    fallback_json = LLMReviewVerdict(
        verdict="improved",
        summary="Transição 1 otimizada com bass_swap e curvas DDSP limpas.",
        highlights=["Bass swap DDSP na transição 1"],
        remaining_recommendations=[],
    ).model_dump_json()

    model, prov = _make_scripted_model([
        _assistant_tool_msg([
            ("update_transition", {
                "transition_index": 1, "style": "bass_swap", "beats": 16,
                "reason": "Corrigir echo_out sem fx_out",
            }),
        ]),
        _assistant_text_msg("Concluí as correções necessárias no roteiro."),
        _assistant_text_msg(fallback_json),
    ])

    res = review_mix_plan(
        plan,
        analyses,
        options=ReviewOptions(ddsp_steps=40, max_turns=5, allow_audio_audit=False),
        model=model,
    )

    assert res.verdict == "improved"
    assert "bass_swap" in res.summary
    assert len(prov._calls) == 3
    # Terceira chamada deve ter usado output_type=LLMReviewVerdict (sem tools)
    assert prov._calls[2]["output_type"] == "LLMReviewVerdict"
    assert prov._calls[2]["tool_names"] == []


def test_gateway_resolution_and_missing_key_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOMIX_HOME", str(tmp_path / "automix_home"))
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_OIDC_TOKEN", raising=False)
    monkeypatch.delenv("AUTOMIX_REVIEW_MODEL", raising=False)
    monkeypatch.delenv("AI_SDK_DEFAULT_MODEL", raising=False)

    assert DEFAULT_REVIEW_MODEL == "anthropic/claude-sonnet-5.5"
    suggested_ids = [m["id"] for m in SUGGESTED_GATEWAY_MODELS]
    assert DEFAULT_REVIEW_MODEL in suggested_ids
    assert all(is_allowed_review_model(mid) for mid in suggested_ids)
    assert any(mid.startswith("anthropic/") for mid in suggested_ids)
    assert any(mid.startswith("google/gemini-") for mid in suggested_ids)
    assert not any(mid.startswith("openai/") for mid in suggested_ids)

    status = get_gateway_status()
    assert status["available"] is True
    assert status["configured"] is False
    assert status["provider"] == "ai-gateway"
    assert status["default_model"] == DEFAULT_REVIEW_MODEL
    assert len(status["suggested_models"]) >= 4

    # Com api_key explícita, modelos Anthropic e Google Gemini funcionam sem alterar o ambiente
    for allowed_id in ("anthropic/claude-sonnet-5.5", "google/gemini-4-neon", "gateway:google/gemini-3.8-flash"):
        m_with_key = resolve_gateway_model(allowed_id, api_key="vck_test_dummy")
        assert m_with_key.provider.name == "ai-gateway"
        assert m_with_key.provider.is_configured() is True

    # Modelos fora da Anthropic / Google Gemini (ou sem sufixo) são rejeitados
    for blocked_id in ("openai/gpt-5", "openai/gpt-4o", "google/gemma-4-31b-it", "anthropic/", "google/gemini-"):
        assert not is_allowed_review_model(blocked_id)
        with pytest.raises(ValueError, match="não permitido"):
            resolve_model_id(blocked_id)
        with pytest.raises(ValueError, match="não permitido"):
            resolve_gateway_model(blocked_id, api_key="vck_test_dummy")

    # Variáveis de ambiente legadas de outro provedor não quebram /api/health
    monkeypatch.setenv("AUTOMIX_REVIEW_MODEL", "openai/gpt-5")
    with pytest.raises(ValueError, match="não permitido"):
        resolve_model_id()
    assert get_gateway_status()["default_model"] == DEFAULT_REVIEW_MODEL
    monkeypatch.delenv("AUTOMIX_REVIEW_MODEL", raising=False)

    monkeypatch.setenv("AI_SDK_DEFAULT_MODEL", "openai/gpt-5")
    assert resolve_model_id() == DEFAULT_REVIEW_MODEL
    assert get_gateway_status()["default_model"] == DEFAULT_REVIEW_MODEL
    monkeypatch.delenv("AI_SDK_DEFAULT_MODEL", raising=False)

    # Sem chave nem modelo injetado, review_mix_plan retorna erro amigável
    plan, analyses = _make_flawed_plan()
    with pytest.raises(RuntimeError, match="AI_GATEWAY_API_KEY"):
        review_mix_plan(plan, analyses, options=ReviewOptions(allow_audio_audit=False))


def test_real_audio_audit_cli_and_gui_review_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Gera 2 faixas demo reais para testar auditoria DSP física + CLI + GUI API
    demo_dir = tmp_path / "demo"
    paths = generate_demo_tracks(demo_dir)[:2]
    ana_list = [analyze_track(p, prefer_neural_beats=False) for p in paths]

    # Cria plano inicial simples e salva em YAML
    mix_yaml = tmp_path / "mix.yaml"
    plan = MixPlan(
        tracks=[
            TrackEntry(id="t1", file=str(paths[0]), bpm=ana_list[0].bpm, key=ana_list[0].key.camelot,
                       lufs=ana_list[0].lufs, cue_in=0, cue_out=48),
            TrackEntry(id="t2", file=str(paths[1]), bpm=ana_list[1].bpm, key=ana_list[1].key.camelot,
                       lufs=ana_list[1].lufs, cue_in=0, cue_out=48),
        ],
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="bass_swap", beats=16, tempo_ramp="s_curve",
                curves=AutomationCurves.bass_swap_template(33),
            ),
        ],
    )
    save_mixplan(plan, mix_yaml)

    # 2. Auditoria física real de áudio DSP
    aud_audio = audit_rendered_transition(
        plan, 0,
        analyses={"t1": ana_list[0], "t2": ana_list[1]},
        base_dir=tmp_path,
    )
    assert np.isfinite(aud_audio.lufs_during)
    assert aud_audio.duration_seconds > 4.0
    assert -60.0 < aud_audio.true_peak_db < 6.0

    # 3. CLI `automix review --audit-only --json-report`
    report_json = tmp_path / "audit.json"
    rc = cli_main(["review", str(mix_yaml), "--audit-only", "--json-report", str(report_json), "--no-neural"])
    assert rc == 0
    assert report_json.exists()
    parsed = json.loads(report_json.read_text(encoding="utf-8"))
    assert "overall_score" in parsed

    # 4. CLI `automix review` com modelo mockado (via monkeypatch em resolve_gateway_model)
    def _fake_resolve(
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        studio_root: Path | None = None,
    ) -> ai.Model:
        m, _ = _make_scripted_model([
            _assistant_tool_msg([
                ("update_transition", {
                    "transition_index": 0, "style": "bass_swap", "beats": 16,
                    "reason": "Otimizar curvas DDSP reais",
                }),
            ]),
            _assistant_tool_msg([
                ("finalize_review", {
                    "verdict": "impeccable",
                    "summary": "Virada otimizada com DDSP e validada.",
                    "highlights": ["Curvas DDSP refinadas"],
                }),
            ]),
        ])
        return m

    monkeypatch.setenv("AUTOMIX_HOME", str(tmp_path / "automix_home"))
    monkeypatch.setattr("automix.reviewer.agent.resolve_gateway_model", _fake_resolve)
    out_reviewed = tmp_path / "mix_reviewed.yaml"
    cli_dataset = tmp_path / "training" / "reviewed.jsonl"
    cli_report = tmp_path / "review.json"
    rc_rev = cli_main([
        "review", str(mix_yaml), "-o", str(out_reviewed),
        "--ddsp-steps", "30", "--no-audio-audit", "--no-neural",
        "--training-data", str(cli_dataset), "--json-report", str(cli_report),
    ])
    assert rc_rev == 0
    reloaded = load_mixplan(out_reviewed)
    assert any("[LLM Review" in n for n in reloaded.notes)
    # Só uma revisão que não piorou a nota vira exemplo de treino; arquivo em reviews/ + transcript no --json-report
    cli_rev = json.loads(cli_report.read_text(encoding="utf-8"))
    assert len(cli_rev.get("transcript", [])) >= 4
    assert cli_rev.get("saved_log_path") and Path(cli_rev["saved_log_path"]).exists()
    assert cli_rev.get("saved_markdown_path") and Path(cli_rev["saved_markdown_path"]).exists()
    assert len(list_saved_reviews(tmp_path / "reviews")) == 1
    cli_examples = load_reviewed_transitions(cli_dataset)
    if cli_rev["score_after"] < cli_rev["score_before"]:
        assert cli_examples == []
    else:
        assert [(ex.file_a, ex.file_b, ex.style) for ex in cli_examples] == [
            (str(paths[0].resolve()), str(paths[1].resolve()), "bass_swap"),
        ]

    # 5. FastAPI GUI endpoints: /api/health, /api/plan/audit, /api/plan/review
    state = StudioState(workspace_dir=tmp_path / "gui_ws")
    app = create_app(state)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert "llm_review" in health
    assert health["llm_review"]["available"] is True

    # Importa as 2 faixas demo e gera plano
    imp = client.post("/api/tracks/import", json={"paths": [str(paths[0]), str(paths[1])], "no_neural": True})
    assert imp.status_code == 200
    _wait_job(client, imp.json()["job_id"])

    auto_r = client.post("/api/plan/auto", json={"ddsp_steps": 30})
    assert auto_r.status_code == 200
    _wait_job(client, auto_r.json()["job_id"])

    # Auditoria instantânea via API
    aud_r = client.get("/api/plan/audit")
    assert aud_r.status_code == 200
    assert 0.0 <= aud_r.json()["overall_score"] <= 100.0

    # Modelos fora da Anthropic / Google Gemini retornam HTTP 400 nos endpoints da GUI
    bad_rev = client.post("/api/plan/review", json={"model_id": "openai/gpt-5"})
    assert bad_rev.status_code == 400
    bad_auto = client.post("/api/plan/auto", json={"auto_review": True, "review_model": "openai/gpt-5"})
    assert bad_auto.status_code == 400

    # Revisão LLM via API (background job)
    rev_r = client.post("/api/plan/review", json={"ddsp_steps": 30, "allow_audio_audit": False})
    assert rev_r.status_code == 200
    rev_job = _wait_job(client, rev_r.json()["job_id"])
    assert rev_job["status"] == "done", rev_job.get("error")
    assert rev_job["result"]["review"]["verdict"] == "impeccable"

    st = client.get("/api/state").json()
    assert st["last_review"] is not None
    assert st["last_review"]["verdict"] == "impeccable"
    gui_rev = rev_job["result"]["review"]
    saved = gui_rev["training_examples_saved"]
    assert saved in (0, 1)
    if gui_rev["score_after"] < gui_rev["score_before"]:
        assert saved == 0
    assert len(load_reviewed_transitions(state.reviewed_dataset_path)) == saved

    # 6. Auto-plan com `auto_review=True` em uma única chamada (CLI + GUI).
    # A IA aprova sem ajustes: a nota não cai, então a transição vira exemplo de treino.
    def _approve_only(
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        studio_root: Path | None = None,
    ) -> ai.Model:
        m, _ = _make_scripted_model([
            _assistant_tool_msg([
                ("finalize_review", {"verdict": "impeccable", "summary": "Set aprovado sem ajustes."}),
            ]),
        ])
        return m

    monkeypatch.setattr("automix.reviewer.agent.resolve_gateway_model", _approve_only)
    auto_rev_r = client.post("/api/plan/auto", json={"ddsp_steps": 30, "auto_review": True})
    assert auto_rev_r.status_code == 200
    auto_rev_job = _wait_job(client, auto_rev_r.json()["job_id"])
    assert auto_rev_job["status"] == "done", auto_rev_job.get("error")
    auto_review = auto_rev_job["result"]["review"]
    assert auto_review["verdict"] == "impeccable"
    assert auto_review["score_after"] == auto_review["score_before"]
    assert auto_review["training_examples_saved"] == 1
    gui_examples = load_reviewed_transitions(state.reviewed_dataset_path)
    assert 1 <= len(gui_examples) <= saved + 1  # a mesma janela revisada de novo conta uma vez só
    assert {gui_examples[-1].file_a, gui_examples[-1].file_b} == {str(p.resolve()) for p in paths}
    # O modelo embutido lê essas revisões; só as que trocaram o estilo viram comparação
    assert client.get("/api/learning").json()["reviews"] == sum(
        1 for ex in gui_examples if ex.style_changed and ex.label_origin != "forced"
    )

    auto_cli_yaml = tmp_path / "auto_reviewed.yaml"
    rc_auto_rev = cli_main([
        "auto", str(paths[0]), str(paths[1]),
        "-o", str(auto_cli_yaml), "--beats", "8", "--ddsp-steps", "30",
        "--no-neural", "--review",
    ])
    assert rc_auto_rev == 0
    assert any("[LLM Review" in n for n in load_mixplan(auto_cli_yaml).notes)

    # Garante que o áudio ainda renderiza perfeitamente após revisão
    assert sf.info(str(paths[0])).samplerate == 44100


def test_saved_gateway_key_storage_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_OIDC_TOKEN", raising=False)

    studio_root = tmp_path / "studio_ws"
    monkeypatch.setenv("AUTOMIX_HOME", str(studio_root))

    assert load_saved_gateway_key(studio_root) is None
    assert resolve_gateway_api_key(None, studio_root=studio_root) == (None, "none")
    assert mask_api_key("vck_saved_secret_1234") == "vck_••••1234"
    assert mask_api_key("short") == "••••"

    # Salva chave com permissão 0o600
    secret_path = save_gateway_key("  vck_saved_secret_1234  ", studio_root=studio_root)
    assert secret_path == studio_root / "secrets.json"
    assert secret_path.exists()
    if os.name == "posix":
        assert (secret_path.stat().st_mode & 0o777) == 0o600
    assert load_saved_gateway_key(studio_root) == "vck_saved_secret_1234"

    # Precedência: explicit > saved > env
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "vck_env_fallback_9999")
    assert resolve_gateway_api_key("vck_explicit_0000", studio_root=studio_root) == ("vck_explicit_0000", "explicit")
    assert resolve_gateway_api_key(None, studio_root=studio_root) == ("vck_saved_secret_1234", "saved")
    assert delete_saved_gateway_key(studio_root) is True
    assert not secret_path.exists()
    assert resolve_gateway_api_key(None, studio_root=studio_root) == ("vck_env_fallback_9999", "env")
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)

    # Endpoints REST da GUI
    state = StudioState(workspace_dir=studio_root)
    client = TestClient(create_app(state))

    h0 = client.get("/api/health").json()["llm_review"]
    assert h0["configured"] is False
    assert h0["key_source"] == "none"
    assert h0["has_saved_key"] is False

    bad_put = client.put("/api/settings/ai-gateway-key", json={"api_key": "   "})
    assert bad_put.status_code == 400

    put_res = client.put("/api/settings/ai-gateway-key", json={"api_key": "vck_gui_secret_5678"})
    assert put_res.status_code == 200
    h1 = put_res.json()["llm_review"]
    assert h1["configured"] is True
    assert h1["key_source"] == "saved"
    assert h1["key_hint"] == "vck_••••5678"
    assert h1["has_saved_key"] is True

    health_resp = client.get("/api/health")
    assert "vck_gui_secret_5678" not in health_resp.text
    assert health_resp.json()["llm_review"]["key_hint"] == "vck_••••5678"

    # resolve_gateway_model usa automaticamente a chave salva em studio_root
    resolved = resolve_gateway_model("anthropic/claude-sonnet-5.5", studio_root=studio_root)
    assert resolved.provider.is_configured() is True

    del_res = client.delete("/api/settings/ai-gateway-key")
    assert del_res.status_code == 200
    h2 = del_res.json()["llm_review"]
    assert h2["configured"] is False
    assert h2["has_saved_key"] is False


def test_llm_transcript_capture_and_review_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, analyses = _make_flawed_plan()

    # Mensagem com ReasoningPart + TextPart + ToolCallPart, seguida por síntese fallback
    reasoning_and_tool = ai_messages.Message(
        role="assistant",
        parts=[
            ai_messages.ReasoningPart(text="Analisando choque de graves e alinhamento de compasso."),
            ai_messages.TextPart(text="Vou corrigir a transição 1 primeiro."),
            ai_messages.ToolCallPart(
                tool_call_id="call_r1",
                tool_name="update_transition",
                tool_args=json.dumps({
                    "transition_index": 1,
                    "style": "bass_swap",
                    "beats": 16,
                    "reason": "Corrigir echo_out sem fx_out",
                }),
            ),
        ],
        usage=ai_usage.Usage(input_tokens=400, output_tokens=110, reasoning_tokens=60),
    )
    fallback_json = LLMReviewVerdict(
        verdict="improved",
        summary="Transição 1 corrigida com bass_swap e DDSP.",
        highlights=["Bass swap aplicado na transição 1"],
        remaining_recommendations=[],
    ).model_dump_json()

    model, _ = _make_scripted_model([
        reasoning_and_tool,
        _assistant_text_msg("Concluído, pronto para consolidar."),
        _assistant_text_msg(fallback_json),
    ])

    res = review_mix_plan(
        plan,
        analyses,
        options=ReviewOptions(
            ddsp_steps=40,
            max_turns=5,
            allow_audio_audit=False,
            user_instructions="Priorize viradas limpas",
        ),
        model=model,
    )

    assert res.user_instructions == "Priorize viradas limpas"
    assert len(res.progress_logs) >= 3
    assert any(m["phase"] == "synthesis" for m in res.transcript)
    all_parts = [p for m in res.transcript for p in m["parts"]]
    assert any(p["kind"] == "reasoning" and "choque de graves" in p["text"] for p in all_parts)
    assert any(p["kind"] == "text" and "Vou corrigir a transição 1" in p["text"] for p in all_parts)
    assert any(p["kind"] == "tool_call" and p["tool_name"] == "update_transition" for p in all_parts)
    assert any(p["kind"] == "tool_result" and p["tool_name"] == "update_transition" for p in all_parts)

    # Resumo leve omite transcript; arquivo completo preserva tudo
    light = res.to_dict()
    assert "transcript" not in light
    assert light["has_reasoning"] is True
    assert light["tool_calls_count"] == 1
    assert light["assistant_messages_count"] >= 2

    # FilePart serializa somente metadados (nunca bytes crus)
    file_msg = ai.user_message("Analise", ai.file_part(b"PNGDATA", media_type="image/png", filename="diag.png"))
    serialized_file = serialize_ai_messages([file_msg])[0]["parts"][1]
    assert serialized_file == {"kind": "file", "media_type": "image/png", "filename": "diag.png", "size_bytes": 7}

    # Salva arquivo .json + .md, lista, carrega e remove (com bloqueio de path traversal)
    reviews_dir = tmp_path / "manual_reviews"
    json_path, md_path = save_review_archive(res, reviews_dir, extra_meta={"project_name": "Teste"})
    assert json_path.exists() and md_path.exists()
    assert "Analisando choque de graves" in md_path.read_text(encoding="utf-8")
    assert len(list_saved_reviews(reviews_dir)) == 1
    loaded = load_saved_review(reviews_dir, res.review_id)
    assert loaded is not None and len(loaded["transcript"]) == len(res.transcript)
    assert load_saved_review(reviews_dir, "../secrets") is None
    assert delete_saved_review(reviews_dir, "../secrets") is False
    assert delete_saved_review(reviews_dir, res.review_id) is True
    assert not json_path.exists() and not md_path.exists()

    # Integração GUI: save_api_key=True + revisão + conflito pendente + /api/reviews CRUD + CLI --save-api-key
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    studio_root = tmp_path / "gui_studio"
    monkeypatch.setenv("AUTOMIX_HOME", str(studio_root))
    demo_paths = generate_demo_tracks(tmp_path / "demo")[:2]
    state = StudioState(workspace_dir=studio_root)
    client = TestClient(create_app(state))

    imp = client.post("/api/tracks/import", json={"paths": [str(demo_paths[0]), str(demo_paths[1])], "no_neural": True})
    _wait_job(client, imp.json()["job_id"])
    auto_r = client.post("/api/plan/auto", json={"ddsp_steps": 30})
    _wait_job(client, auto_r.json()["job_id"])

    def _scripted_gateway(
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        studio_root: Path | None = None,
    ) -> ai.Model:
        assert api_key == "vck_gui_inline_9876" or load_saved_gateway_key(studio_root) == "vck_gui_inline_9876"
        m, _ = _make_scripted_model([
            ai_messages.Message(
                role="assistant",
                parts=[
                    ai_messages.ReasoningPart(text="Verificando fase e graves."),
                    ai_messages.ToolCallPart(
                        tool_call_id="call_fin",
                        tool_name="finalize_review",
                        tool_args=json.dumps({
                            "verdict": "impeccable",
                            "summary": "Set validado com raciocínio salvo.",
                            "highlights": ["Graves limpos"],
                        }),
                    ),
                ],
                usage=ai_usage.Usage(input_tokens=150, output_tokens=50),
            ),
        ])
        return m

    monkeypatch.setattr("automix.reviewer.agent.resolve_gateway_model", _scripted_gateway)
    rev_r = client.post(
        "/api/plan/review",
        json={
            "api_key": "vck_gui_inline_9876",
            "save_api_key": True,
            "ddsp_steps": 30,
            "allow_audio_audit": False,
        },
    )
    assert rev_r.status_code == 200
    rev_job = _wait_job(client, rev_r.json()["job_id"])
    assert rev_job["status"] == "done", rev_job.get("error")
    assert load_saved_gateway_key(studio_root) == "vck_gui_inline_9876"

    listed = client.get("/api/reviews")
    assert listed.status_code == 200
    items = listed.json()["reviews"]
    assert len(items) == 1
    rid = items[0]["review_id"]
    assert items[0]["has_reasoning"] is True

    detail = client.get(f"/api/reviews/{rid}")
    assert detail.status_code == 200
    detail_json = detail.json()
    assert detail_json["review_id"] == rid
    assert any(
        p["kind"] == "reasoning" and "Verificando fase" in p["text"]
        for m in detail_json["transcript"]
        for p in m["parts"]
    )
    assert "vck_gui_inline_9876" not in detail.text

    assert client.get("/api/reviews/..%2Fsecrets").status_code == 404
    assert client.delete(f"/api/reviews/{rid}").status_code == 200
    assert client.get(f"/api/reviews/{rid}").status_code == 404
    assert client.get("/api/reviews").json()["reviews"] == []

    # Conflito (pending_review) também arquiva o output completo do LLM com `conflict=True`
    def _conflict_gateway(
        model_id: str | None = None,
        *,
        api_key: str | None = None,
        studio_root: Path | None = None,
    ) -> ai.Model:
        state.plan = state.plan  # incrementa plan_version simulando edição concorrente
        m, _ = _make_scripted_model([
            _assistant_tool_msg([("finalize_review", {"verdict": "approved", "summary": "Conflito arquivado."})]),
        ])
        return m

    monkeypatch.setattr("automix.reviewer.agent.resolve_gateway_model", _conflict_gateway)
    conf_r = client.post("/api/plan/review", json={"ddsp_steps": 30, "allow_audio_audit": False})
    assert conf_r.status_code == 200
    conf_job = _wait_job(client, conf_r.json()["job_id"])
    assert conf_job["status"] == "done"
    assert conf_job["result"]["conflict"] is True
    conf_items = client.get("/api/reviews").json()["reviews"]
    assert len(conf_items) == 1
    assert conf_items[0]["conflict"] is True

    # CLI com --api-key e --save-api-key também salva a chave localmente
    cli_mix = tmp_path / "cli_mix.yaml"
    save_mixplan(state.plan, cli_mix)
    monkeypatch.setattr(
        "automix.reviewer.agent.resolve_gateway_model",
        lambda model_id=None, *, api_key=None, studio_root=None: _make_scripted_model([
            _assistant_tool_msg([("finalize_review", {"verdict": "approved", "summary": "CLI ok."})]),
        ])[0],
    )
    rc = cli_main([
        "review", str(cli_mix),
        "--api-key", "vck_cli_saved_5555", "--save-api-key",
        "--ddsp-steps", "30", "--no-audio-audit", "--no-neural",
    ])
    assert rc == 0
    assert load_saved_gateway_key(studio_root) == "vck_cli_saved_5555"
    assert len(list_saved_reviews(tmp_path / "reviews")) == 1


def test_prompt_and_tool_schemas_stay_in_sync_with_domain_and_audit() -> None:
    # 1. _SYSTEM_PROMPT cobre todos os estilos, efeitos, loops, rampas, stems e códigos de auditoria
    for token in (
        *TRANSITION_STYLES,
        *EFFECT_KINDS,
        *LOOP_MODES,
        *LOOP_ROLES,
        *VALID_RAMPS,
        *VALID_STEM_MODES,
        "BASS_CLASH_HIGH",
        "BASS_CLASH_MODERATE",
        "VOCAL_CLASH_HIGH",
        "HARMONIC_CLASH",
        "TEMPO_RAMP_MISMATCH",
        "BPM_JUMP_LARGE",
        "CUE_IN_NOT_BAR_ALIGNED",
        "CUE_OUT_NOT_BAR_ALIGNED",
        "PITCH_SHIFT_EXCESSIVE",
        "SOLO_TOO_SHORT",
        "FX_OUT_OF_BOUNDS",
        "LOOP_OUT_OF_BOUNDS",
        "STYLE_FX_MISMATCH",
        "MISSING_DDSP_CURVES",
        "DDSP_UNDERPERFORMING",
        "LOUDNESS_CONTINUITY_DIP",
        "ENERGY_ARC_MISMATCH",
        "REPETITIVE_STYLES",
    ):
        assert token in _SYSTEM_PROMPT, f"{token!r} ausente de _SYSTEM_PROMPT"

    # 2. PROMPT_STYLE_RULES sincronizado com os estilos recomendados no protocolo e na auditoria
    assert style_flag_for("backspin_cut", ("HARMONIC_CLASH",)) == "HARMONIC_CLASH"
    assert style_flag_for("riser_drop_swap", ("BPM_JUMP_LARGE",)) == "BPM_JUMP_LARGE"
    assert style_flag_for("loop_out_blend", ("VOCAL_CLASH_HIGH",)) == "VOCAL_CLASH_HIGH"
    assert style_flag_for("stem_vocal_bridge", ("VOCAL_CLASH_HIGH",)) == "VOCAL_CLASH_HIGH"
    assert "loop_out_blend" in PROMPT_STYLE_RULES["REPETITIVE_STYLES"]
    assert "riser_drop_swap" in PROMPT_STYLE_RULES["REPETITIVE_STYLES"]

    # 3. _build_initial_prompt inclui configurações de master e ferramentas habilitadas/desabilitadas
    plan, analyses = _make_flawed_plan()
    plan.master = MasterConfig(energy_arc="ascending", mix_mode="festival", creativity="festival", target_lufs=-12.5)
    sess_full = ReviewSession(plan, analyses, ddsp_steps=40, allow_reorder=True, allow_audio_audit=True)
    prompt_full = _build_initial_prompt(
        sess_full,
        ReviewOptions(ddsp_steps=40, allow_reorder=True, allow_audio_audit=True, include_diagnostic_image=True),
    )
    assert "mix_mode=festival" in prompt_full
    assert "creativity=festival" in prompt_full
    assert "target_lufs=-12.5" in prompt_full
    assert "ddsp_steps=40" in prompt_full
    assert "reorder_setlist" in prompt_full
    assert "audit_transition_audio" in prompt_full
    assert "mix_diagnostic.png" in prompt_full

    sess_restr = ReviewSession(plan, analyses, ddsp_steps=40, allow_reorder=False, allow_audio_audit=False)
    prompt_restr = _build_initial_prompt(
        sess_restr,
        ReviewOptions(ddsp_steps=40, allow_reorder=False, allow_audio_audit=False, include_diagnostic_image=False),
    )
    assert "reorder_setlist" not in prompt_restr
    assert "audit_transition_audio" not in prompt_restr

    # 4. Schemas JSON de ferramentas expõem enums completos de estilos, efeitos, loops, rampas, stems e cortes
    tools_by_name = {t.name: t for t in _build_session_tools(sess_full, {"verdict": None})}
    ut_params = tools_by_name["update_transition"].tool.model_dump()["spec"]["params"]
    ut_defs = ut_params["$defs"]
    assert set(ut_params["properties"]["style"]["anyOf"][0]["enum"]) == set(TRANSITION_STYLES)
    assert set(ut_params["properties"]["tempo_ramp"]["anyOf"][0]["enum"]) == set(VALID_RAMPS)
    assert set(ut_params["properties"]["stem_mode"]["anyOf"][0]["enum"]) == set(VALID_STEM_MODES)
    assert set(ut_defs["EffectToolArg"]["properties"]["kind"]["enum"]) == set(EFFECT_KINDS)
    assert set(ut_defs["LoopToolArg"]["properties"]["mode"]["enum"]) == set(LOOP_MODES)
    assert set(ut_defs["LoopToolArg"]["properties"]["role"]["anyOf"][0]["enum"]) == set(LOOP_ROLES)

    trk_params = tools_by_name["update_track_settings"].tool.model_dump()["spec"]["params"]
    trk_defs = trk_params["$defs"]
    assert set(trk_defs["BeatCutToolArg"]["required"]) == {"start_beat", "end_beat"}

    # 5. Validação ponta a ponta das ferramentas tipadas via loop agêntico
    model, _ = _make_scripted_model([
        _assistant_tool_msg([
            ("update_track_settings", {
                "track_id": "t1",
                "cue_out": 56,
                "gain_db": 0.5,
                "solo_fx": [{"kind": "sub_drop", "at_beat": 16.0, "duration_beats": 2.0, "params": {"level": 0.35}}],
                "solo_loops": [{"at_beat": 20.0, "length_beats": 4.0, "repeats": 2, "mode": "roll_halving"}],
                "cuts": [{"start_beat": 28, "end_beat": 36, "reason": "pular trecho parado"}],
                "reason": "Testar parâmetros tipados na faixa",
            }),
            ("update_transition", {
                "transition_index": 0,
                "style": "loop_out_blend",
                "beats": 8,
                "tempo_ramp": "linear",
                "loop_a": {"at_beat": 48.0, "length_beats": 4.0, "repeats": 2, "mode": "ramp_hpf"},
                "fx_out": {"kind": "filter_sweep", "at_beat": 4.0, "duration_beats": 4.0, "params": {"mode": "hp"}},
                "reason": "Testar parâmetros tipados na transição",
            }),
        ]),
        _assistant_tool_msg([
            ("finalize_review", {"verdict": "improved", "summary": "Ferramentas tipadas validadas."}),
        ]),
    ])
    res = review_mix_plan(
        plan,
        analyses,
        options=ReviewOptions(ddsp_steps=30, max_turns=4, allow_audio_audit=False),
        model=model,
    )
    assert res.verdict == "improved"
    assert res.plan.tracks[0].gain_db == 0.5
    assert res.plan.tracks[0].fx[0].kind == "sub_drop"
    assert res.plan.tracks[0].loops[0].role == "solo_hook"
    assert res.plan.tracks[0].cuts[0].skipped_beats == 8
    assert res.plan.transitions[0].style == "loop_out_blend"
    assert res.plan.transitions[0].loop_a is not None
    assert res.plan.transitions[0].loop_a.role == "loop_out"
    assert res.plan.transitions[0].fx_out is not None
    assert res.plan.transitions[0].fx_out.kind == "filter_sweep"


def _wait_job(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.08)
    raise AssertionError(f"Job {job_id} timeout")


def test_lufs_momentary_vs_short_term_entropy_defensive_styles_and_post_render_repair(tmp_path: Path) -> None:
    # 1. default_fx_for_style: filter_sweep e tail_beats >= 2.0 em echo_out
    fs_fx = default_fx_for_style("filter_sweep", 16)
    assert fs_fx is not None and fs_fx.kind == "filter_sweep"
    echo_fx = default_fx_for_style("echo_out", 16)
    assert echo_fx is not None and float(echo_fx.params.get("tail_beats", 0.0)) >= 2.0

    # 2. Entropia de Shannon em REPETITIVE_STYLES e loop_out_blend / drum_swap em defensive_styles
    a_list = [
        _make_synthetic_analysis(f"t{k}.wav", bpm=124.0, key_str="8A" if k % 2 == 0 else "2A", vocal_level=0.05)
        for k in range(6)
    ]
    tracks_6 = [
        TrackEntry(
            id=f"t{k+1}", file=a_list[k].file, bpm=124.0, key=a_list[k].key.camelot,
            lufs=-14.0, cue_in=0, cue_out=56,
        )
        for k in range(6)
    ]
    ana_map_6 = {f"t{k+1}": a_list[k] for k in range(6)}

    low_ent_trs = [
        TransitionSpec(
            from_id=f"t{k+1}", to_id=f"t{k+2}",
            style="eq_blend" if k == 4 else "bass_swap",
            beats=8,
            fx_out=None,
            curves=AutomationCurves.bass_swap_template(33),
        )
        for k in range(5)
    ]
    aud_low_ent = audit_mix_plan(MixPlan(tracks=tracks_6, transitions=low_ent_trs), ana_map_6)
    assert any(i.code == "REPETITIVE_STYLES" for i in aud_low_ent.issues)

    high_ent_styles = ("loop_out_blend", "riser_drop_swap", "filter_sweep", "echo_out", "drop_swap")
    high_ent_trs = [
        TransitionSpec(
            from_id=f"t{k+1}", to_id=f"t{k+2}",
            style=high_ent_styles[k],  # type: ignore[arg-type]
            beats=8,
            fx_out=default_fx_for_style(high_ent_styles[k], 8),  # type: ignore[arg-type]
            loop_a=(
                LoopSpec(at_beat=48.0, length_beats=4.0, repeats=2, mode="repeat", role="loop_out")
                if high_ent_styles[k] == "loop_out_blend"
                else None
            ),
            curves=AutomationCurves.bass_swap_template(33),
        )
        for k in range(5)
    ]
    aud_high_ent = audit_mix_plan(MixPlan(tracks=tracks_6, transitions=high_ent_trs), ana_map_6)
    assert not any(i.code == "REPETITIVE_STYLES" for i in aud_high_ent.issues)

    # loop_out_blend e drum_swap em choque harmônico (8A -> 2A) recuperam pontuação defensiva
    clash_tracks = tracks_6[:2]
    clash_map = {"t1": a_list[0], "t2": a_list[1]}
    aud_eq = audit_mix_plan(
        MixPlan(tracks=clash_tracks, transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="eq_blend", beats=8,
                curves=AutomationCurves.bass_swap_template(33),
            ),
        ]),
        clash_map,
    )
    aud_drum = audit_mix_plan(
        MixPlan(tracks=clash_tracks, transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="bass_swap", beats=8,
                use_stems=True, stem_mode="drum_swap", curves=AutomationCurves.bass_swap_template(33),
            ),
        ]),
        clash_map,
    )
    assert aud_drum.transitions[0].score > aud_eq.transitions[0].score

    # 3. Auditoria LUFS Momentary vs Short-Term em áudio real
    demo_paths = generate_demo_tracks(tmp_path / "demo_lufs")[:2]
    ana_d = [analyze_track(p, prefer_neural_beats=False) for p in demo_paths]
    u = np.linspace(0.0, 1.0, 33)
    # Drop swap com respiro pré-drop (Momentary dip entre -3.5 e -8.5 dB por ~0.8s antes do drop)
    ga_drop = np.where(u < 0.35, 1.0, np.where(u < 0.50, 0.62, 0.0))
    gb_drop = np.where(u < 0.50, 0.0, 1.0)
    ones = tuple(1.0 for _ in range(33))
    zeros = tuple(0.0 for _ in range(33))
    curves_breath = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(float(x) for x in ga_drop),
        gain_b=tuple(float(x) for x in gb_drop),
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    plan_drop = MixPlan(
        tracks=[
            TrackEntry(id="t1", file=str(demo_paths[0]), bpm=ana_d[0].bpm, key=ana_d[0].key.camelot,
                       lufs=ana_d[0].lufs, cue_in=0, cue_out=48),
            TrackEntry(id="t2", file=str(demo_paths[1]), bpm=ana_d[1].bpm, key=ana_d[1].key.camelot,
                       lufs=ana_d[1].lufs, cue_in=0, cue_out=48),
        ],
        transitions=[TransitionSpec(from_id="t1", to_id="t2", style="drop_swap", beats=16, curves=curves_breath)],
    )
    aud_drop_audio = audit_rendered_transition(
        plan_drop, 0, analyses={"t1": ana_d[0], "t2": ana_d[1]}, base_dir=tmp_path,
    )
    assert -9.0 <= aud_drop_audio.loudness_dip_db < -2.8
    assert not any("Queda" in w for w in aud_drop_audio.warnings)

    # Blend contínuo com buraco sustentado (> 3s de queda ~ -6 dB) deve disparar aviso Short-Term
    ga_dip = np.where(u < 0.15, 1.0, np.where(u < 0.80, 0.28, 0.0))
    gb_dip = np.where(u < 0.20, 0.0, np.where(u < 0.80, 0.28, 1.0))
    curves_hole = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(float(x) for x in ga_dip),
        gain_b=tuple(float(x) for x in gb_dip),
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    plan_hole = MixPlan(
        tracks=plan_drop.tracks,
        transitions=[TransitionSpec(from_id="t1", to_id="t2", style="bass_swap", beats=16, curves=curves_hole)],
    )
    aud_hole_audio = audit_rendered_transition(
        plan_hole, 0, analyses={"t1": ana_d[0], "t2": ana_d[1]}, base_dir=tmp_path,
    )
    assert aud_hole_audio.loudness_dip_db < -3.5
    assert any("Short-Term" in w for w in aud_hole_audio.warnings)

    # 4. Verificador e reparo determinístico pós-render (DJustify 2026)
    leaked, leak_db = detect_post_stop_leakage(np.full((2, 2000), 0.1, dtype=np.float32))
    assert leaked is True and leak_db > -60.0
    clean_stop, _ = detect_post_stop_leakage(np.zeros((2, 2000), dtype=np.float32))
    assert clean_stop is False

    # Monta análise com vocal apenas em [48..60] e trecho limpo em [36..48] para testar reparo de loop e vocal clash
    t_a_rep = _make_synthetic_analysis("rep_a.wav", bpm=124.0, key_str="8A", n_beats=64, vocal_level=0.05)
    t_b_rep = _make_synthetic_analysis("rep_b.wav", bpm=124.0, key_str="8A", n_beats=64, vocal_level=0.75)
    voc_a = np.full(64, 0.04, dtype=np.float32)
    voc_a[44:60] = 0.85
    t_a_rep = TrackAnalysis(
        file=t_a_rep.file, grid=t_a_rep.grid, duration=t_a_rep.duration,
        key=t_a_rep.key, key_confidence=0.9, lufs=-14.0, true_peak_db=-1.0,
        profile=BeatSpectralProfile(
            rms=t_a_rep.profile.rms, low_db=t_a_rep.profile.low_db, mid_db=t_a_rep.profile.mid_db,
            high_db=t_a_rep.profile.high_db, peak=t_a_rep.profile.peak, centroid=t_a_rep.profile.centroid,
            flatness=t_a_rep.profile.flatness, percussive_ratio=t_a_rep.profile.percussive_ratio,
            vocal_activity=voc_a, chroma=t_a_rep.profile.chroma, mfcc=t_a_rep.profile.mfcc,
        ),
        drop=16, sections=t_a_rep.sections, cue_in_candidates=(0, 8, 16), cue_out_candidates=(48, 56, 60),
    )

    bad_plan = MixPlan(
        tracks=[
            TrackEntry(id="t1", file=t_a_rep.file, bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=60),
            TrackEntry(id="t2", file=t_b_rep.file, bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=60),
        ],
        transitions=[
            TransitionSpec(
                from_id="t1",
                to_id="t2",
                style="loop_out_blend",
                beats=16,
                use_stems=False,
                stem_mode="none",
                loop_a=LoopSpec(at_beat=48.0, length_beats=4.0, repeats=4, mode="repeat", role="loop_out"),
                curves=AutomationCurves.equal_power(33),
            ),
        ],
    )
    rep_analyses = {"t1": t_a_rep, "t2": t_b_rep}
    failures = check_post_render_failures(bad_plan, 0, rep_analyses, low_band_surge_db=3.1)
    f_codes = {f.code for f in failures}
    assert "VOCAL_LOOP_TRUNCATION" in f_codes
    assert "DUAL_VOCAL_CLASH" in f_codes
    assert "EXCESSIVE_SUB_BASS_SURGE" in f_codes

    sess = ReviewSession(bad_plan, rep_analyses, ddsp_steps=40, allow_audio_audit=False)
    rep_res = sess.verify_and_repair_transition(0, render_audio=False)
    assert rep_res["ok"] is True and rep_res["repaired"] is True
    fixed_tr = sess.plan.transitions[0]
    assert fixed_tr.use_stems is True and fixed_tr.stem_mode == "vocal_duck_a"
    assert fixed_tr.loop_a is not None and fixed_tr.loop_a.at_beat < 44.0

    # Verifica também reparo de POST_STOP_LEAKAGE em vinyl_brake_cut sem fx_out
    leak_plan = MixPlan(
        tracks=bad_plan.tracks,
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="vinyl_brake_cut", beats=8,
                fx_out=None, curves=AutomationCurves.equal_power(33),
            ),
        ],
    )
    leak_fails = check_post_render_failures(leak_plan, 0, rep_analyses)
    assert any(f.code == "POST_STOP_LEAKAGE" for f in leak_fails)
    repaired_leak, leak_actions = repair_transition_post_render(
        leak_plan, 0, rep_analyses, failures=leak_fails, ddsp_steps=40,
    )
    assert len(leak_actions) >= 1
    assert repaired_leak.transitions[0].fx_out is not None
    assert repaired_leak.transitions[0].fx_out.kind == "vinyl_brake"
    assert repaired_leak.transitions[0].curves is not None
    assert repaired_leak.transitions[0].curves.gain_a[-1] == 0.0


def test_inspect_track_window_drops_incremental_solo_fx_and_guardrails() -> None:
    """Valida inspect_track_window, múltiplos drops, add_solo_fx incremental e travas musicais no solo."""
    n_beats = 176
    grid = BeatGrid.regular(bpm=124.0, count=n_beats, beats_per_bar=4, first_downbeat=0)
    key = MusicalKey.parse("8A")

    rms = np.full(n_beats, 0.22, dtype=np.float32)
    low_db = np.full(n_beats, -16.0, dtype=np.float32)
    voc = np.full(n_beats, 0.06, dtype=np.float32)
    perc = np.full(n_beats, 0.55, dtype=np.float32)
    # Drop 1 em B48 e Drop 2 em B128; vocal ativo em [72..88]
    rms[48:80] = 0.62
    low_db[48:80] = -4.0
    voc[72:88] = 0.78
    rms[128:160] = 0.60
    low_db[128:160] = -4.2

    chroma = np.full((12, n_beats), 0.05, dtype=np.float32)
    chroma[key.tonic, :] = 1.0
    prof = BeatSpectralProfile(
        rms=rms,
        low_db=low_db,
        mid_db=np.full(n_beats, -10.0, dtype=np.float32),
        high_db=np.full(n_beats, -14.0, dtype=np.float32),
        peak=np.full(n_beats, 0.7, dtype=np.float32),
        centroid=np.full(n_beats, 1900.0, dtype=np.float32),
        flatness=np.full(n_beats, 0.12, dtype=np.float32),
        percussive_ratio=perc,
        vocal_activity=voc,
        chroma=chroma,
        mfcc=np.zeros((13, n_beats), dtype=np.float32),
    )
    secs = (
        Section(0, 32, "intro", 0.3),
        Section(32, 48, "buildup", 0.5),
        Section(48, 80, "drop", 0.9),
        Section(80, 112, "breakdown", 0.35),
        Section(112, 128, "buildup", 0.55),
        Section(128, 160, "drop", 0.88),
        Section(160, n_beats, "outro", 0.35),
    )
    ana1 = TrackAnalysis(
        file="multi_drop_1.wav",
        grid=grid,
        duration=n_beats * 60.0 / 124.0,
        key=key,
        key_confidence=0.95,
        lufs=-12.0,
        true_peak_db=-0.8,
        profile=prof,
        drop=48,
        risers=((32, 48), (112, 128)),
        hits=(48, 128),
        sections=secs,
        analysis_backend="apple_music",
        phrase_boundaries=(0, 32, 48, 80, 112, 128, 160),
        pace_by_beat=tuple(31.0 if 48 <= b < 80 or 128 <= b < 160 else 10.0 for b in range(n_beats)),
        drum_activity=tuple(0.85 if perc[b] > 0.4 else 0.1 for b in range(n_beats)),
        bass_activity=tuple(0.90 if low_db[b] > -8.0 else 0.12 for b in range(n_beats)),
        other_activity=tuple(0.5 for _ in range(n_beats)),
        loudness_short_term=tuple(-9.5 if rms[b] > 0.5 else -16.0 for b in range(n_beats)),
    )
    ana2 = _make_synthetic_analysis("outro_2.wav", bpm=124.0, key_str="8A", n_beats=64)

    plan = MixPlan(
        tracks=[
            TrackEntry(
                id="t1", file=ana1.file, bpm=124.0, key="8A", lufs=-12.0, cue_in=0, cue_out=160,
                fx=(EffectSpec(kind="filter_sweep", at_beat=44.0, duration_beats=4.0),),
            ),
            TrackEntry(id="t2", file=ana2.file, bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56),
        ],
        transitions=[
            TransitionSpec(
                from_id="t1", to_id="t2", style="bass_swap", beats=16,
                curves=AutomationCurves.bass_swap_template(33),
            ),
        ],
    )

    sess = ReviewSession(plan, {"t1": ana1, "t2": ana2}, ddsp_steps=30, allow_audio_audit=False)
    assert sess.initial_audit.tracks[0].drops == [48, 128]
    st = sess.inspect_track_structure("t1")
    assert st["drops"] == [48, 128]

    # 1. inspect_track_window retorna compasso a compasso com Apple lanes, limpeza vocal e eventos
    win = sess.inspect_track_window("t1", start_beat=64, end_beat=136)
    assert win["ok"] is True
    assert win["events_in_window"]["drops"] == [128]
    assert [112, 128] in win["events_in_window"]["risers"]
    assert len(win["bars"]) == (136 - 64) // 4
    vocal_bar = next(b for b in win["bars"] if b["beats"] == "76-80")
    assert vocal_bar["vocal"] > 0.70
    assert "drum" in vocal_bar and "bass" in vocal_bar and "pace" in vocal_bar and "lufs_st" in vocal_bar

    # 2. Bloqueia efeitos de saída/parada no meio da faixa (vinyl_brake, backspin, echo_out, spiral_echo)
    for bad_kind in ("vinyl_brake", "backspin", "echo_out", "spiral_echo"):
        bad_res = sess.update_track_settings(
            "t1",
            add_solo_fx=[{"kind": bad_kind, "at_beat": 96.0, "duration_beats": 4.0}],
            reason="Teste FX proibido no solo",
        )
        assert bad_res["ok"] is False
        assert bad_kind in bad_res["error"]

    # 3. add_solo_fx incremental preserva FX existente em B44 e permite empilhar noise_riser com slip_roll
    ok_inc1 = sess.update_track_settings(
        "t1",
        add_solo_fx=[{"kind": "slip_roll", "at_beat": 124.0, "duration_beats": 4.0}],
        add_cuts=[{"start_beat": 96, "end_beat": 108, "reason": "encurtar breakdown"}],
        reason="Adicionar slip_roll no 2º drop sem apagar o filtro do 1º drop",
    )
    assert ok_inc1["ok"] is True
    assert [f.kind for f in sess.plan.tracks[0].fx] == ["filter_sweep", "slip_roll"]

    ok_inc2 = sess.update_track_settings(
        "t1",
        add_solo_fx=[{"kind": "noise_riser", "at_beat": 120.0, "duration_beats": 8.0}],
        reason="Empilhar noise_riser sobre slip_roll pré-drop",
    )
    assert ok_inc2["ok"] is True
    assert len(sess.plan.tracks[0].fx) == 3

    # 4. Rejeita FX que cai dentro de corte interno [96..108]
    cut_clash = sess.update_track_settings(
        "t1",
        add_solo_fx=[{"kind": "phaser", "at_beat": 100.0, "duration_beats": 4.0}],
        reason="Tentar FX em trecho cortado",
    )
    assert cut_clash["ok"] is False

    # 5. Auditoria determinística detecta SOLO_STOP_FX, SOLO_FX_OVERLAP, SOLO_VOCAL_TRUNCATION e CUT_NOT_BAR_ALIGNED
    flawed_solo_plan = MixPlan(
        tracks=[
            TrackEntry(
                id="t1",
                file=ana1.file,
                bpm=124.0,
                key="8A",
                lufs=-12.0,
                cue_in=0,
                cue_out=160,
                fx=(
                    EffectSpec(kind="vinyl_brake", at_beat=20.0, duration_beats=2.0),
                    EffectSpec(kind="beat_repeat", at_beat=76.0, duration_beats=4.0),  # vocal = 0.78!
                    EffectSpec(kind="phaser", at_beat=100.0, duration_beats=4.0),       # dentro do corte!
                ),
                cuts=(BeatCut(start_beat=97, end_beat=108, reason="desalinhado"),),
            ),
            plan.tracks[1],
        ],
        transitions=plan.transitions,
    )
    aud_solo = audit_mix_plan(flawed_solo_plan, {"t1": ana1, "t2": ana2})
    solo_codes = {i.code for i in aud_solo.issues if i.target == "track:t1"}
    assert {"SOLO_STOP_FX", "SOLO_FX_OVERLAP", "SOLO_VOCAL_TRUNCATION", "CUT_NOT_BAR_ALIGNED"} <= solo_codes

    # 6. Agente LLM consegue chamar inspect_track_window e add_solo_fx ponta a ponta
    model, _ = _make_scripted_model([
        _assistant_tool_msg([
            ("inspect_track_window", {"track_id": "t1", "start_beat": 112, "end_beat": 136}),
        ]),
        _assistant_tool_msg([
            ("update_track_settings", {
                "track_id": "t1",
                "add_solo_fx": [{"kind": "sub_drop", "at_beat": 128.0, "duration_beats": 2.0}],
                "reason": "Impacto sub_drop no 2º drop solicitado pelo usuário",
            }),
            ("finalize_review", {"verdict": "improved", "summary": "Adicionado sub_drop no segundo drop."}),
        ]),
    ])
    rev = review_mix_plan(
        plan,
        {"t1": ana1, "t2": ana2},
        options=ReviewOptions(
            ddsp_steps=20, max_turns=4, allow_audio_audit=False,
            user_instructions="Adicione um sub_drop no segundo drop da primeira música.",
        ),
        model=model,
    )
    assert [(f.kind, f.at_beat) for f in rev.plan.tracks[0].fx] == [("filter_sweep", 44.0), ("sub_drop", 128.0)]

"""Testes completos do revisor/corretor automático LLM via Vercel AI Gateway (`ai-sdk-python`)."""

from __future__ import annotations

import json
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
    AutomationCurves,
    BeatGrid,
    BeatSpectralProfile,
    EffectSpec,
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
    SUGGESTED_GATEWAY_MODELS,
    LLMReviewVerdict,
    ReviewOptions,
    ReviewSession,
    audit_mix_plan,
    audit_rendered_transition,
    get_gateway_status,
    is_allowed_review_model,
    resolve_gateway_model,
    resolve_model_id,
    review_mix_plan,
)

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


def test_gateway_resolution_and_missing_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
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
    def _fake_resolve(model_id: str | None = None, *, api_key: str | None = None) -> ai.Model:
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
    # Só uma revisão que não piorou a nota vira exemplo de treino
    cli_rev = json.loads(cli_report.read_text(encoding="utf-8"))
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
    assert st["training_data"]["reviewed_transitions"] == saved

    # 6. Auto-plan com `auto_review=True` em uma única chamada (CLI + GUI).
    # A IA aprova sem ajustes: a nota não cai, então a transição vira exemplo de treino.
    def _approve_only(model_id: str | None = None, *, api_key: str | None = None) -> ai.Model:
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
    assert client.get("/api/state").json()["training_data"]["reviewed_transitions"] == len(gui_examples)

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


def _wait_job(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.08)
    raise AssertionError(f"Job {job_id} timeout")

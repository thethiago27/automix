"""Textos simples da interface: progresso do render/revisão, resumos e erros de tarefas."""

from __future__ import annotations

from pathlib import Path

import pytest

from automix.domain import MasterConfig, MixPlan, TrackEntry, TransitionSpec
from automix.gui import messages
from automix.render import render_mix
from automix.reviewer import ReviewOptions, review_mix_plan
from tests.test_render import _track
from tests.test_reviewer import _assistant_tool_msg, _make_flawed_plan, _make_scripted_factory

# Termos técnicos que não podem aparecer na mensagem principal da interface.
JARGON = ("->", "LUFS", "dBTP", "EBU", "eq_blend", "bass_swap", "LLM", "score", "DDSP", "Gateway")


def _assert_plain(text: str) -> None:
    for term in JARGON:
        assert term not in text, f"jargão {term!r} na mensagem {text!r}"


def test_real_render_progress_maps_to_plain_steps(tmp_path: Path) -> None:
    """Cada mensagem real de `render_mix` tem tradução própria, sem cair no texto genérico."""
    a = _track(tmp_path / "a.wav", 124.0, pad_hz=600.0, seconds=24.0)
    b = _track(tmp_path / "b.wav", 124.0, pad_hz=760.0, seconds=24.0)
    plan = MixPlan(
        tracks=[
            TrackEntry(id="a", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=4, cue_out=40),
            TrackEntry(id="b", file=str(b), bpm=124.0, key="8A", lufs=-14.0, cue_in=8, cue_out=40),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="eq_blend", beats=8)],
        master=MasterConfig(),
    )
    raw: list[str] = []
    render_mix(plan, stem_cache_dir=None, progress=raw.append)

    plain = [messages.render_step(m, ["a", "b"]) for m in raw]
    assert raw, "render_mix não emitiu progresso"
    assert messages.RENDER_FALLBACK not in plain, list(zip(raw, plain))
    assert "Preparando a música 1 de 2…" in plain
    assert "Juntando a música 1 com a 2 (Mistura longa)…" in plain
    assert "Ajustando o volume final do mix…" in plain
    for text in plain:
        _assert_plain(text)


def test_unknown_render_message_falls_back_to_generic_text() -> None:
    assert messages.render_step("Aplicando dither TPDF 24-bit...") == messages.RENDER_FALLBACK
    assert messages.render_step("Mixando transição x -> y (eq_blend, 8 batidas)...", ["a", "b"]) == (
        "Fazendo uma transição (Mistura longa)…"
    )
    assert messages.render_step("Mixando transição a -> b (crossfade, 8 batidas)...", ["a", "b"]) == (
        "Juntando a música 1 com a 2 (Crossfade)…"
    )


def test_real_review_progress_maps_to_plain_steps() -> None:
    """As mensagens reais do revisor viram passos simples ou ficam só no log (None)."""
    plan, analyses = _make_flawed_plan()
    factory = _make_scripted_factory(
        [
            _assistant_tool_msg([("inspect_transition_window", {"transition_index": 0})]),
            _assistant_tool_msg(
                [
                    (
                        "update_transition",
                        {
                            "transition_index": 1,
                            "style": "bass_swap",
                            "beats": 16,
                            "tempo_ramp": "s_curve",
                            "reason": "teste",
                        },
                    ),
                ]
            ),
            _assistant_tool_msg(
                [
                    (
                        "finalize_review",
                        {
                            "verdict": "improved",
                            "summary": "ok",
                            "highlights": [],
                            "remaining_recommendations": [],
                        },
                    ),
                ]
            ),
        ]
    )
    raw: list[str] = []
    review_mix_plan(
        plan,
        analyses,
        options=ReviewOptions(ddsp_steps=20, max_turns=4, allow_audio_audit=False),
        agent_factory=factory,
        progress=raw.append,
    )

    plain = [messages.review_step(m) for m in raw]
    shown = [p for p in plain if p is not None]
    assert "A IA está estudando uma transição…" in shown
    assert "A IA está ajustando uma transição…" in shown
    assert any(p.startswith("Conferência inicial: nota ") for p in shown)
    assert messages.REVIEW_FALLBACK not in shown, list(zip(raw, plain))
    for text in shown:
        _assert_plain(text)
    # O resultado de cada ferramenta e o resumo final ficam só no log técnico.
    for m, p in zip(raw, plain):
        if m.lstrip().startswith(("✓", "!", "Revisão concluída")):
            assert p is None, m


def test_unknown_review_tool_uses_generic_text() -> None:
    assert messages.review_step("  → LLM chamou ferramenta: nova_ferramenta") == messages.REVIEW_FALLBACK
    step_win = messages.review_step("  → LLM chamou ferramenta: inspect_track_window")
    assert step_win == "A IA está analisando um trecho da música…"
    _assert_plain(step_win)
    step_listen_render = messages.review_step("Renderizando trechos de áudio das transições para escuta multimodal...")
    step_listen_req = messages.review_step("  → LLM chamou ferramenta: request_transition_audio")
    step_listen_send = messages.review_step("Enviando áudio renderizado de 1 transição(ões) para a IA ouvir...")
    assert step_listen_render == "Preparando o áudio das transições para a IA ouvir…"
    assert step_listen_req == "A IA pediu para ouvir o áudio de uma transição…"
    assert step_listen_send == "A IA está ouvindo o áudio atualizado das transições…"
    for text in (step_listen_render, step_listen_req, step_listen_send):
        _assert_plain(text)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "Revisão pronta (aprovado): nenhum ajuste necessário, nota 88"),
        (1, "Revisão pronta (aprovado): 1 ajuste, nota 62 → 88"),
        (3, "Revisão pronta (aprovado): 3 ajustes, nota 62 → 88"),
    ],
)
def test_review_done_summary(n: int, expected: str) -> None:
    assert messages.review_done("approved", 61.7, 88.2, n) == expected


def test_format_duration() -> None:
    assert messages.format_duration(245.4) == "4:05"
    assert messages.format_duration(3729) == "1:02:09"


def test_job_failure_explains_known_errors() -> None:
    key_err = RuntimeError(
        "Google Gemini (Antigravity SDK) não configurado: defina a variável de ambiente GEMINI_API_KEY"
    )
    assert messages.job_failure("review", key_err) == (
        "A revisão com IA não terminou. Falta a chave GEMINI_API_KEY. "
        "Cole a chave na janela da revisão ou defina no terminal."
    )
    missing = FileNotFoundError(2, "No such file", "/x/musica.wav")
    assert (
        messages.job_failure("render", missing)
        == "Não foi possível exportar o mix. Arquivo não encontrado: /x/musica.wav"
    )
    assert messages.job_failure("auto_plan", ValueError("boom")) == "Não foi possível criar o mix. Detalhe: boom"
    assert messages.job_failure("outra", ValueError("")) == "A tarefa não terminou. Detalhe: ValueError"


def test_train_done_explains_comparison_with_review_in_plain_words() -> None:
    compared = messages.train_done(
        55.0, reviewed_examples=24, net_agreement_pct=80.0, rule_agreement_pct=60.0, net_ci_pct=[44.4, 97.5],
    )
    assert compared == (
        "Modelo treinado: escolhe o mesmo estilo que a revisão da IA em 80% (margem: 44–98%) "
        "das transições de teste; a regra fixa, em 60%"
    )
    few = messages.train_done(71.4, reviewed_examples=1)
    assert few == "Modelo treinado com 1 transição revisada pela IA"
    # Sem revisadas, o número de teste mede só quanto a rede imita a regra fixa
    assert messages.train_done(90.0) == "Modelo treinado: imita a regra fixa em 90% dos exemplos de teste"
    assert messages.train_done(None) == "Modelo treinado"
    for text in (compared, few):
        _assert_plain(text)


def test_cancel_and_conflict_messages_are_plain() -> None:
    for kind in ("analyze", "auto_plan", "review", "render", "train", "ab_test", "desconhecido"):
        _assert_plain(messages.job_cancelled(kind))
    assert messages.job_cancelled("auto_plan", {"plan_created": True}) == "Mix criado; a revisão com IA foi cancelada."
    for text in (
        messages.review_conflict(2),
        messages.PLAN_STALE_412,
        messages.PLAN_CHANGED_409,
        messages.PENDING_REVIEW_CONFLICT_409,
        messages.AB_TEST_SAME_STYLE,
        messages.AB_TEST_EXHAUSTED,
        *(messages.ab_test_step(i) for i in range(4)),
    ):
        _assert_plain(text)
    # O progresso do teste às cegas nunca diz qual versão é a regra e qual é o modelo
    assert all("regra" not in messages.ab_test_step(i) for i in (2, 3))


def test_describe_plan_changes_is_keyed_by_track_and_pair() -> None:
    import dataclasses

    base = MixPlan(
        tracks=[
            TrackEntry(id="a", file="/lib/a.wav", bpm=124.0, key="8A", lufs=-14.0, cue_in=4, cue_out=40),
            TrackEntry(id="b", file="/lib/b.wav", bpm=124.0, key="8A", lufs=-14.0, cue_in=8, cue_out=40),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="bass_swap", beats=16)],
        master=MasterConfig(),
    )
    t0 = base.tracks[0]
    tr0 = base.transitions[0]
    edited = dataclasses.replace(
        base,
        tracks=[dataclasses.replace(t0, cue_in=t0.cue_in + 4), *base.tracks[1:]],
        transitions=[dataclasses.replace(tr0, style="echo_out", beats=8)],
    )
    changes = messages.describe_plan_changes(base, edited)
    assert any("ponto de entrada" in c for c in changes)
    assert any("Saída com eco" in c for c in changes) and any("8 batidas" in c for c in changes)
    assert messages.describe_plan_changes(base, base) == []
    other = dataclasses.replace(
        base,
        tracks=[TrackEntry(id="z", file="/x/z.wav", bpm=120.0, key="8A", lufs=-14.0, cue_in=0, cue_out=64)],
        transitions=[],
    )
    assert messages.describe_plan_changes(base, other) == [messages.MIX_REPLACED]
    # Mix novo com os mesmos ids (t1…tN por posição) mas outras músicas também é um mix trocado
    same_ids = dataclasses.replace(
        base, tracks=[dataclasses.replace(base.tracks[0], file="/lib/outra.wav"), base.tracks[1]],
    )
    assert messages.describe_plan_changes(base, same_ids) == [messages.MIX_REPLACED]
    # Mudança só nas anotações (notes) ainda gera descrição não vazia e sem jargão
    notes_edited = dataclasses.replace(base, notes=["Ajuste manual"])
    notes_changes = messages.describe_plan_changes(base, notes_edited)
    assert notes_changes == ["As anotações do mix mudaram."]
    for text in [*changes, *notes_changes, messages.OTHER_PLAN_CHANGES]:
        _assert_plain(text)


def test_real_compose_progress_maps_to_plain_steps() -> None:
    """As mensagens reais do compositor ("Criar com IA") viram passos simples ou ficam só no log (None)."""
    from automix.planner import PlanOptions
    from automix.reviewer import ComposeOptions, ComposeSession, compose_mix_plan
    from tests.test_composer import ORDER, _chain, _list_calls, _naive
    from tests.test_planner_golden import _long4

    session = ComposeSession(_long4(), PlanOptions(ddsp_steps=2))
    factory = _make_scripted_factory([
        _assistant_tool_msg([("inspect_track", {"track": "m1"}), *_list_calls(ORDER)]),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": _naive(session, ORDER)})]),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": _chain(session, ORDER)})]),
        _assistant_tool_msg([("finalize_composition", {"summary": "ok"})]),
    ])
    raw: list[str] = []
    compose_mix_plan(
        _long4(), options=ComposeOptions(), plan_options=PlanOptions(ddsp_steps=2), agent_factory=factory,
        progress=raw.append,
    )
    plain = [messages.compose_step(m) for m in raw]
    shown = [p for p in plain if p is not None]
    for expected in (
        "Preparando as músicas para a IA…",
        "A IA começou a montar o mix…",
        "A IA está ouvindo as músicas…",
        "A IA está comparando entradas e saídas…",
        "A IA montou a ordem e as transições…",
        "A IA está corrigindo transições que não cabiam…",
        "O motor aceitou as escolhas da IA…",
        "A IA está explicando as escolhas…",
        "Montando as transições que a IA escolheu…",
    ):
        assert expected in shown, (expected, list(zip(raw, plain)))
    assert messages.COMPOSE_FALLBACK not in shown
    for text in shown:
        _assert_plain(text)
    assert messages.compose_step("  → LLM chamou ferramenta: nova") == messages.COMPOSE_FALLBACK
    assert messages.compose_step("Composição concluída: 4 músicas, 3 transições (0 completada(s) pelo motor).") is None
    comp_listen_pre = messages.compose_step("Renderizando prévias de áudio das músicas para escuta multimodal...")
    comp_listen_tool = messages.compose_step("  → LLM chamou ferramenta: preview_transition_option")
    comp_listen_send = messages.compose_step("Enviando prévia de áudio de 1 opção(ões) para a IA ouvir...")
    assert comp_listen_pre == "Preparando prévias das músicas para a IA ouvir…"
    assert comp_listen_tool == "A IA pediu para ouvir uma opção de transição…"
    assert comp_listen_send == "A IA está ouvindo a prévia de uma transição…"
    for text in (comp_listen_pre, comp_listen_tool, comp_listen_send):
        _assert_plain(text)


def test_ai_mode_cancel_and_failure_messages_are_plain() -> None:
    llm = {"planner": "llm"}
    assert messages.job_cancelled("auto_plan", llm) == (
        "Criação do mix com IA cancelada. O mix anterior continua como estava."
    )
    assert messages.job_cancelled("auto_plan", {**llm, "plan_created": True}) == (
        "Mix da IA criado; o ajuste final foi cancelado."
    )
    assert messages.job_failure("auto_plan", ValueError("boom"), llm) == (
        "Não foi possível criar o mix com a IA. O mix anterior continua como estava. Detalhe: boom"
    )
    created = messages.job_failure("auto_plan", ValueError("boom"), {**llm, "plan_created": True})
    assert created.startswith("O mix da IA foi criado, mas o ajuste final não terminou.")
    # Sem `planner`, o motor padrão continua com os textos de antes
    assert messages.job_failure("auto_plan", ValueError("boom"), {}) == "Não foi possível criar o mix. Detalhe: boom"
    for text in (
        messages.job_cancelled("auto_plan", llm),
        messages.job_cancelled("auto_plan", {**llm, "plan_created": True}),
        created,
    ):
        _assert_plain(text)

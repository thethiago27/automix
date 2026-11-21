"""Textos simples da interface: progresso do render/revisão, resumos e erros de tarefas."""

from __future__ import annotations

from pathlib import Path

import pytest

from automix.domain import MasterConfig, MixPlan, TrackEntry, TransitionSpec
from automix.gui import messages
from automix.render import render_mix
from automix.reviewer import ReviewOptions, review_mix_plan
from tests.test_render import _track
from tests.test_reviewer import _assistant_tool_msg, _make_flawed_plan, _make_scripted_model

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


def test_real_review_progress_maps_to_plain_steps() -> None:
    """As mensagens reais do revisor viram passos simples ou ficam só no log (None)."""
    plan, analyses = _make_flawed_plan()
    model, _ = _make_scripted_model(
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
        model=model,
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
    key_err = RuntimeError("Vercel AI Gateway não configurado: defina a variável de ambiente AI_GATEWAY_API_KEY")
    assert messages.job_failure("review", key_err) == (
        "A revisão com IA não terminou. Falta a chave AI_GATEWAY_API_KEY. "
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
    compared = messages.train_done(55.0, reviewed_examples=24, net_agreement_pct=80.0, rule_agreement_pct=60.0)
    assert compared == (
        "Modelo treinado: escolhe o mesmo estilo que a revisão da IA em 80% "
        "das transições de teste (a regra fixa escolhe em 60%)"
    )
    few = messages.train_done(71.4, reviewed_examples=1)
    assert few == "Modelo treinado com 1 transição revisada pela IA: acerta o estilo em 71% dos exemplos"
    assert messages.train_done(90.0) == "Modelo treinado: acerta o estilo em 90% dos exemplos"
    for text in (compared, few):
        _assert_plain(text)

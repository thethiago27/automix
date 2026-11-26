"""Modo "Criar com IA": sessão de composição (sem rede) e o agente compositor com um provedor roteirizado."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from automix.analysis import analyze_track
from automix.cancellation import OperationCancelled
from automix.gui.state import generate_demo_tracks
from automix.planner import PlanOptions
from automix.reviewer import render_library_track_previews
from automix.reviewer.compose_session import ComposeFailed, ComposeSession
from automix.reviewer.composer import compose_mix_plan
from automix.reviewer.models import ComposeOptions
from tests.test_planner_golden import _long4
from tests.test_reviewer import _assistant_text_msg, _assistant_tool_msg, _make_scripted_factory

ORDER = ["m1", "m2", "m3", "m4"]


def _chain(session: ComposeSession, order: list[str], *, style_override: dict[int, str] | None = None) -> list[dict]:
    """Escolhas viáveis em cadeia: em cada par, a primeira opção cuja exigência de A livre é atendida."""
    a_free = int(session.aliases[order[0]].cue_in_candidates[0])
    picks: list[dict[str, Any]] = []
    for k, (x, y) in enumerate(zip(order, order[1:])):
        opts = session.list_transition_options(x, y)["options"]
        o = next(o for o in opts if o["a_free_by_beat"] >= a_free)
        style = (style_override or {}).get(k, o["automix_style"])
        assert style not in o.get("not_allowed", [])
        picks.append({"option_id": o["id"], "style": style, "mashup": False, "reason": "teste"})
        a_free = o["b_free_from_beat"]
    return picks


def _naive(session: ComposeSession, order: list[str]) -> list[dict]:
    """A primeira opção de cada par, sem olhar a cadeia (costuma não caber)."""
    return [
        {"option_id": session.list_transition_options(x, y)["options"][0]["id"], "style": "bass_swap"}
        for x, y in zip(order, order[1:])
    ]


def _session(**kw: Any) -> ComposeSession:
    return ComposeSession(_long4(), PlanOptions(ddsp_steps=2, **kw))


# --- Sessão (determinística) ---


def test_options_respect_fixed_length_loops_and_stems() -> None:
    s = _session(transition_beats=16, allow_loops=False)
    res = s.list_transition_options("m1", "m2")
    assert res["options"] and all(o["beats"] == 16 for o in res["options"])
    for o in res["options"]:
        assert "loop_out_blend" in o["not_allowed"]
        assert "stem_vocal_bridge" in o["not_allowed"]  # sem Demucs e sem stems pedidos
        assert "mashup_possible" not in o  # sem separação neural, o prompt já diz que não há mashup
        assert o["b_free_from_beat"] == int(o["b_in"].rsplit("batida ", 1)[1].rstrip(")")) + o["beats"]
    auto = _session().list_transition_options("m1", "m2")
    assert {o["beats"] for o in auto["options"]} >= {8, 16, 32}
    assert auto["suggested_beats"] in {o["beats"] for o in auto["options"]}


def test_option_ids_are_stable_and_unknown_tracks_are_refused() -> None:
    s1, s2 = _session(), _session()
    ids1 = [o["id"] for o in s1.list_transition_options("m2", "m3")["options"]]
    ids2 = [o["id"] for o in s2.list_transition_options("m2", "m3")["options"]]
    assert ids1 == ids2 and all(i.startswith("m2>m3#") for i in ids1)
    with pytest.raises(ValueError, match="não existe"):
        s1.list_transition_options("m1", "m9")


def test_submit_refuses_bad_orders_ids_pairs_and_styles() -> None:
    s = _session()
    picks = _chain(s, ORDER)
    bad_order = s.submit(["m1", "m1", "m2", "m3"], picks)
    assert not bad_order["ok"] and bad_order["errors"][0]["duplicated"] == ["m1"]
    assert s.last_submission is None

    wrong = [dict(p) for p in picks]
    wrong[0]["option_id"] = "m9>m1#16.1"
    wrong[1]["option_id"] = picks[2]["option_id"]  # opção de outro par
    wrong[2]["style"] = "nao_existe"
    res = s.submit(ORDER, wrong)
    msgs = {e["index"]: e["message"] for e in res["errors"]}
    assert "desconhecida" in msgs[0] and "é do par m3->m4" in msgs[1] and "não permitido" in msgs[2]

    assert not s.submit(ORDER, picks[:2])["ok"]  # falta uma transição


def test_infeasible_pick_points_to_options_that_fit() -> None:
    s = _session()
    picks = _naive(s, ORDER)
    for _ in range(4):
        res = s.submit(ORDER, picks)
        if res["ok"]:
            break
        for err in res["errors"]:
            assert err["index"] is not None and "nearest_feasible_options" in err
            near = err["nearest_feasible_options"]
            assert near and all(o["a_free_by_beat"] >= err["a_free_beat"] for o in near)
            picks[err["index"]] = {"option_id": near[0]["id"], "style": "bass_swap"}
    assert res["ok"], res
    prev = res["preview"]
    assert len(prev["transitions"]) == 3 and prev["estimated_duration"]
    assert len(prev["target_energy_by_position"]) == 4


def test_first_track_start_must_be_one_of_its_points() -> None:
    s = _session()
    picks = _chain(s, ORDER)
    res = s.submit(ORDER, picks, first_track_start_beat=3)
    assert not res["ok"] and "só pode entrar" in res["errors"][0]["message"]


def test_build_uses_the_last_valid_submission() -> None:
    s = _session()
    good = _chain(s, ORDER, style_override={1: "echo_out"})
    assert s.submit(ORDER, good)["ok"]
    assert not s.submit(ORDER, _naive(s, ORDER))["ok"]  # tentativa posterior que não coube
    plan, fallbacks, missing = s.build()
    assert fallbacks == [] and missing == []
    assert plan.transitions[1].style == "echo_out"
    assert [t.file for t in plan.tracks] == [s.aliases[x].file for x in ORDER]
    assert all(tr.metrics["style_from_llm"] == 1.0 for tr in plan.transitions)


def test_build_without_any_order_fails() -> None:
    with pytest.raises(ComposeFailed):
        _session().build()


# --- Agente com provedor roteirizado ---


def _list_calls(order: list[str]) -> list[tuple[str, dict[str, Any]]]:
    return [("list_transition_options", {"from_track": x, "to_track": y}) for x, y in zip(order, order[1:])]


def _compose(responses, *, max_turns: int = 8, should_cancel=None, agent_factory=None):
    factory = agent_factory or _make_scripted_factory(responses)
    return compose_mix_plan(
        _long4(),
        options=ComposeOptions(max_turns=max_turns, user_instructions="mais energia no fim"),
        plan_options=PlanOptions(ddsp_steps=2),
        agent_factory=factory,
        should_cancel=should_cancel,
    )


def test_agent_composes_a_mix_with_its_own_order_and_styles() -> None:
    order = ["m2", "m1", "m3", "m4"]
    picks = _chain(_session(), order, style_override={0: "echo_out"})
    factory = _make_scripted_factory([
        _assistant_tool_msg(_list_calls(order)),
        _assistant_tool_msg([("submit_mix", {"order": order, "transitions": picks})]),
        _assistant_tool_msg([("finalize_composition", {
            "summary": "Começa no m2 e sobe até o m4.", "highlights": ["echo na primeira virada"],
        })]),
    ])
    res = _compose([], agent_factory=factory)
    files = {f"m{i + 1}": a.file for i, a in enumerate(_long4())}
    assert res.order == [files[x] for x in order]
    assert res.plan.transitions[0].style == "echo_out"
    assert res.summary == "Começa no m2 e sobe até o m4." and res.highlights == ["echo na primeira virada"]
    assert len(res.choices) == 3 and res.engine_filled == [] and res.submissions == 1
    assert any(n.startswith("[IA · ") and "Mix composto pela IA" in n for n in res.plan.notes)
    assert res.plan.notes[0].startswith("Setlist escolhido pela IA")
    assert res.turns_used == 3 and res.usage["input_tokens"] > 0
    assert all(m.get("phase") == "compose" for m in res.transcript)
    assert factory.calls[0]["tool_names"] == [
        "inspect_track", "list_transition_options", "submit_mix", "finalize_composition",
    ]
    res.plan.validate()


def test_agent_without_finalize_keeps_a_valid_submission() -> None:
    picks = _chain(_session(), ORDER)
    res = _compose([
        _assistant_tool_msg(_list_calls(ORDER)),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": picks})]),
        _assistant_text_msg("Set pronto, do mais calmo ao mais forte."),
    ])
    assert res.summary == "Set pronto, do mais calmo ao mais forte."
    assert res.engine_filled == []


def test_agent_that_never_sends_a_valid_order_fails_with_the_transcript() -> None:
    with pytest.raises(ComposeFailed) as err:
        _compose([
            _assistant_tool_msg([("submit_mix", {"order": ["m1", "m2"], "transitions": []})]),
            _assistant_text_msg("Não consegui."),
        ])
    details = err.value.details  # type: ignore[attr-defined]
    assert details["submissions"] == 1 and details["transcript"] and details["last_text"] == "Não consegui."


def test_out_of_turns_with_an_infeasible_pick_lets_the_engine_fill_it() -> None:
    s = _session()
    picks = _naive(s, ORDER)
    first = s.submit(ORDER, picks)
    assert not first["ok"]
    bad = {e["index"] for e in first["errors"]}
    res = _compose([
        _assistant_tool_msg(_list_calls(ORDER)),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": picks})]),
    ], max_turns=2)
    assert {f["index"] for f in res.engine_filled} == bad
    assert any(n.startswith("[IA] O motor completou a transição") for n in res.plan.notes)
    res.plan.validate()


def test_cancel_during_composition_raises() -> None:
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(OperationCancelled):
        _compose([
            _assistant_tool_msg(_list_calls(ORDER)),
            _assistant_text_msg("..."),
        ], should_cancel=cancel)


def test_model_resolution_goes_through_the_reviewer_module(monkeypatch: pytest.MonkeyPatch) -> None:
    picks = _chain(_session(), ORDER)
    factory = _make_scripted_factory([
        _assistant_tool_msg(_list_calls(ORDER)),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": picks})]),
        _assistant_tool_msg([("finalize_composition", {"summary": "ok"})]),
    ])
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", factory)
    res = compose_mix_plan(_long4(), options=ComposeOptions(), plan_options=PlanOptions(ddsp_steps=2))
    assert res.summary == "ok"


def test_composer_multimodal_audio_listening_and_option_preview(tmp_path: Path) -> None:
    """No modo Criar com IA com escuta real, o compositor ouve prévias das faixas e pré-ouve opções candidatas."""
    paths = generate_demo_tracks(tmp_path / "demo_comp")[:2]
    analyses = [analyze_track(p, prefer_neural_beats=False) for p in paths]
    opts = PlanOptions(ddsp_steps=10, base_dir=tmp_path)

    # 1. Prévias curtas da biblioteca geram TrackAudioClip válidos
    pre_sess = ComposeSession(analyses, opts)
    track_clips = render_library_track_previews(pre_sess.aliases, base_dir=tmp_path, duration_seconds=4.0)
    assert len(track_clips) == 2
    assert [c.alias for c in track_clips] == ["m1", "m2"]
    assert all(c.mime_type in ("audio/mp3", "audio/wav") and len(c.data) > 500 for c in track_clips)

    # Descobre o primeiro option_id determinístico para m1 -> m2
    opt_list = pre_sess.list_transition_options("m1", "m2")["options"]
    first_opt = opt_list[0]
    preview_style = next(
        s for s in ("filter_sweep", "bass_swap", "eq_blend", "echo_out") if s not in first_opt.get("not_allowed", [])
    )

    factory = _make_scripted_factory([
        _assistant_tool_msg([("list_transition_options", {"from_track": "m1", "to_track": "m2"})]),
        _assistant_tool_msg([
            ("preview_transition_option", {
                "option_id": first_opt["id"],
                "style": preview_style,
                "lead_seconds": 1.5,
            }),
        ]),
        _assistant_text_msg("Aguardando o áudio da opção candidata para ouvir."),
        # Segunda chamada `agent.chat` na mesma sessão entrega o áudio renderizado da opção candidata
        _assistant_tool_msg([
            ("submit_mix", {
                "order": ["m1", "m2"],
                "transitions": [{"option_id": first_opt["id"], "style": preview_style, "reason": "aprovado de ouvido"}],
            }),
        ]),
        _assistant_tool_msg([
            ("finalize_composition", {
                "summary": "Ordem e virada validadas de ouvido.",
                "highlights": ["Pré-escuta da virada m1→m2 aprovada"],
            }),
        ]),
    ])

    logs: list[str] = []
    res = compose_mix_plan(
        analyses,
        options=ComposeOptions(max_turns=8, include_audio_listen=True),
        plan_options=opts,
        agent_factory=factory,
        progress=logs.append,
    )

    assert res.summary == "Ordem e virada validadas de ouvido."
    assert res.plan.transitions[0].style == preview_style
    assert len(factory.calls) == 1
    assert "preview_transition_option" in factory.calls[0]["tool_names"]
    # Duas chamadas `agent.chat`: inicial (2 prévias de faixas) + follow-up (1 prévia de transição candidata)
    assert factory.calls[0]["chat_calls"] == 2
    assert len(factory.calls[0]["audio_attachments"]) == 2
    assert len(factory.calls[0]["audio_attachments"][0]) == 2
    assert len(factory.calls[0]["audio_attachments"][1]) == 1
    assert preview_style in (factory.calls[0]["audio_attachments"][1][0].description or "")
    file_parts = [p for m in res.transcript for p in m["parts"] if p.get("kind") == "file"]
    assert len(file_parts) == 3
    assert all(p["media_type"] in ("audio/mp3", "audio/wav") and p["size_bytes"] > 500 for p in file_parts)
    assert any("Renderizando prévias de áudio" in line for line in logs)
    assert any("Enviando prévia de áudio" in line for line in logs)
    res.plan.validate()

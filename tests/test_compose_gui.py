"""Modo "Criar com IA" pela API do estúdio: compor → salvar → ajustar → aprender (modelo roteirizado, sem rede)."""

from __future__ import annotations

import dataclasses
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.antigravity import LocalAgentConfig

from automix.cancellation import raise_if_cancelled
from automix.gui import StudioState, create_app
from automix.gui import server as server_mod
from automix.ml import load_reviewed_transitions
from automix.planner import PlanOptions
from automix.planner.auto import engine_style_for_window
from automix.reviewer import load_saved_gemini_key
from automix.reviewer.compose_session import ComposeSession
from tests.test_composer import _chain
from tests.test_concurrency import _wait_job
from tests.test_ml_and_planner import _make_structured_long_track
from tests.test_reviewer import _assistant_text_msg, _assistant_tool_msg, _make_scripted_factory

ORDER = ["m3", "m1", "m2", "m4"]


def _studio(tmp_path: Path) -> tuple[StudioState, TestClient, list]:
    state = StudioState(workspace_dir=tmp_path / "home")
    analyses = [
        _make_structured_long_track(str(tmp_path / "w1.wav"), 124.0, "8A", 0.55, n_beats=224),
        _make_structured_long_track(str(tmp_path / "w2.wav"), 124.5, "8A", 0.62, n_beats=224, drop_at=72,
                                    second_drop=152),
        _make_structured_long_track(str(tmp_path / "w3.wav"), 125.0, "9A", 0.70, n_beats=224, drop_at=56,
                                    second_drop=136),
        _make_structured_long_track(str(tmp_path / "w4.wav"), 125.5, "9A", 0.78, n_beats=224),
    ]
    for ana in analyses:
        state.upsert_track(Path(ana.file), ana)
    return state, TestClient(create_app(state)), analyses


def _picks(analyses: list, *, swap_first: bool = True) -> tuple[list[dict[str, Any]], str, str]:
    """Escolhas viáveis para `ORDER`; a primeira com um estilo diferente do que o AutoMix escolheria."""
    session = ComposeSession(analyses, PlanOptions())
    base = _chain(session, ORDER)
    first = session.options[base[0]["option_id"]]
    other = next(s for s in first.allowed_styles if s != first.automix_style and s != "loop_out_blend")
    if swap_first:
        base[0]["style"] = other
    return base, first.automix_style, other


def _list_calls() -> list[tuple[str, dict[str, Any]]]:
    return [("list_transition_options", {"from_track": x, "to_track": y}) for x, y in zip(ORDER, ORDER[1:])]


def _compose_script(picks: list[dict[str, Any]]) -> list:
    return [
        _assistant_tool_msg(_list_calls()),
        _assistant_tool_msg([("submit_mix", {"order": ORDER, "transitions": picks})]),
        _assistant_tool_msg([("finalize_composition", {"summary": "Abre no m3 e cresce até o m4."})]),
    ]


def _approve_script() -> list:
    return [_assistant_tool_msg([("finalize_review", {"verdict": "approved", "summary": "Sem ajustes."})])]


class _Agents:
    """Devolve um agente roteirizado por chamada a `create_antigravity_agent`: compor, depois revisar."""

    def __init__(self, *scripts: list) -> None:
        self.scripts = list(scripts)
        self.calls = 0

    def __call__(self, config: LocalAgentConfig) -> Any:
        self.calls += 1
        return _make_scripted_factory(self.scripts.pop(0))(config)


def test_create_with_ai_composes_polishes_archives_and_teaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client, analyses = _studio(tmp_path)
    picks, automix_style, ai_style = _picks(analyses)
    agents = _Agents(_compose_script(picks), _approve_script())
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", agents)

    body = {"planner": "llm", "ddsp_steps": 10, "review_instructions": "suba aos poucos"}
    r = client.post("/api/plan/auto", json=body)
    assert r.status_code == 200
    job = _wait_job(client, r.json()["job_id"], timeout=90)
    assert job["status"] == "done", job.get("error")
    assert agents.calls == 2
    assert job["message"].startswith("Mix criado e ajustado pela IA")

    files = {f"m{i + 1}": a.file for i, a in enumerate(analyses)}
    plan = state.plan
    assert [Path(t.file).name for t in plan.tracks] == [Path(files[x]).name for x in ORDER]
    assert plan.transitions[0].style == ai_style
    assert plan.transitions[0].metrics["style_from_llm"] == 1.0
    assert any(n.startswith("[IA · ") for n in plan.notes)
    assert all(t.analysis is None or t.analysis.endswith(".json") for t in plan.tracks)

    last = client.get("/api/state").json()["last_review"]
    assert last["composition"]["summary"] == "Abre no m3 e cresce até o m4."
    assert "transcript" not in last["composition"]
    assert job["result"]["composition"]["order"]

    # Tudo o que o LLM produziu vai para reviews/: a composição junto com a revisão
    reviews = sorted((state.workspace_dir / "reviews").glob("*.json"))
    archive = json.loads(reviews[-1].read_text(encoding="utf-8"))
    assert archive["composition"]["transcript"]
    assert "Como a IA montou o mix" in reviews[-1].with_suffix(".md").read_text(encoding="utf-8")

    # Sinal fraco: uma linha por transição final, comparada com o que o AutoMix escolheria na mesma janela
    rows = load_reviewed_transitions(state.reviewed_dataset_path)
    assert rows and all(row.source == "llm_compose" for row in rows)
    first = next(row for row in rows if Path(row.file_a).name == Path(files[ORDER[0]]).name)
    assert first.style == ai_style and first.original_style == automix_style and first.label_origin == "free"
    ea, eb = plan.tracks[0], plan.tracks[1]
    style_now, _ = engine_style_for_window(
        analyses[2], analyses[0], ea.cue_out, eb.cue_in, plan.transitions[0].beats, options=PlanOptions(),
        shift_a=ea.pitch_shift_semitones, shift_b=eb.pitch_shift_semitones,
    )
    assert style_now == automix_style
    # O modelo embutido passa a contar com essas linhas no próximo reajuste (voto, troca exportada ou reabrir)
    state.style_learner.refit(analyses)
    learning = client.get("/api/learning").json()
    assert learning["reviews"] == sum(1 for row in rows if row.style_changed)


def test_ai_mode_validates_the_model_and_saves_the_typed_key(tmp_path: Path) -> None:
    state, client, _ = _studio(tmp_path)
    bad = client.post("/api/plan/auto", json={"planner": "llm", "review_model": "openai/gpt-5"})
    assert bad.status_code == 400

    gate = threading.Event()

    def _blocked_compose(*args: Any, should_cancel: Any = None, **kwargs: Any):
        assert gate.wait(10)
        raise_if_cancelled(should_cancel)
        raise RuntimeError("não deveria chegar aqui")

    import automix.gui.server as srv

    orig = srv.compose_mix_plan
    srv.compose_mix_plan = _blocked_compose  # type: ignore[assignment]
    try:
        r = client.post("/api/plan/auto", json={
            "planner": "llm", "review_api_key": "AIza_teste_123456", "save_review_api_key": True,
        })
        assert r.status_code == 200
        assert load_saved_gemini_key(studio_root=state.studio_root) == "AIza_teste_123456"
        before = state.plan
        assert client.post(f"/api/jobs/{r.json()['job_id']}/cancel").status_code == 200
        gate.set()
        job = _wait_job(client, r.json()["job_id"])
    finally:
        srv.compose_mix_plan = orig  # type: ignore[assignment]
    assert job["status"] == "cancelled"
    assert job["message"] == "Criação do mix com IA cancelada. O mix anterior continua como estava."
    assert state.plan is before


def test_composition_without_a_valid_order_fails_and_keeps_the_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client, _ = _studio(tmp_path)
    agents = _Agents([
        _assistant_tool_msg([("submit_mix", {"order": ["m1"], "transitions": []})]),
        _assistant_text_msg("Desisto."),
    ])
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", agents)
    job = _wait_job(client, client.post("/api/plan/auto", json={"planner": "llm"}).json()["job_id"])
    assert job["status"] == "error"
    assert job["message"].startswith("Não foi possível criar o mix com a IA. O mix anterior continua como estava.")
    assert state.plan is None
    assert list((state.workspace_dir / "reviews").glob("*_composicao.json"))


def test_user_edit_during_the_polish_keeps_it_pending_with_deferred_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client, analyses = _studio(tmp_path)
    picks, _, _ = _picks(analyses)
    started, release = threading.Event(), threading.Event()
    real_review = server_mod.review_mix_plan

    def _gated_review(*args: Any, **kwargs: Any):
        started.set()
        assert release.wait(20)
        return real_review(*args, **kwargs)

    monkeypatch.setattr(server_mod, "review_mix_plan", _gated_review)
    agents = _Agents(_compose_script(picks), _approve_script())
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", agents)
    jid = client.post("/api/plan/auto", json={"planner": "llm", "ddsp_steps": 10}).json()["job_id"]
    assert started.wait(60)
    assert client.put("/api/plan/transitions/1", json={"beats": 8}).status_code == 200
    release.set()
    job = _wait_job(client, jid, timeout=60)
    assert job["status"] == "done" and job["result"]["conflict"] is True
    assert load_reviewed_transitions(state.reviewed_dataset_path) == []
    assert all(ex["source"] == "llm_compose" for ex in state.pending_review["training_examples"])
    assert client.post("/api/plan/review/pending/apply", json={"overwrite": True}).status_code == 200
    rows = load_reviewed_transitions(state.reviewed_dataset_path)
    assert rows and all(row.source == "llm_compose" for row in rows)


def test_cli_auto_with_the_llm_planner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import automix.cli as cli_mod
    from automix.io import load_mixplan

    paths = [tmp_path / f"w{i}.wav" for i in range(1, 5)]
    for p in paths:
        p.write_bytes(b"")
    _, _, analyses = _studio(tmp_path / "lib")
    analyses = [dataclasses.replace(a, file=str(p.resolve())) for a, p in zip(analyses, paths)]
    by_path = {a.file: a for a in analyses}
    monkeypatch.setattr(
        cli_mod, "analyze_or_load",
        lambda p, **kw: (by_path[str(Path(p).resolve())], Path(p).with_suffix(".analysis.json")),
    )
    picks, automix_style, ai_style = _picks(analyses)
    agents = _Agents(_compose_script(picks), _approve_script())
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", agents)
    out = tmp_path / "mix.yaml"
    dataset = tmp_path / "training.jsonl"
    rc = cli_mod.main([
        "auto", *map(str, paths), "-o", str(out), "--planner", "llm", "--ddsp-steps", "4",
        "--training-data", str(dataset),
    ])
    assert rc == 0
    plan = load_mixplan(out)
    assert [Path(t.file).name for t in plan.tracks] == [paths[int(x[1:]) - 1].name for x in ORDER]
    assert plan.transitions[0].style == ai_style
    assert any(n.startswith("[IA · ") for n in plan.notes) and any("[LLM Review" in n for n in plan.notes)
    rows = load_reviewed_transitions(dataset)
    assert rows and all(r.source == "llm_compose" for r in rows)
    assert any(r.style == ai_style and r.original_style == automix_style for r in rows)
    archive = json.loads(next((tmp_path / "reviews").glob("*.json")).read_text(encoding="utf-8"))
    assert archive["composition"]["choices"]


def test_cli_llm_planner_failure_returns_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import automix.cli as cli_mod

    paths = [tmp_path / f"w{i}.wav" for i in range(1, 3)]
    for p in paths:
        p.write_bytes(b"")
    _, _, analyses = _studio(tmp_path / "lib")
    by_path = {str(p.resolve()): dataclasses.replace(a, file=str(p.resolve())) for a, p in zip(analyses, paths)}
    monkeypatch.setattr(
        cli_mod, "analyze_or_load",
        lambda p, **kw: (by_path[str(Path(p).resolve())], Path(p).with_suffix(".analysis.json")),
    )
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", _Agents([_assistant_text_msg("não sei")]))
    rc = cli_mod.main(["auto", *map(str, paths), "-o", str(tmp_path / "mix.yaml"), "--planner", "llm"])
    assert rc == 1
    assert not (tmp_path / "mix.yaml").exists()
    assert list((tmp_path / "reviews").glob("*_composicao.json"))


def test_cancel_during_the_polish_keeps_the_ai_mix_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client, analyses = _studio(tmp_path)
    picks, _, _ = _picks(analyses)
    started, release = threading.Event(), threading.Event()

    def _gated_review(*args: Any, should_cancel: Any = None, **kwargs: Any):
        started.set()
        assert release.wait(20)
        raise_if_cancelled(should_cancel)
        raise AssertionError("o cancelamento deveria ter parado a revisão")

    monkeypatch.setattr(server_mod, "review_mix_plan", _gated_review)
    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", _Agents(_compose_script(picks)))
    jid = client.post("/api/plan/auto", json={"planner": "llm", "ddsp_steps": 10}).json()["job_id"]
    assert started.wait(60)
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
    release.set()
    job = _wait_job(client, jid)
    assert job["status"] == "cancelled"
    assert job["message"] == "Mix da IA criado; o ajuste final foi cancelado."
    assert state.plan is not None and any(n.startswith("[IA · ") for n in state.plan.notes)
    assert list((state.workspace_dir / "reviews").glob("*_composicao.json"))


def test_create_with_ai_forwards_audio_listen_to_compose_and_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`POST /api/plan/auto` com `review_audio_listen=True` envia áudio real na composição e na revisão."""
    from google.antigravity import types as agy_types

    from automix.gui.state import generate_demo_tracks

    demo_paths = generate_demo_tracks(tmp_path / "demo_auto_listen")[:2]
    state = StudioState(workspace_dir=tmp_path / "ws_auto_listen")
    client = TestClient(create_app(state))

    imp = client.post(
        "/api/tracks/import",
        json={"paths": [str(demo_paths[0]), str(demo_paths[1])], "no_neural": True},
    )
    assert imp.status_code == 200
    _wait_job(client, imp.json()["job_id"])

    analyses = [r.analysis for r in state.list_tracks()]
    pre_sess = ComposeSession(analyses, PlanOptions(ddsp_steps=10))
    opt0 = pre_sess.list_transition_options("m1", "m2")["options"][0]
    pick0 = [{"option_id": opt0["id"], "style": opt0["automix_style"], "reason": "ok"}]

    audio_counts: list[int] = []
    scripts = [
        [
            _assistant_tool_msg([("list_transition_options", {"from_track": "m1", "to_track": "m2"})]),
            _assistant_tool_msg([("submit_mix", {"order": ["m1", "m2"], "transitions": pick0})]),
            _assistant_tool_msg([("finalize_composition", {"summary": "Composto ouvindo as faixas."})]),
        ],
        [
            _assistant_tool_msg([
                ("finalize_review", {"verdict": "approved", "summary": "Revisado ouvindo a virada."}),
            ]),
        ],
        [
            _assistant_tool_msg([("finalize_review", {"verdict": "approved", "summary": "Motor + escuta ok."})]),
        ],
    ]

    def _recording_agent(config: LocalAgentConfig) -> Any:
        agent = _make_scripted_factory(scripts.pop(0))(config)
        orig_chat = agent.chat

        async def _wrapped(prompt: Any) -> Any:
            n = sum(1 for p in prompt if isinstance(p, agy_types.Audio)) if isinstance(prompt, list) else 0
            audio_counts.append(n)
            return await orig_chat(prompt)

        agent.chat = _wrapped  # type: ignore[method-assign]
        return agent

    monkeypatch.setattr("automix.reviewer.agent.create_antigravity_agent", _recording_agent)

    # 1. Modo "Criar com IA" (`planner="llm"`): compositor ouve 2 faixas + revisor ouve 1 transição
    r_llm = client.post(
        "/api/plan/auto",
        json={"planner": "llm", "review_audio_listen": True, "ddsp_steps": 10},
    )
    assert r_llm.status_code == 200
    j_llm = _wait_job(client, r_llm.json()["job_id"], timeout=90)
    assert j_llm["status"] == "done", j_llm.get("error")
    assert audio_counts == [2, 1]

    # 2. Modo "Motor AutoMix" + `auto_review=True` + `review_audio_listen=True`: revisor ouve 1 transição
    r_eng = client.post(
        "/api/plan/auto",
        json={"planner": "engine", "auto_review": True, "review_audio_listen": True, "ddsp_steps": 10},
    )
    assert r_eng.status_code == 200
    j_eng = _wait_job(client, r_eng.json()["job_id"], timeout=90)
    assert j_eng["status"] == "done", j_eng.get("error")
    assert audio_counts == [2, 1, 1]

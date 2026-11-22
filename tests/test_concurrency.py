"""Lost update e cancelamento: versão do plano (ETag/If-Match), revisão pendente em conflito e jobs cancelados."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from automix.cancellation import OperationCancelled, raise_if_cancelled
from automix.domain import AutomationCurves, MasterConfig, MixPlan, TrackEntry, TransitionSpec
from automix.gui import StudioState, create_app
from automix.gui import server as server_mod
from automix.gui.state import JobManager
from automix.reviewer import ReviewResult, ReviewSession
from tests.test_reviewer import _make_synthetic_analysis


def _wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"tarefa {job_id} não terminou em {timeout}s")


def _studio(tmp_path: Path) -> tuple[StudioState, TestClient]:
    """Estúdio com 3 faixas sintéticas (só análise, sem áudio) e um plano de 2 transições."""
    state = StudioState(workspace_dir=tmp_path / "ws")
    specs = [("a", 124.0, "8A"), ("b", 124.0, "9A"), ("c", 125.0, "9A")]
    entries: list[TrackEntry] = []
    for name, bpm, key in specs:
        ana = _make_synthetic_analysis(str(tmp_path / f"{name}.wav"), bpm=bpm, key_str=key)
        state.upsert_track(Path(ana.file), ana)
        entries.append(TrackEntry(id=name, file=ana.file, bpm=bpm, key=key, lufs=-14.0, cue_in=0, cue_out=56))
    plan = MixPlan(
        tracks=entries,
        transitions=[
            TransitionSpec(from_id="a", to_id="b", style="bass_swap", beats=16, tempo_ramp="s_curve",
                           curves=AutomationCurves.bass_swap_template(33)),
            TransitionSpec(from_id="b", to_id="c", style="bass_swap", beats=16, tempo_ramp="s_curve",
                           curves=AutomationCurves.bass_swap_template(33)),
        ],
        master=MasterConfig(),
    )
    plan.validate()
    state.plan = plan
    state.plan_base_dir = tmp_path
    return state, TestClient(create_app(state))


class _GatedReview:
    """Substitui `review_mix_plan`: espera um sinal do teste e devolve uma revisão que troca o estilo #0."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, plan: MixPlan, analyses: dict[str, Any], *, options: Any, progress: Any = None,
                 stem_cache_dir: Any = None, should_cancel: Any = None) -> ReviewResult:
        self.started.set()
        assert self.release.wait(20)
        raise_if_cancelled(should_cancel)
        session = ReviewSession(plan, analyses, base_dir=options.base_dir, ddsp_steps=30)
        out = session.update_transition(0, reason="teste", style="echo_out", reoptimize_ddsp=False)
        assert out["ok"], out
        return ReviewResult(
            plan=session.plan, model_id="fake", verdict="improved", summary="ok", highlights=[],
            remaining_recommendations=[], score_before=session.initial_audit.overall_score,
            score_after=session.current_audit.overall_score, audit_before=session.initial_audit,
            audit_after=session.current_audit, changes=list(session.changes), turns_used=1, usage={},
            notes_added=[], initial_plan=session.initial_plan,
        )


@pytest.fixture()
def gated(monkeypatch: pytest.MonkeyPatch) -> _GatedReview:
    fake = _GatedReview()
    monkeypatch.setattr(server_mod, "review_mix_plan", fake)
    return fake


def test_review_that_finishes_after_a_user_edit_is_kept_pending(tmp_path: Path, gated: _GatedReview) -> None:
    state, client = _studio(tmp_path)
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)

    # O usuário edita enquanto a IA trabalha numa cópia
    edit = client.put("/api/plan/transitions/1", json={"beats": 8})
    assert edit.status_code == 200
    gated.release.set()
    job = _wait_job(client, job_id)
    assert job["status"] == "done", job.get("error")
    assert job["result"]["conflict"] is True
    assert any("8 batidas" in c for c in job["result"]["user_changes"])

    # Nada foi sobrescrito: a edição ficou, a troca da IA não entrou
    assert state.plan.transitions[1].beats == 8
    assert state.plan.transitions[0].style == "bass_swap"
    pending = client.get("/api/state").json()["pending_review"]
    assert pending and pending["user_changes"]

    # Aplicar sem confirmar: 409 com o que mudou (RFC 9110 §15.5.10)
    r = client.post("/api/plan/review/pending/apply", json={})
    assert r.status_code == 409
    assert r.json()["detail"]["user_changes"]
    assert state.plan.transitions[0].style == "bass_swap"

    # Com confirmação: aplica a revisão e limpa a pendência
    r = client.post("/api/plan/review/pending/apply", json={"overwrite": True})
    assert r.status_code == 200
    assert state.plan.transitions[0].style == "echo_out"
    assert client.get("/api/state").json()["pending_review"] is None
    assert client.post("/api/plan/review/pending/discard").status_code == 404


def test_review_applies_when_nobody_touched_the_plan(tmp_path: Path, gated: _GatedReview) -> None:
    state, client = _studio(tmp_path)
    before = state.plan_version
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    gated.release.set()
    job = _wait_job(client, job_id)
    assert job["status"] == "done" and job["result"]["conflict"] is False
    assert state.plan.transitions[0].style == "echo_out"
    assert state.plan_version > before and state.pending_review is None


def test_pending_review_can_be_discarded_and_survives_reopening(tmp_path: Path, gated: _GatedReview) -> None:
    state, client = _studio(tmp_path)
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)
    client.put("/api/plan/transitions/1", json={"beats": 8})
    gated.release.set()
    assert _wait_job(client, job_id)["result"]["conflict"] is True

    reopened = StudioState(workspace_dir=tmp_path / "ws")
    assert reopened.pending_review is not None
    assert reopened.pending_review["base_version"] is None  # aplicar depois de reabrir exige confirmação
    assert reopened.pending_review["plan"].transitions[0].style == "echo_out"

    assert client.post("/api/plan/review/pending/discard").status_code == 200
    assert state.pending_review is None and state.plan.transitions[1].beats == 8


def test_if_match_rejects_a_stale_plan_version(tmp_path: Path) -> None:
    state, client = _studio(tmp_path)
    etag = client.get("/api/plan").headers["ETag"]
    assert etag == state.plan_etag() == client.get("/api/state").json()["plan"]["etag"]

    ok = client.put("/api/plan/transitions/0", json={"beats": 8}, headers={"If-Match": etag})
    assert ok.status_code == 200
    new_etag = ok.json()["plan"]["etag"]
    assert new_etag != etag

    stale = client.put("/api/plan/transitions/0", json={"beats": 16}, headers={"If-Match": etag})
    assert stale.status_code == 412
    assert stale.json()["detail"]["etag"] == new_etag
    assert state.plan.transitions[0].beats == 8
    # Comparação forte: ETag fraco nunca casa; "*" casa com qualquer plano existente
    weak = client.put("/api/plan/transitions/0", json={"beats": 16}, headers={"If-Match": f"W/{new_etag}"})
    assert weak.status_code == 412
    assert client.put("/api/plan/transitions/0", json={"beats": 16}, headers={"If-Match": "*"}).status_code == 200
    # Sem o cabeçalho a mudança é aceita (o servidor não exige If-Match: sem 428)
    assert client.put("/api/plan/transitions/0", json={"beats": 8}).status_code == 200


def test_edit_computed_over_a_plan_that_changed_meanwhile_returns_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client = _studio(tmp_path)
    original = server_mod._evaluate_transition_metrics

    def _concurrent_writer(st: StudioState, plan: MixPlan, *args: Any) -> dict[str, float]:
        # Outra escrita acontece enquanto esta edição é calculada
        st.plan = MixPlan(tracks=list(st.plan.tracks), transitions=list(st.plan.transitions),
                          master=st.plan.master, notes=["outra escrita"])
        return original(st, plan, *args)

    monkeypatch.setattr(server_mod, "_evaluate_transition_metrics", _concurrent_writer)
    r = client.put("/api/plan/transitions/0", json={"style": "echo_out"})
    assert r.status_code == 409
    assert state.plan.notes == ["outra escrita"] and state.plan.transitions[0].style == "bass_swap"


def test_version_never_repeats_across_project_switch(tmp_path: Path) -> None:
    state, _ = _studio(tmp_path)
    v1 = state.plan_version
    other = state.create_project("Outro", switch=True)
    assert other is not None and state.plan_version > v1
    state.plan = None
    assert state.plan_etag() is None


def test_in_place_edits_go_through_the_version(tmp_path: Path) -> None:
    """fx/apply-to-plan e o volume-alvo do export criam um plano novo em vez de mutar o atual."""
    state, client = _studio(tmp_path)
    old_plan, v0 = state.snapshot_plan()
    rec = state.find_track_by_path(old_plan.tracks[0].file)
    r = client.post("/api/fx/apply-to-plan", json={
        "track_id": rec.track_id, "kind": "echo_out", "at_beat": 20.0, "duration_beats": 4.0, "params": {},
    })
    assert r.status_code == 200
    assert state.plan is not old_plan and state.plan_version > v0
    assert old_plan.tracks[0].fx == () and len(state.plan.tracks[0].fx) == 1

    plan_before, v1 = state.snapshot_plan()
    job_id = client.post("/api/render", json={"format": "wav", "include_preview": False, "target_lufs": -10.0})
    assert job_id.status_code == 200
    assert state.plan is not plan_before and state.plan_version > v1
    assert plan_before.master.target_lufs == -14.0 and state.plan.master.target_lufs == -10.0
    _wait_job(client, job_id.json()["job_id"])  # sem áudio o render falha; o plano já estava gravado


def test_cancelled_review_never_touches_the_plan(tmp_path: Path, gated: _GatedReview) -> None:
    state, client = _studio(tmp_path)
    v0 = state.plan_version
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)

    r = client.post(f"/api/jobs/{job_id}/cancel")
    assert r.status_code == 200
    assert r.json()["cancel_requested"] is True and r.json()["status"] == "running"
    gated.release.set()
    job = _wait_job(client, job_id)
    assert job["status"] == "cancelled"
    assert state.plan_version == v0 and state.plan.transitions[0].style == "bass_swap"
    assert state.pending_review is None and state.last_review is None

    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 409  # já terminou
    assert client.post("/api/jobs/nao-existe/cancel").status_code == 404


def test_job_threads_are_not_daemon_and_shutdown_cancels_them() -> None:
    jobs = JobManager()
    seen: dict[str, Any] = {}

    def _work(job: Any) -> None:
        seen["daemon"] = threading.current_thread().daemon
        while True:
            raise_if_cancelled(job.should_cancel)
            time.sleep(0.01)

    job = jobs.submit("train", _work)
    deadline = time.time() + 5
    while "daemon" not in seen and time.time() < deadline:
        time.sleep(0.01)
    assert seen["daemon"] is False
    assert jobs.has_running()
    jobs.shutdown(timeout=5.0)
    assert job.status == "cancelled" and not jobs.has_running()
    assert "cancelado" in job.message.lower()


def test_operation_cancelled_is_raised_by_ddsp_checkpoint() -> None:
    from automix.ml import optimize_transition_ddsp

    a = _make_synthetic_analysis("/x/a.wav", bpm=124.0, key_str="8A")
    calls = {"n": 0}

    def _cancel_after_three() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(OperationCancelled):
        optimize_transition_ddsp(a.profile, a.profile, 56, 0, 16, steps=50, should_cancel=_cancel_after_three)
    assert calls["n"] == 4


def test_listening_votes_reveal_and_count_per_model(tmp_path: Path) -> None:
    state, client = _studio(tmp_path)
    r = client.post("/api/plan/transitions/0/ab-test")
    assert r.status_code == 400  # sem modelo em uso não há o que comparar

    model = str((tmp_path / "m.pt").resolve())
    state.active_model_path = model
    state.ab_tests["t1"] = {
        "test_id": "t1", "created_at": time.time(), "model_path": model, "file_a": "/a.wav", "file_b": "/b.wav",
        "cue_out_a": 56, "cue_in_b": 0, "beats": 16, "rule_style": "bass_swap", "net_style": "echo_out",
        "slots": {"a": "net", "b": "rule"},
    }
    assert client.post("/api/ab-tests/t1/vote", json={"choice": "x"}).status_code == 400
    vote = client.post("/api/ab-tests/t1/vote", json={"choice": "a"})
    assert vote.status_code == 200
    data = vote.json()
    assert data["winner"] == "net" and data["a_is"] == "net" and data["rule_style"] == "bass_swap"
    assert data["listening_tests"]["model"] == {"total": 1, "net_wins": 1, "rule_wins": 0, "ties": 0}
    assert client.post("/api/ab-tests/t1/vote", json={"choice": "a"}).status_code == 404  # um voto por teste
    assert state.listening_summary(None)["all"]["total"] == 1


def test_cancel_between_llm_turns_stops_the_real_agent_without_extra_calls() -> None:
    """O laço do agente para no fim do turno e nada de nova chamada ao LLM (nem a síntese do veredito)."""
    from automix.reviewer import ReviewOptions, review_mix_plan
    from tests.test_reviewer import _assistant_tool_msg, _make_flawed_plan, _make_scripted_model

    plan, analyses = _make_flawed_plan()
    model, prov = _make_scripted_model([
        _assistant_tool_msg([("get_mix_audit", {})]),
        _assistant_tool_msg([("finalize_review", {"verdict": "approved", "summary": "ok"})]),
    ])

    def _cancel_after_first_turn() -> bool:
        return len(prov._calls) >= 1

    with pytest.raises(OperationCancelled):
        review_mix_plan(
            plan, analyses, model=model, should_cancel=_cancel_after_first_turn,
            options=ReviewOptions(ddsp_steps=30, max_turns=6, allow_audio_audit=False),
        )
    assert len(prov._calls) == 1


def test_cancel_snapshot_is_atomic_and_consistent(tmp_path: Path, gated: _GatedReview) -> None:
    """`cancel_snapshot` sob lock evita falso 409 enquanto a tarefa ainda está ativa."""
    jm = JobManager()
    try:
        entered = threading.Event()
        release = threading.Event()

        def _worker(job: Any) -> dict[str, int]:
            entered.set()
            assert release.wait(10)
            raise_if_cancelled(job.should_cancel)
            return {"ok": 1}

        job = jm.submit("review", _worker)
        assert entered.wait(10)
        res = jm.cancel_snapshot(job.id)
        assert res is not None
        cancelled_now, snap = res
        assert cancelled_now is True and snap["cancel_requested"] is True
        release.set()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            cur = jm.get_dict(job.id)
            if cur and cur["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.01)
        res2 = jm.cancel_snapshot(job.id)
        assert res2 is not None and res2[0] is False and res2[1]["status"] == "cancelled"
    finally:
        jm.shutdown(timeout=5.0)

    state, client = _studio(tmp_path)
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)
    r = client.post(f"/api/jobs/{job_id}/cancel")
    assert r.status_code == 200 and r.json()["cancel_requested"] is True
    gated.release.set()
    done = _wait_job(client, job_id)
    assert done["status"] == "cancelled"
    assert state.plan.transitions[0].style == "bass_swap"


def test_pending_review_cleared_and_training_examples_deferred(tmp_path: Path, gated: _GatedReview) -> None:
    """Exemplos da revisão em conflito só vão para o JSONL se o usuário aplicar; descartar/trocar limpa."""
    from automix.io import save_mixplan
    from automix.ml import load_reviewed_transitions

    state, client = _studio(tmp_path)

    def _trigger_conflict() -> None:
        gated.started.clear()
        gated.release.clear()
        jid = client.post("/api/plan/review", json={}).json()["job_id"]
        assert gated.started.wait(10)
        assert client.put("/api/plan/transitions/1", json={"beats": 8}).status_code == 200
        gated.release.set()
        assert _wait_job(client, jid)["result"]["conflict"] is True

    # 1. Em conflito: pending_review existe, mas dataset de treino segue vazio; descartar mantém vazio
    _trigger_conflict()
    assert state.pending_review is not None
    assert load_reviewed_transitions(state.reviewed_dataset_path) == []
    assert client.post("/api/plan/review/pending/discard").status_code == 200
    assert state.pending_review is None
    assert load_reviewed_transitions(state.reviewed_dataset_path) == []

    # 2. Aplicar pendência grava os exemplos adiados no dataset e limpa pending_review
    _trigger_conflict()
    assert load_reviewed_transitions(state.reviewed_dataset_path) == []
    assert client.post("/api/plan/review/pending/apply", json={"overwrite": True}).status_code == 200
    assert state.pending_review is None
    assert len(load_reviewed_transitions(state.reviewed_dataset_path)) >= 1

    # 3. Carregar plano externo (/api/plan/load) limpa pending_review
    _trigger_conflict()
    assert state.pending_review is not None
    ext = tmp_path / "ext.yaml"
    save_mixplan(state.plan, ext)
    assert client.post("/api/plan/load", json={"path": str(ext)}).status_code == 200
    assert state.pending_review is None

    # 4. Criar mix automático (/api/plan/auto) limpa pending_review
    _trigger_conflict()
    assert state.pending_review is not None
    auto_jid = client.post("/api/plan/auto", json={"ddsp_steps": 10}).json()["job_id"]
    assert _wait_job(client, auto_jid)["status"] == "done"
    assert state.pending_review is None

    # 5. Revisão limpa (sem conflito) também garante pending_review == None
    state.pending_review = {"stale": True}
    gated.started.clear()
    gated.release.clear()
    clean_jid = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)
    gated.release.set()
    assert _wait_job(client, clean_jid)["result"]["conflict"] is False
    assert state.pending_review is None


def test_pending_review_conflict_with_notes_only_yaml_edit(tmp_path: Path, gated: _GatedReview) -> None:
    """Editar só `notes` via YAML gera descrição não vazia de mudança e permite aplicar com overwrite."""
    from automix.io import save_mixplan

    state, client = _studio(tmp_path)
    job_id = client.post("/api/plan/review", json={}).json()["job_id"]
    assert gated.started.wait(10)

    edited = MixPlan(
        tracks=list(state.plan.tracks), transitions=list(state.plan.transitions),
        master=state.plan.master, notes=["Anotação feita pelo DJ durante a revisão"],
    )
    tmp_yaml = tmp_path / "edited.yaml"
    save_mixplan(edited, tmp_yaml)
    assert client.put("/api/plan/yaml", json={"yaml_text": tmp_yaml.read_text(encoding="utf-8")}).status_code == 200

    gated.release.set()
    done = _wait_job(client, job_id)
    assert done["status"] == "done" and done["result"]["conflict"] is True
    assert "As anotações do mix mudaram." in done["result"]["user_changes"]

    no_force = client.post("/api/plan/review/pending/apply", json={})
    assert no_force.status_code == 409
    assert "As anotações do mix mudaram." in no_force.json()["detail"]["user_changes"]

    forced = client.post("/api/plan/review/pending/apply", json={"overwrite": True})
    assert forced.status_code == 200
    assert state.plan.transitions[0].style == "echo_out"
    assert state.pending_review is None


def test_cancel_training_does_not_save_checkpoint_or_overwrite_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client = _studio(tmp_path)
    prior_history = [{"epoch": 1, "loss": 0.85, "accuracy": 40.0}]
    prior_report = {"epochs": 1}
    state.train_history = list(prior_history)
    state.last_train = dict(prior_report)
    state.save_training_state()

    started = threading.Event()
    release = threading.Event()

    def _fake_train(*args: Any, **kwargs: Any) -> Any:
        started.set()
        assert release.wait(10)
        raise_if_cancelled(kwargs.get("should_cancel"))
        raise AssertionError("esperava OperationCancelled")

    monkeypatch.setattr(server_mod, "train_policy_net", _fake_train)
    r = client.post("/api/train", json={"output_name": "cancelled_model.pt", "epochs": 6, "n_pairs": 16})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    assert started.wait(10)
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    release.set()

    done = _wait_job(client, job_id)
    assert done["status"] == "cancelled"
    assert not (state.models_dir / "cancelled_model.pt").exists()
    assert state.train_history == prior_history
    assert state.last_train == prior_report


def test_render_with_master_change_returns_updated_plan_and_etag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, client = _studio(tmp_path)
    old_etag = client.get("/api/plan").headers["ETag"]

    def _cancelled_render(*args: Any, **kwargs: Any) -> Any:
        raise OperationCancelled()

    monkeypatch.setattr(server_mod, "render_mix", _cancelled_render)
    r = client.post(
        "/api/render",
        json={"format": "wav", "include_preview": False, "target_lufs": -11.0},
        headers={"If-Match": old_etag},
    )
    assert r.status_code == 200
    body = r.json()
    assert "plan" in body
    assert body["plan"]["master"]["target_lufs"] == -11.0
    assert body["plan"]["etag"] != old_etag and body["plan"]["etag"] == state.plan_etag()
    assert _wait_job(client, body["job_id"])["status"] == "cancelled"


def test_audition_does_not_overwrite_cache_after_concurrent_plan_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_render import _track

    state = StudioState(workspace_dir=tmp_path / "ws")
    entries: list[TrackEntry] = []
    for name in ("a", "b"):
        wav = _track(tmp_path / f"{name}.wav", 124.0, pad_hz=600.0 if name == "a" else 760.0, seconds=36.0)
        ana = _make_synthetic_analysis(str(wav), bpm=124.0, key_str="8A")
        state.upsert_track(wav, ana)
        entries.append(TrackEntry(id=name, file=str(wav), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56))
    plan = MixPlan(
        tracks=entries,
        transitions=[
            TransitionSpec(from_id="a", to_id="b", style="bass_swap", beats=8, tempo_ramp="s_curve",
                           curves=AutomationCurves.bass_swap_template(33)),
        ],
        master=MasterConfig(),
    )
    plan.validate()
    state.plan = plan
    state.plan_base_dir = tmp_path
    client = TestClient(create_app(state))

    real_render_transition = server_mod.render_transition

    def _concurrent_render_transition(*args: Any, **kwargs: Any) -> Any:
        res = real_render_transition(*args, **kwargs)
        state.plan = MixPlan(
            tracks=list(state.plan.tracks), transitions=list(state.plan.transitions),
            master=state.plan.master, notes=["mudou durante audição"],
        )
        return res

    monkeypatch.setattr(server_mod, "render_transition", _concurrent_render_transition)
    r = client.post("/api/plan/transitions/0/audition")
    assert r.status_code == 200
    assert 0 not in state.transition_auditions


def test_undo_redo_respects_if_match_and_clears_redo_on_new_edit(tmp_path: Path) -> None:
    state, client = _studio(tmp_path)
    etag0 = client.get("/api/plan").headers["ETag"]
    assert client.post("/api/plan/undo", headers={"If-Match": etag0}).status_code == 400

    e1 = client.put("/api/plan/transitions/0", json={"style": "eq_blend"}, headers={"If-Match": etag0})
    assert e1.status_code == 200
    etag1 = e1.json()["plan"]["etag"]
    assert e1.json()["plan"]["can_undo"] is True
    assert e1.json()["plan"]["can_redo"] is False

    # If-Match velho em /undo retorna 412 sem alterar histórico
    assert client.post("/api/plan/undo", headers={"If-Match": etag0}).status_code == 412
    assert client.get("/api/plan").json()["plan"]["transitions"][0]["style"] == "eq_blend"

    # Desfaz com If-Match atual
    u1 = client.post("/api/plan/undo", headers={"If-Match": etag1})
    assert u1.status_code == 200
    assert u1.json()["plan"]["transitions"][0]["style"] == "bass_swap"
    assert u1.json()["plan"]["can_redo"] is True
    etag2 = u1.json()["plan"]["etag"]

    # Nova edição apaga a pilha de refazer
    e2 = client.put("/api/plan/transitions/0", json={"style": "filter_sweep"}, headers={"If-Match": etag2})
    assert e2.status_code == 200
    assert e2.json()["plan"]["can_redo"] is False
    etag3 = e2.json()["plan"]["etag"]
    assert client.post("/api/plan/redo", headers={"If-Match": etag3}).status_code == 400

    # Desfazer + Refazer com Etgs válidos
    u2 = client.post("/api/plan/undo", headers={"If-Match": etag3})
    assert u2.status_code == 200
    assert u2.json()["plan"]["transitions"][0]["style"] == "bass_swap"
    r2 = client.post("/api/plan/redo", headers={"If-Match": u2.json()["plan"]["etag"]})
    assert r2.status_code == 200
    assert r2.json()["plan"]["transitions"][0]["style"] == "filter_sweep"

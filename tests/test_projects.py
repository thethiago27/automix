"""Testes do workspace de projetos persistentes do AutoMix Studio."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from automix.gui import StudioState, create_app
from automix.gui.projects import PROJECT_MANIFEST, migrate_legacy_gui_dir
from automix.gui.state import AUDIO_EXTS, generate_demo_tracks
from automix.io import save_mixplan
from automix.planner import AutoMixPlanner, PlanOptions
from automix.render import analyze_or_load


def _wait_job(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} excedeu timeout de {timeout}s")


def test_project_full_persistence_across_restart(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    state1 = StudioState(workspace_dir=ws)
    client1 = TestClient(create_app(state1))

    st0 = client1.get("/api/state").json()
    proj_id = st0["project"]["id"]

    # Renomeia projeto e persiste estado de UI
    ren = client1.patch(
        f"/api/projects/{proj_id}",
        json={
            "name": "Sunset Rooftop",
            "description": "Warmup melódico",
            "ui_state": {"active_tab": "mix", "mix_selection": {"kind": "transition", "index": 1}},
        },
    )
    assert ren.status_code == 200
    assert ren.json()["project"]["name"] == "Sunset Rooftop"

    # Carrega demo, cria plano, faz audição de transição, renderiza master e cria FX preview
    demo_job = _wait_job(client1, client1.post("/api/tracks/demo").json()["job_id"])
    assert demo_job["status"] == "done"

    plan_job = _wait_job(client1, client1.post("/api/plan/auto", json={"ddsp_steps": 25}).json()["job_id"])
    assert plan_job["status"] == "done"

    aud = client1.post("/api/plan/transitions/0/audition")
    assert aud.status_code == 200

    first_tid = client1.get("/api/state").json()["tracks"][0]["track_id"]
    fx = client1.post(
        "/api/fx/preview",
        json={"track_id": first_tid, "kind": "echo_out", "at_beat": 12, "duration_beats": 4, "params": {}},
    )
    assert fx.status_code == 200

    rend_job = _wait_job(
        client1,
        client1.post("/api/render", json={"format": "wav", "include_preview": True}).json()["job_id"],
        timeout=60.0,
    )
    assert rend_job["status"] == "done"

    snap_before = client1.get("/api/state").json()
    yaml_before = snap_before["plan"]["yaml"]

    # Simula fechar e reabrir completamente o AutoMix Studio
    state2 = StudioState(workspace_dir=ws)
    client2 = TestClient(create_app(state2))
    assert state2.pending_analysis_paths == []

    snap_after = client2.get("/api/state").json()
    assert snap_after["project"]["id"] == proj_id
    assert snap_after["project"]["name"] == "Sunset Rooftop"
    assert snap_after["project"]["description"] == "Warmup melódico"
    assert snap_after["ui_state"]["active_tab"] == "mix"
    assert snap_after["ui_state"]["mix_selection"] == {"kind": "transition", "index": 1}
    assert len(snap_after["tracks"]) == 4
    assert all(t["has_waveform"] for t in snap_after["tracks"])
    assert snap_after["plan"] is not None
    assert snap_after["plan"]["yaml"] == yaml_before
    assert snap_after["plan"]["transitions"][0]["audition"] is not None
    assert snap_after["last_render"] is not None
    assert snap_after["fx_preview"] is not None
    assert snap_after["missing_files"] == []

    # Artefatos restaurados continuam acessíveis via streaming
    assert client2.get(snap_after["last_render"]["audio_url"]).status_code == 200
    assert client2.get(snap_after["last_render"]["diagnostic_url"]).status_code == 200
    assert client2.get(snap_after["plan"]["transitions"][0]["audition"]["audio_url"]).status_code == 200
    assert client2.get(snap_after["fx_preview"]["wet_url"]).status_code == 200


def test_multiple_projects_isolation_and_shared_learning(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    state = StudioState(workspace_dir=ws)
    client = TestClient(create_app(state))

    proj_a = client.get("/api/state").json()["project"]["id"]
    client.patch(f"/api/projects/{proj_a}", json={"name": "Set House"})

    demo_job = _wait_job(client, client.post("/api/tracks/demo").json()["job_id"])
    assert demo_job["status"] == "done"
    plan_job = _wait_job(client, client.post("/api/plan/auto", json={"ddsp_steps": 20}).json()["job_id"])
    assert plan_job["status"] == "done"

    # O modelo embutido é um só para todos os projetos: um voto dado em A vale também em B
    from automix.ml.style_learner import N_FEATURES

    feats = [0.0] * N_FEATURES
    for i in (0, 3, 8, 10, 13, 16):
        feats[i] = 1.0
    state.ab_tests["t1"] = {
        "test_id": "t1", "created_at": 0.0, "file_a": "/a.wav", "file_b": "/b.wav",
        "cue_out_a": 56, "cue_in_b": 0, "beats": 16, "features": feats, "features_version": 1,
        "rule_style": "bass_swap", "current_style": "bass_swap", "model_style": "bass_swap",
        "styles": {"a": "echo_out", "b": "bass_swap"}, "roles": {"a": "alternative", "b": "mix"},
    }
    assert client.post("/api/ab-tests/t1/vote", json={"choice": "a"}).json()["learning"]["votes"] == 1

    # A troca de estilo feita à mão fica guardada no projeto em que foi feita, esperando a exportação
    tr0_style = client.get("/api/plan").json()["plan"]["transitions"][0]["style"]
    new_style = "echo_out" if tr0_style != "echo_out" else "filter_sweep"
    assert client.put("/api/plan/transitions/0", json={"style": new_style}).status_code == 200
    assert len(state.pending_style_edits) == 1

    # Cria Projeto B: começa vazio, sem trocas pendentes, mas com o que o modelo já aprendeu
    created = client.post("/api/projects", json={"name": "Set Techno", "description": "Pico 132 BPM"})
    assert created.status_code == 200
    st_b = created.json()
    proj_b = st_b["project"]["id"]
    assert proj_b != proj_a
    assert st_b["project"]["name"] == "Set Techno"
    assert st_b["tracks"] == []
    assert st_b["plan"] is None
    assert st_b["learning"]["votes"] == 1
    assert state.pending_style_edits == {}
    assert len(st_b["projects"]) == 2

    # Volta ao Projeto A: tudo de A permanece intacto, inclusive a troca pendente
    opened_a = client.post(f"/api/projects/{proj_a}/open")
    assert opened_a.status_code == 200
    st_a = opened_a.json()
    assert st_a["project"]["id"] == proj_a
    assert len(st_a["tracks"]) == 4
    assert st_a["plan"] is not None
    assert [e["to_style"] for e in state.pending_style_edits.values()] == [new_style]

    # Reinicia o servidor: reabre o Projeto A, com o aprendizado e a troca pendente preservados
    state_reloaded = StudioState(workspace_dir=ws)
    client2 = TestClient(create_app(state_reloaded))
    st_reloaded = client2.get("/api/state").json()
    assert st_reloaded["project"]["id"] == proj_a
    assert len(st_reloaded["projects"]) == 2
    assert st_reloaded["learning"]["votes"] == 1
    assert [e["to_style"] for e in state_reloaded.pending_style_edits.values()] == [new_style]


def test_duplicate_project_rebases_paths_and_isolates_edits(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    state = StudioState(workspace_dir=ws)
    client = TestClient(create_app(state))

    proj_a = client.get("/api/state").json()["project"]["id"]
    client.patch(f"/api/projects/{proj_a}", json={"name": "Original"})
    assert _wait_job(client, client.post("/api/tracks/demo").json()["job_id"])["status"] == "done"
    plan_job = _wait_job(client, client.post("/api/plan/auto", json={"ddsp_steps": 20}).json()["job_id"])
    assert plan_job["status"] == "done"

    orig_style = client.get("/api/state").json()["plan"]["transitions"][0]["style"]
    alt_style = "echo_out" if orig_style != "echo_out" else "filter_sweep"

    # Duplica o projeto
    dup_resp = client.post(f"/api/projects/{proj_a}/duplicate", json={"name": "Versão Club", "switch": True})
    assert dup_resp.status_code == 200
    dup = dup_resp.json()
    proj_dup = dup["project"]["id"]
    assert proj_dup != proj_a
    assert dup["project"]["name"] == "Versão Club"
    assert len(dup["tracks"]) == 4
    assert dup["plan"] is not None
    # Arquivos internos copiados estão dentro da pasta da cópia
    assert all(dup["project"]["path"] in t["path"] for t in dup["tracks"])

    # Edita a cópia e confirma que o original não foi alterado
    upd = client.put("/api/plan/transitions/0", json={"style": alt_style})
    assert upd.status_code == 200
    assert upd.json()["plan"]["transitions"][0]["style"] == alt_style

    reopened_a = client.post(f"/api/projects/{proj_a}/open").json()
    assert reopened_a["plan"]["transitions"][0]["style"] == orig_style


def test_open_external_folders_as_projects(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    state = StudioState(workspace_dir=ws)
    client = TestClient(create_app(state))

    # 1. Pasta com músicas soltas (sem project.json nem mix.yaml)
    raw_folder = tmp_path / "pasta_musicas"
    all_demo = generate_demo_tracks(raw_folder)
    demo_paths = all_demo[:2]
    open_raw = client.post("/api/projects/open-path", json={"path": str(raw_folder)})
    assert open_raw.status_code == 200
    raw_data = open_raw.json()
    assert raw_data["project"]["name"] == "pasta_musicas"
    assert raw_data["project"]["is_managed"] is False
    assert (raw_folder / PROJECT_MANIFEST).exists()
    if raw_data["job_id"]:
        assert _wait_job(client, raw_data["job_id"])["status"] == "done"
    assert len(client.get("/api/state").json()["tracks"]) == len(all_demo)

    # 2. Pasta com mix.yaml gerado via CLI
    cli_folder = tmp_path / "cli_set"
    cli_folder.mkdir()
    analyses = [analyze_or_load(p, cache_json=True, prefer_neural_beats=False)[0] for p in demo_paths]
    plan = AutoMixPlanner(PlanOptions(ddsp_steps=20, base_dir=cli_folder)).plan(analyses)
    save_mixplan(plan, cli_folder / "mix.yaml")

    open_cli = client.post("/api/projects/open-path", json={"path": str(cli_folder)})
    assert open_cli.status_code == 200
    cli_data = open_cli.json()
    assert cli_data["project"]["name"] == "cli_set"
    assert cli_data["plan"] is not None
    assert len(cli_data["tracks"]) == 2
    assert (cli_folder / PROJECT_MANIFEST).exists()

    # 3. Pasta vazia
    empty_folder = tmp_path / "vazio"
    empty_folder.mkdir()
    open_empty = client.post("/api/projects/open-path", json={"path": str(empty_folder), "name": "Novo Externo"})
    assert open_empty.status_code == 200
    assert open_empty.json()["project"]["name"] == "Novo Externo"
    assert open_empty.json()["tracks"] == []


def test_delete_project_safety_and_fallback(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    state = StudioState(workspace_dir=ws)
    client = TestClient(create_app(state))

    managed_id = client.get("/api/state").json()["project"]["id"]
    managed_path = Path(client.get("/api/state").json()["project"]["path"])

    ext_dir = tmp_path / "ext_project"
    ext_dir.mkdir()
    ext_res = client.post("/api/projects/open-path", json={"path": str(ext_dir)}).json()
    ext_id = ext_res["project"]["id"]

    # Recusa apagar pasta externa do disco
    bad_del = client.delete(f"/api/projects/{ext_id}?delete_files=true")
    assert bad_del.status_code == 400
    assert ext_dir.exists()

    # Remover da lista mantém a pasta externa intacta e volta ao projeto gerenciado
    ok_del = client.delete(f"/api/projects/{ext_id}?delete_files=false")
    assert ok_del.status_code == 200
    assert ext_dir.exists()
    assert ok_del.json()["project"]["id"] == managed_id

    # Apagar o último projeto gerenciado com delete_files=true remove a pasta e cria um novo projeto limpo
    del_last = client.delete(f"/api/projects/{managed_id}?delete_files=true")
    assert del_last.status_code == 200
    assert not managed_path.exists()
    new_active = del_last.json()["project"]
    assert new_active["id"] != managed_id
    assert Path(new_active["path"]).exists()


def test_missing_audio_file_resilience_and_dismiss(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"
    audio_dir = tmp_path / "ext_audio"
    paths = generate_demo_tracks(audio_dir)[:2]

    state1 = StudioState(workspace_dir=ws)
    client1 = TestClient(create_app(state1))
    imp = client1.post("/api/tracks/import", json={"paths": [str(paths[0]), str(paths[1])], "no_neural": True})
    assert _wait_job(client1, imp.json()["job_id"])["status"] == "done"

    # Apaga uma das faixas do disco antes de reabrir
    paths[1].unlink()

    state2 = StudioState(workspace_dir=ws)
    client2 = TestClient(create_app(state2))
    st = client2.get("/api/state").json()
    assert len(st["tracks"]) == 1
    assert str(paths[1].resolve()) in st["missing_files"]

    dismiss = client2.post("/api/projects/active/dismiss-missing")
    assert dismiss.status_code == 200
    assert client2.get("/api/state").json()["missing_files"] == []


def test_legacy_automix_gui_migration(tmp_path: Path) -> None:
    # Simula estrutura antiga: <base>/music/*.wav e <base>/repo/.automix-gui/mix.yaml com ../../music/
    music_dir = tmp_path / "music"
    tracks = generate_demo_tracks(music_dir)[:2]
    legacy_dir = tmp_path / "repo" / ".automix-gui"
    (legacy_dir / "models").mkdir(parents=True)
    (legacy_dir / "training").mkdir(parents=True)
    (legacy_dir / "models" / "legacy.pt").write_bytes(b"fake-pt")
    (legacy_dir / "training" / "reviewed_transitions.jsonl").write_text('{"ok": true}\n', encoding="utf-8")

    analyses = [analyze_or_load(p, cache_json=True, prefer_neural_beats=False)[0] for p in tracks]
    plan = AutoMixPlanner(PlanOptions(ddsp_steps=20, base_dir=legacy_dir)).plan(analyses)
    save_mixplan(plan, legacy_dir / "mix.yaml")

    studio_root = tmp_path / "new_home"
    for sub in ("projects", "models", "stems", "training"):
        (studio_root / sub).mkdir(parents=True)

    ref = migrate_legacy_gui_dir(studio_root, legacy_dir, AUDIO_EXTS)
    assert ref is not None
    assert (studio_root / "models" / "legacy.pt").exists()
    assert (studio_root / "training" / "reviewed_transitions.jsonl").exists()
    # Originais em .automix-gui permanecem intactos
    assert (legacy_dir / "mix.yaml").exists()
    assert (legacy_dir / "models" / "legacy.pt").exists()

    # Abrir o projeto migrado carrega o mix e todas as 2 faixas com caminhos resolvidos
    state = StudioState(workspace_dir=studio_root, project=ref.path)
    assert state.plan is not None
    assert len(state.list_tracks()) == 2
    assert state.missing_files == []


def test_cli_project_target_and_busy_guard(tmp_path: Path) -> None:
    ws = tmp_path / "studio_root"

    s1 = StudioState(workspace_dir=ws, project="Meu Set Verão")
    pid = s1.active_project.id
    assert s1.active_project.name == "Meu Set Verão"

    # Reabrir pelo nome (case-insensitive) encontra o projeto existente sem duplicar
    s2 = StudioState(workspace_dir=ws, project="meu set verão")
    assert s2.active_project.id == pid
    assert len(s2.list_projects()) == 1

    # Bloqueia troca de projeto enquanto uma tarefa está rodando
    client = TestClient(create_app(s2))
    gate = threading.Event()
    started = threading.Event()

    def _blocking_job(_job):
        started.set()
        gate.wait(timeout=5.0)
        return {"ok": True}

    job = s2.jobs.submit("render", _blocking_job)
    assert started.wait(timeout=2.0)
    try:
        res = client.post("/api/projects", json={"name": "Outro"})
        assert res.status_code == 409
    finally:
        gate.set()
        _wait_job(client, job.id)

    # Após finalizar, criar projeto funciona normalmente
    res_ok = client.post("/api/projects", json={"name": "Outro"})
    assert res_ok.status_code == 200

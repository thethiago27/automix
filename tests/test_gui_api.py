"""Testes ponta a ponta da API e engine do AutoMix Studio GUI."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from automix.gui import StudioState, create_app


def _wait_job(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} excedeu timeout de {timeout}s")


def test_gui_full_studio_workflow(tmp_path: Path) -> None:
    state = StudioState(workspace_dir=tmp_path / "studio_ws")
    app = create_app(state)
    client = TestClient(app)

    # 1. Health & SPA index
    r = client.get("/api/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert "loop_out_blend" in health["styles"]
    assert "backspin" in health["effects"]
    assert "club" in health["mix_modes"]

    spa = client.get("/")
    assert spa.status_code == 200
    assert "AutoMix Studio" in spa.text

    # 2. Gerar Pack Demo (4 faixas musicais estéreo)
    demo_res = client.post("/api/tracks/demo")
    assert demo_res.status_code == 200
    demo_job = _wait_job(client, demo_res.json()["job_id"])
    assert demo_job["status"] == "done", demo_job.get("error")

    st = client.get("/api/state").json()
    assert len(st["tracks"]) == 4
    first_track = st["tracks"][0]
    tid = first_track["track_id"]

    # 3. Waveform RGB 3-bandas + Range audio streaming
    wf = client.get(f"/api/tracks/{tid}/waveform")
    assert wf.status_code == 200
    wf_data = wf.json()
    assert len(wf_data["waveform"]["amp"]) == 420
    assert len(wf_data["waveform"]["low"]) == 420
    assert len(wf_data["beats"]) > 20

    audio_r = client.get(f"/api/audio/track/{tid}", headers={"Range": "bytes=0-1023"})
    assert audio_r.status_code in (200, 206)
    assert len(audio_r.content) > 0

    # 4. Planejar AutoMix AI com DDSP + modos inteligentes
    plan_res = client.post(
        "/api/plan/auto",
        json={
            "energy_arc": "warmup_peak_cooldown",
            "mix_mode": "club",
            "creativity": "club",
            "allow_loops": True,
            "allow_cuts": True,
            "target_lufs": -14.0,
            "allow_pitch_shift": True,
            "use_stems": False,
            "add_track_fx": True,
            "ddsp_steps": 30,
        },
    )
    assert plan_res.status_code == 200
    plan_job = _wait_job(client, plan_res.json()["job_id"])
    assert plan_job["status"] == "done", plan_job.get("error")

    plan = client.get("/api/state").json()["plan"]
    assert plan is not None
    assert len(plan["tracks"]) == 4
    assert len(plan["transitions"]) == 3

    # 5. Editar transição (incluindo loop_a/fx_out) + recalcular métricas em tempo real
    upd_tr = client.put(
        "/api/plan/transitions/0",
        json={
            "style": "loop_out_blend",
            "beats": 16,
            "template": "bass_swap",
            "loop_a": {"at_beat": 0.0, "length_beats": 4.0, "repeats": 4, "mode": "ramp_hpf", "role": "loop_out"},
        },
    )
    assert upd_tr.status_code == 200
    tr0_data = upd_tr.json()["plan"]["transitions"][0]
    assert tr0_data["style"] == "loop_out_blend"
    assert tr0_data["loop_a"] is not None
    assert "ddsp_loss" in tr0_data["metrics"]

    # 5b. Testar limpeza de loop_a + estilo backspin_cut coerente
    upd_tr2 = client.put(
        "/api/plan/transitions/0",
        json={"style": "backspin_cut", "clear_loop_a": True},
    )
    assert upd_tr2.status_code == 200
    assert upd_tr2.json()["plan"]["transitions"][0]["loop_a"] is None
    assert upd_tr2.json()["plan"]["transitions"][0]["fx_out"]["kind"] == "backspin"

    # Restaura filter_sweep para seguir o fluxo
    upd_tr3 = client.put(
        "/api/plan/transitions/0",
        json={"style": "filter_sweep", "beats": 16, "clear_fx_out": True},
    )
    assert upd_tr3.status_code == 200

    # 6. Otimizar transição isolada via PyTorch DDSP
    opt_tr = client.post("/api/plan/transitions/0/optimize", json={"steps": 30, "style": "bass_swap"})
    assert opt_tr.status_code == 200
    assert "ddsp_metrics" in opt_tr.json()

    # 7. Audição de transição única + espectrograma Mel
    aud_tr = client.post("/api/plan/transitions/0/audition")
    assert aud_tr.status_code == 200
    aud_data = aud_tr.json()
    assert aud_data["audio_url"].startswith("/api/audio/artifact/")
    assert len(aud_data["mel_spectrogram"]) == 56

    # 8. Editar Cues & Pitch na faixa do plano + Reordenar setlist
    upd_trk = client.put("/api/plan/tracks/0", json={"pitch_shift_semitones": 1, "gain_db": -0.5})
    assert upd_trk.status_code == 200
    assert upd_trk.json()["plan"]["tracks"][0]["pitch_shift_semitones"] == 1

    orig_ids = [t["id"] for t in upd_trk.json()["plan"]["tracks"]]
    reordered = [orig_ids[1], orig_ids[0], orig_ids[2], orig_ids[3]]
    re_res = client.post("/api/plan/reorder", json={"order": reordered})
    assert re_res.status_code == 200
    assert [t["id"] for t in re_res.json()["plan"]["tracks"]] == reordered

    # 9. Roundtrip YAML bidirecional
    yaml_text = re_res.json()["plan"]["yaml"]
    yaml_res = client.put("/api/plan/yaml", json={"yaml_text": yaml_text})
    assert yaml_res.status_code == 200

    # 10. FX Lab preview (incluindo novo efeito trans_gate) + anexar ao MixPlan
    fx_res = client.post(
        "/api/fx/preview",
        json={
            "track_id": tid,
            "kind": "trans_gate",
            "at_beat": 16,
            "duration_beats": 4,
            "params": {"subdivision": 0.25, "duty": 0.45, "depth": 0.9},
        },
    )
    assert fx_res.status_code == 200
    assert fx_res.json()["wet_url"].startswith("/api/audio/artifact/")

    fx_apply = client.post(
        "/api/fx/apply-to-plan",
        json={"track_id": tid, "kind": "echo_out", "at_beat": 12, "duration_beats": 4, "params": {}},
    )
    assert fx_apply.status_code == 200

    # 11. Matriz Camelot
    cam = client.get("/api/camelot/matrix")
    assert cam.status_code == 200
    assert len(cam.json()["tracks"]) == 4

    # 12. Renderizar Mix Masterizado + Prévia + Diagnóstico PNG
    rend_res = client.post("/api/render", json={"format": "wav", "include_preview": True})
    assert rend_res.status_code == 200
    rend_job = _wait_job(client, rend_res.json()["job_id"], timeout=60.0)
    assert rend_job["status"] == "done", rend_job.get("error")
    assert rend_job["result"]["diagnostic_url"] is not None
    assert rend_job["result"]["true_peak_db"] <= -0.5

    # 13. Treinamento rápido da Rede Neural com histórico por época
    tr_res = client.post(
        "/api/train",
        json={
            "output_name": "test_policy.pt",
            "epochs": 4,
            "n_pairs": 24,
            "batch_size": 12,
            "lr": 0.003,
            "device": "cpu",
        },
    )
    assert tr_res.status_code == 200
    tr_job = _wait_job(client, tr_res.json()["job_id"], timeout=45.0)
    assert tr_job["status"] == "done", tr_job.get("error")
    assert len(tr_job["result"]["history"]) == 4
    assert Path(tr_job["result"]["checkpoint_path"]).exists()
    # Sem revisões por IA ainda: nenhuma transição revisada e sem comparação com a regra
    assert tr_job["result"]["reviewed_examples"] == 0
    assert tr_job["result"]["reviewed_val_net_agreement"] is None
    assert tr_job["result"]["val_style_accuracy"] is not None
    st_after = client.get("/api/state").json()
    assert st_after["training_data"] == {
        "reviewed_transitions": 0, "style_changed": 0, "flag_forced": 0, "free_changes": 0, "unknown_origin": 0,
    }
    assert st_after["last_train"]["checkpoint_path"] == tr_job["result"]["checkpoint_path"]

    # 14. Teste de escuta às cegas: regra fixa × modelo recém-treinado, na transição 0
    ckpt = tr_job["result"]["checkpoint_path"]
    patch = client.patch(f"/api/projects/{st_after['project']['id']}", json={"active_model_path": ckpt})
    assert patch.status_code == 200
    ab = client.post("/api/plan/transitions/0/ab-test")
    assert ab.status_code == 200
    ab_job = _wait_job(client, ab.json()["job_id"], timeout=90.0)
    assert ab_job["status"] == "done", ab_job.get("error")
    ab_res = ab_job["result"]
    if ab_res["same_style"]:
        assert ab_res["style"] in health["styles"]
    else:
        assert ab_res["a"]["audio_url"] != ab_res["b"]["audio_url"]
        # Às cegas: nem a resposta nem os arquivos dizem qual versão é a regra e qual é o modelo
        assert not ({"rule_style", "net_style", "slots"} & set(ab_res))
        assert all(w not in ab_res[s]["audio_url"] for s in ("a", "b") for w in ("rule", "net", "regra"))
        assert client.get(ab_res["a"]["audio_url"]).status_code == 200
        vote = client.post(f"/api/ab-tests/{ab_res['test_id']}/vote", json={"choice": "same"}).json()
        assert vote["winner"] == "tie" and {vote["a_is"], vote["b_is"]} == {"rule", "net"}
        assert client.get("/api/state").json()["listening_tests"]["model"]["ties"] == 1

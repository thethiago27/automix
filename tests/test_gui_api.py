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

    # 1. Health & API root
    r = client.get("/api/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert "loop_out_blend" in health["styles"]
    assert "backspin" in health["effects"]
    assert "club" in health["mix_modes"]

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["ui"] == "macos-native"
    assert "AutoMix Studio" in root.json()["name"]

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

    # 5b. Testar limpeza de loop_a + estilo backspin_cut coerente + metadados de cues
    assert "cue_out_a" in tr0_data and "cue_in_b" in tr0_data
    upd_tr2 = client.put(
        "/api/plan/transitions/0",
        json={"style": "backspin_cut", "clear_loop_a": True},
    )
    assert upd_tr2.status_code == 200
    assert upd_tr2.json()["plan"]["transitions"][0]["loop_a"] is None
    assert upd_tr2.json()["plan"]["transitions"][0]["fx_out"]["kind"] == "backspin"

    # 5c. Troca para vinyl_brake_cut substitui fx_out incompatível;
    #     para bass_swap limpa exit FX; para stem_vocal_bridge ativa stems
    upd_tr_vb = client.put("/api/plan/transitions/0", json={"style": "vinyl_brake_cut"})
    assert upd_tr_vb.status_code == 200
    assert upd_tr_vb.json()["plan"]["transitions"][0]["fx_out"]["kind"] == "vinyl_brake"

    upd_tr_bs = client.put("/api/plan/transitions/0", json={"style": "bass_swap"})
    assert upd_tr_bs.status_code == 200
    assert upd_tr_bs.json()["plan"]["transitions"][0]["fx_out"] is None

    upd_tr_sv = client.put("/api/plan/transitions/0", json={"style": "stem_vocal_bridge"})
    assert upd_tr_sv.status_code == 200
    sv_data = upd_tr_sv.json()["plan"]["transitions"][0]
    assert sv_data["use_stems"] is True
    assert sv_data["stem_mode"] in ("vocal_bridge_a", "vocal_duck_a")

    # Mashup pela interface: as curvas viram as abertas do mashup e, ao sair dele, voltam ao equal-power
    upd_tr_mash = client.put("/api/plan/transitions/0", json={"stem_mode": "vocal_mashup_a"})
    assert upd_tr_mash.status_code == 200
    mash = upd_tr_mash.json()["plan"]["transitions"][0]
    assert (mash["use_stems"], mash["stem_mode"]) == (True, "vocal_mashup_a")
    assert all(g == 1.0 for g in mash["curves"]["gain_b"])
    opt_mash = client.post("/api/plan/transitions/0/optimize", json={"steps": 20})
    assert opt_mash.status_code == 200
    assert all(g == 1.0 for g in opt_mash.json()["plan"]["transitions"][0]["curves"]["gain_b"])
    upd_tr_back = client.put("/api/plan/transitions/0", json={"stem_mode": "vocal_bridge_a"})
    assert upd_tr_back.status_code == 200
    assert upd_tr_back.json()["plan"]["transitions"][0]["curves"]["gain_b"][0] == 0.0

    # Troca para crossfade: limpa FX, loops e stems e aplica equal-power puro (EQ plano 1.0, filtro 0.0)
    upd_tr_xf = client.put("/api/plan/transitions/0", json={"style": "crossfade"})
    assert upd_tr_xf.status_code == 200
    xf_data = upd_tr_xf.json()["plan"]["transitions"][0]
    assert xf_data["style"] == "crossfade"
    assert xf_data["fx_out"] is None and xf_data["fx_in"] is None
    assert xf_data["loop_a"] is None and xf_data["loop_b"] is None
    assert xf_data["use_stems"] is False and xf_data["stem_mode"] == "none"
    assert all(v == 1.0 for v in xf_data["curves"]["eq_a_low"])
    assert all(v == 1.0 for v in xf_data["curves"]["eq_b_low"])
    assert all(v == 0.0 for v in xf_data["curves"]["filter_a_knob"])
    assert all(v == 0.0 for v in xf_data["curves"]["filter_b_knob"])
    opt_xf = client.post("/api/plan/transitions/0/optimize", json={"steps": 20, "style": "crossfade"})
    assert opt_xf.status_code == 200
    assert all(v == 1.0 for v in opt_xf.json()["plan"]["transitions"][0]["curves"]["eq_a_low"])
    assert opt_xf.json()["ddsp_metrics"]["improvement_pct"] == 0.0

    # Restaura filter_sweep para seguir o fluxo
    upd_tr3 = client.put(
        "/api/plan/transitions/0",
        json={"style": "filter_sweep", "beats": 16, "use_stems": False, "clear_fx_out": True},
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

    # 12. Renderizar Mix Masterizado + Prévia + Diagnóstico PNG + Tracklist + CUE
    rend_res = client.post("/api/render", json={"format": "wav", "include_preview": True})
    assert rend_res.status_code == 200
    rend_job = _wait_job(client, rend_res.json()["job_id"], timeout=60.0)
    assert rend_job["status"] == "done", rend_job.get("error")
    rend_out = rend_job["result"]
    assert rend_out["diagnostic_url"] is not None
    assert rend_out["true_peak_db"] <= -0.5
    assert len(rend_out["tracklist"]) == 4
    assert rend_out["tracklist"][0]["timestamp"] == "00:00"
    assert rend_out["cue_url"].startswith("/api/audio/artifact/")
    cue_resp = client.get(rend_out["cue_url"])
    assert cue_resp.status_code == 200
    assert "TRACK 01 AUDIO" in cue_resp.text and "TRACK 04 AUDIO" in cue_resp.text

    # 12b. Testar Desfazer / Refazer e criação com subconjunto de músicas (`track_ids`)
    before_undo_style = client.get("/api/plan").json()["plan"]["transitions"][0]["style"]
    u1 = client.post("/api/plan/undo")
    assert u1.status_code == 200
    assert u1.json()["plan"]["can_redo"] is True
    r1 = client.post("/api/plan/redo")
    assert r1.status_code == 200
    assert r1.json()["plan"]["transitions"][0]["style"] == before_undo_style

    subset_ids = [t["track_id"] for t in st["tracks"][:2]]
    sub_res = client.post("/api/plan/auto", json={"track_ids": subset_ids, "ddsp_steps": 20})
    assert sub_res.status_code == 200
    sub_job = _wait_job(client, sub_res.json()["job_id"])
    assert sub_job["status"] == "done", sub_job.get("error")
    assert len(client.get("/api/plan").json()["plan"]["tracks"]) == 2
    # Restaura o mix completo via undo antes das próximas etapas
    restore = client.post("/api/plan/undo")
    assert restore.status_code == 200
    assert len(restore.json()["plan"]["tracks"]) == 4

    # 13. Sem treino manual: o modelo embutido vem pronto (igual à regra) e o estado diz o que ele aprendeu
    st_after = client.get("/api/state").json()
    assert not ({"training_data", "train_history", "last_train", "models", "listening_tests"} & set(st_after))
    assert st_after["learning"]["votes"] == 0 and st_after["learning"]["preferences"] == 0
    assert client.post("/api/train", json={"epochs": 2}).status_code in (404, 405)

    # 14. Comparação às cegas na transição 0: o estilo do mix contra outra opção, sem precisar de modelo
    ab = client.post("/api/plan/transitions/0/ab-test")
    assert ab.status_code == 200
    ab_job = _wait_job(client, ab.json()["job_id"], timeout=90.0)
    assert ab_job["status"] == "done", ab_job.get("error")
    ab_res = ab_job["result"]
    assert ab_res["same_style"] is False
    assert ab_res["a"]["audio_url"] != ab_res["b"]["audio_url"]
    # Às cegas: nem a resposta nem os arquivos dizem o que é cada versão
    assert not ({"styles", "roles", "rule_style", "current_style", "model_style", "slots"} & set(ab_res))
    assert all(
        w not in ab_res[s]["audio_url"]
        for s in ("a", "b") for w in ("alternative", "model", "rule", "net", "regra", "mix_")
    )
    assert client.get(ab_res["a"]["audio_url"]).status_code == 200
    # "Nenhuma" + o estilo que usaria: ensina na hora (o escolhido ganha dos dois que tocaram)
    tr0_style = client.get("/api/plan").json()["plan"]["transitions"][0]["style"]
    vote = client.post(
        f"/api/ab-tests/{ab_res['test_id']}/vote", json={"choice": "neither", "preferred_style": "echo_out"},
    ).json()
    assert vote["winner"] == "neither" and vote["preferred_style"] == "echo_out"
    assert {vote["a_style"], vote["b_style"]} != {"echo_out"}
    assert tr0_style in (vote["a_style"], vote["b_style"])  # um dos lados é o que está no mix
    assert "mix" in (vote["a_role"], vote["b_role"]) or tr0_style == "echo_out"
    shown = [vote["a_style"], vote["b_style"]]
    assert {(x["winner"], x["loser"]) for x in vote["learned"]} == {("echo_out", s) for s in shown if s != "echo_out"}
    assert vote["learning"]["votes"] == 1
    assert client.get("/api/state").json()["learning"]["votes"] == 1

    # 14b. Excluir os estilos já rejeitados gera um par novo, sem eles
    ab2 = client.post("/api/plan/transitions/0/ab-test", json={"exclude_styles": shown})
    assert ab2.status_code == 200
    ab2_job = _wait_job(client, ab2.json()["job_id"], timeout=90.0)
    assert ab2_job["status"] == "done", ab2_job.get("error")
    ab2_res = ab2_job["result"]
    assert ab2_res["same_style"] is False
    vote2 = client.post(f"/api/ab-tests/{ab2_res['test_id']}/vote", json={"choice": "a"}).json()
    assert vote2["a_style"] != vote2["b_style"]
    assert vote2["a_style"] not in shown and vote2["b_style"] not in shown
    assert [(x["winner"], x["loser"]) for x in vote2["learned"]] == [(vote2["a_style"], vote2["b_style"])]
    assert vote2["learning"]["votes"] == 2

    # 14c. Excluir quase todos os estilos sinaliza opções esgotadas (exhausted=True)
    ab_ex = client.post("/api/plan/transitions/0/ab-test", json={"exclude_styles": health["styles"][:-1]})
    assert ab_ex.status_code == 200
    ab_ex_job = _wait_job(client, ab_ex.json()["job_id"], timeout=45.0)
    assert ab_ex_job["status"] == "done", ab_ex_job.get("error")
    assert ab_ex_job["result"]["same_style"] is True
    assert ab_ex_job["result"]["exhausted"] is True

    # 14d. "Recomeçar do zero" volta à regra sem apagar os votos gravados
    reset = client.post("/api/learning/reset").json()
    assert reset["votes"] == 0
    assert client.get("/api/learning").json()["preferences"] == 0


def test_gui_native_launcher_and_server_only(tmp_path: Path, monkeypatch) -> None:
    import urllib.request

    import automix.gui.app as gui_app
    from automix.gui.app import _find_or_build_native_app, launch_gui, main

    fake_bin = tmp_path / "AutoMixStudio"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")

    assert _find_or_build_native_app(fake_bin) == fake_bin.resolve()
    monkeypatch.setenv("AUTOMIX_APP_BINARY", str(fake_bin))
    assert _find_or_build_native_app() == fake_bin.resolve()
    monkeypatch.delenv("AUTOMIX_APP_BINARY", raising=False)

    launched_cmds: list[list[str]] = []

    class _DummyProc:
        def __init__(self, cmd: list[str], *args, **kwargs) -> None:
            launched_cmds.append(list(cmd))
            self._cmd = list(cmd)

        def wait(self, timeout: float | None = None) -> int:
            # Enquanto o processo nativo está "aberto", o backend FastAPI deve responder em --backend-url
            backend_url = self._cmd[2]
            with urllib.request.urlopen(f"{backend_url}/api/health", timeout=2.0) as resp:
                assert resp.status == 200
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    monkeypatch.setattr(gui_app.subprocess, "Popen", _DummyProc)

    rc = launch_gui(
        host="127.0.0.1",
        port=0,
        app_binary=fake_bin,
        workspace=tmp_path / "ws_native",
    )
    assert rc == 0
    assert len(launched_cmds) == 1
    assert launched_cmds[0][0] == str(fake_bin.resolve())
    assert launched_cmds[0][1] == "--backend-url"
    assert launched_cmds[0][2].startswith("http://127.0.0.1:")

    # Testa CLI main() com --server-only encerrando via KeyboardInterrupt
    orig_sleep = gui_app.time.sleep

    def _interrupt_on_loop(seconds: float) -> None:
        if seconds >= 0.2:
            raise KeyboardInterrupt
        orig_sleep(seconds)

    monkeypatch.setattr(gui_app.time, "sleep", _interrupt_on_loop)
    rc_srv = main(["--server-only", "--workspace", str(tmp_path / "ws_srv")])
    assert rc_srv == 0


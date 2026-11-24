"""Apple MusicUnderstanding na borda: cache `.analysis.json` por backend e API da GUI para o app Swift."""

from __future__ import annotations

import dataclasses
import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import automix.analysis.features as features_mod
import automix.gui.server as server_mod
import automix.render.engine as engine_mod
from automix.analysis import analysis_backend_satisfied, analyze_track
from automix.domain import KeySegment, MusicalKey, TrackAnalysis
from automix.gui import StudioState, create_app
from automix.io import save_analysis
from tests.test_apple_music import _synth_rhythmic_wav


def _apple_version(ana: TrackAnalysis) -> TrackAnalysis:
    n = len(ana.profile)
    half = n // 2
    return dataclasses.replace(
        ana,
        analysis_backend="apple_music",
        drum_activity=tuple(0.8 for _ in range(n)),
        bass_activity=tuple(0.0 if i < half else 0.7 for i in range(n)),
        other_activity=tuple(0.4 for _ in range(n)),
        pace_by_beat=tuple(15.0 if i < half else 30.0 for i in range(n)),
        key_segments=(
            KeySegment(0, half, MusicalKey.parse("8A")),
            KeySegment(half, n, MusicalKey.parse("9A")),
        ),
        phrase_boundaries=(0, 8, 16),
        loudness_short_term=tuple(-12.0 for _ in range(n)),
    )


def test_backend_satisfied_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    # `auto` nunca força reanálise da biblioteca antiga
    assert analysis_backend_satisfied("librosa", "auto")
    assert analysis_backend_satisfied("apple_music", "auto")
    # `librosa` explícito exige cache librosa (sempre disponível: não entra em loop)
    assert analysis_backend_satisfied("librosa", "librosa")
    assert not analysis_backend_satisfied("apple_music", "librosa")

    monkeypatch.setattr(features_mod, "is_apple_music_available", lambda **kw: True)
    assert not analysis_backend_satisfied("librosa", "apple")
    assert analysis_backend_satisfied("apple_music", "apple")
    assert analysis_backend_satisfied("apple_music+librosa", "apple")
    # Apple indisponível: aceita o cache, senão reanalisaria a cada chamada sem nunca mudar
    monkeypatch.setattr(features_mod, "is_apple_music_available", lambda **kw: False)
    assert analysis_backend_satisfied("librosa", "apple")

    real_find_spec = importlib.util.find_spec

    def _spec(installed: bool):
        return lambda name, *a: (object() if installed else None) if name == "beat_this" else real_find_spec(name, *a)

    monkeypatch.setattr(importlib.util, "find_spec", _spec(False))
    assert analysis_backend_satisfied("librosa", "neural")
    monkeypatch.setattr(importlib.util, "find_spec", _spec(True))
    assert not analysis_backend_satisfied("librosa", "neural")
    assert analysis_backend_satisfied("beat_this", "neural")


def test_analyze_or_load_reanalyzes_only_for_explicit_available_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = _synth_rhythmic_wav(tmp_path / "faixa.wav", bpm=124.0, duration_s=8.0)
    cached = analyze_track(wav, analysis_backend="librosa")
    save_analysis(cached, wav.with_suffix(".analysis.json"))

    calls: list[str] = []

    def _fake_analyze(p, **kw):
        calls.append(kw["analysis_backend"])
        return _apple_version(cached)

    monkeypatch.setattr(engine_mod, "analyze_track", _fake_analyze)
    monkeypatch.setattr(features_mod, "is_apple_music_available", lambda **kw: True)

    ana, _ = engine_mod.analyze_or_load(wav, analysis_backend="auto")
    assert ana.analysis_backend == "librosa" and calls == []  # cache antigo vale no `auto`

    ana, jpath = engine_mod.analyze_or_load(wav, analysis_backend="apple")
    assert calls == ["apple"] and ana.analysis_backend == "apple_music"
    # O novo resultado foi gravado: a próxima chamada `apple` já sai do cache
    ana2, _ = engine_mod.analyze_or_load(wav, analysis_backend="apple")
    assert calls == ["apple"] and ana2.analysis_backend == "apple_music"
    assert len(ana2.key_segments) == 2 and jpath.exists()


def test_gui_api_exposes_apple_layers_and_backend_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _synth_rhythmic_wav(tmp_path / "apple_track.wav", bpm=124.0, duration_s=8.0)
    ana = _apple_version(analyze_track(wav, analysis_backend="librosa"))
    n = len(ana.profile)

    state = StudioState(workspace_dir=tmp_path / "ws")
    rec = state.upsert_track(wav, ana, None)
    summary = rec.summary_dict()
    assert summary["analysis_backend"] == "apple_music"
    assert summary["mean_pace"] == pytest.approx(22.5)
    assert summary["key_changes"] == 1

    client = TestClient(create_app(state))
    wf = client.get(f"/api/tracks/{rec.track_id}/waveform").json()
    assert wf["analysis_backend"] == "apple_music"
    assert set(wf["instruments"]) == {"vocal", "drum", "bass", "other"}
    assert all(len(v) == n for v in wf["instruments"].values())
    assert wf["instruments"]["bass"][0] == 0.0 and wf["instruments"]["bass"][-1] == pytest.approx(0.7)
    assert len(wf["pace"]) == n
    assert [ks["key"] for ks in wf["key_segments"]] == ["8A", "9A"]
    assert wf["phrase_boundaries"] == [0, 8, 16]
    assert len(wf["loudness_short_term"]) == n

    # Análise antiga: camadas vazias (o app esconde as trilhas), nada quebra
    legacy = dataclasses.replace(ana, analysis_backend="librosa", drum_activity=(), bass_activity=(),
                                 other_activity=(), pace_by_beat=(), key_segments=(), phrase_boundaries=(),
                                 loudness_short_term=())
    rec_legacy = state.upsert_track(wav, legacy, None)
    wf_legacy = client.get(f"/api/tracks/{rec_legacy.track_id}/waveform").json()
    assert wf_legacy["analysis_backend"] == "librosa"
    assert all(v == [] for v in wf_legacy["instruments"].values()) and wf_legacy["pace"] == []
    assert rec_legacy.summary_dict()["mean_pace"] is None

    # Importação aceita o backend e o repassa para a análise; valor inválido é 422
    seen: list[str] = []

    def _fake_analyze_or_load(p, **kw):
        seen.append(kw["analysis_backend"])
        return ana, wav.with_suffix(".analysis.json")

    monkeypatch.setattr(server_mod, "analyze_or_load", _fake_analyze_or_load)
    r = client.post("/api/tracks/import", json={"paths": [str(wav)], "analysis_backend": "librosa"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job.get("error")
    assert seen == ["librosa"]
    bad = client.post("/api/tracks/import", json={"paths": [str(wav)], "analysis_backend": "magic"})
    assert bad.status_code == 422
    assert np.isfinite(summary["lufs"])

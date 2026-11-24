"""Cache `.analysis.json`: só vale para o áudio que o gerou, no estado atual do arquivo."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import automix.render.engine as engine_mod
from automix.analysis import analysis_matches_audio, analyze_track
from automix.domain import TrackAnalysis
from automix.gui import StudioState
from automix.io import load_analysis, load_analysis_for, save_analysis
from automix.render import analyze_or_load


def _write_audio(path: Path, seconds: float, freq: float = 220.0, sr: int = 22050) -> Path:
    """Senoide estéreo; mesmos argumentos geram o mesmo conteúdo."""
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    y = 0.3 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    return path


@pytest.fixture(scope="module")
def base_analysis(tmp_path_factory: pytest.TempPathFactory) -> TrackAnalysis:
    wav = _write_audio(tmp_path_factory.mktemp("base") / "base.wav", seconds=6.0)
    return analyze_track(wav, prefer_neural_beats=False, analysis_backend="librosa")


@pytest.fixture
def analyzed(monkeypatch: pytest.MonkeyPatch, base_analysis: TrackAnalysis) -> list[str]:
    """Troca a análise real por uma barata, que registra o arquivo analisado e copia a duração real dele."""
    calls: list[str] = []

    def _fake_analyze(p, **kw):
        calls.append(Path(p).name)
        return dataclasses.replace(base_analysis, file=str(p), duration=float(sf.info(str(p)).duration))

    monkeypatch.setattr(engine_mod, "analyze_track", _fake_analyze)
    return calls


def test_same_stem_files_do_not_share_analysis(tmp_path: Path, analyzed: list[str]) -> None:
    wav = _write_audio(tmp_path / "track.wav", seconds=3.0)
    flac = _write_audio(tmp_path / "track.flac", seconds=5.0)

    ana_wav, json_wav = analyze_or_load(wav)
    ana_flac, json_flac = analyze_or_load(flac)

    assert analyzed == ["track.wav", "track.flac"]
    assert json_wav != json_flac and json_wav.exists() and json_flac.exists()
    assert ana_wav.duration == pytest.approx(3.0, abs=0.05)
    assert ana_flac.duration == pytest.approx(5.0, abs=0.05)

    # Segunda rodada: os dois saem do cache, cada um com a própria análise, em qualquer ordem
    again_flac, again_json_flac = analyze_or_load(flac)
    again_wav, again_json_wav = analyze_or_load(wav)
    assert analyzed == ["track.wav", "track.flac"]
    assert (again_json_wav, again_json_flac) == (json_wav, json_flac)
    assert again_wav.duration == pytest.approx(3.0, abs=0.05)
    assert again_flac.duration == pytest.approx(5.0, abs=0.05)


def test_replaced_audio_is_reanalyzed(tmp_path: Path, analyzed: list[str]) -> None:
    wav = _write_audio(tmp_path / "faixa.wav", seconds=3.0)
    _, jpath = analyze_or_load(wav)
    original_mtime_ns = wav.stat().st_mtime_ns

    # Outro áudio no mesmo caminho, mantendo a data antiga (como uma cópia que preserva a data)
    _write_audio(wav, seconds=5.0)
    os.utime(wav, ns=(original_mtime_ns, original_mtime_ns))
    ana, jpath2 = analyze_or_load(wav)
    assert analyzed == ["faixa.wav", "faixa.wav"]
    assert jpath2 == jpath and ana.duration == pytest.approx(5.0, abs=0.05)

    # Mesmo tamanho em bytes, conteúdo diferente
    _write_audio(wav, seconds=5.0, freq=330.0)
    os.utime(wav, ns=(original_mtime_ns + 10**9, original_mtime_ns + 10**9))
    analyze_or_load(wav)
    assert analyzed == ["faixa.wav"] * 3

    analyze_or_load(wav)
    assert analyzed == ["faixa.wav"] * 3  # agora o cache vale


def test_touched_or_copied_audio_keeps_its_cache(tmp_path: Path, analyzed: list[str]) -> None:
    """Só a data mudou (cópia de pasta, restauração de backup): o conteúdo decide e a biblioteca não é reanalisada."""
    src_dir = tmp_path / "origem"
    src_dir.mkdir()
    wav = _write_audio(src_dir / "faixa.wav", seconds=3.0)
    _, jpath = analyze_or_load(wav)

    touched_ns = wav.stat().st_mtime_ns + 5 * 10**9
    os.utime(wav, ns=(touched_ns, touched_ns))
    analyze_or_load(wav)
    assert analyzed == ["faixa.wav"]
    # A impressão digital foi atualizada: a próxima leitura valida sem reler o áudio
    assert json.loads(jpath.read_text(encoding="utf-8"))["source"]["mtime_ns"] == touched_ns

    copy_dir = tmp_path / "copia"
    copy_dir.mkdir()
    shutil.copyfile(jpath, copy_dir / jpath.name)
    shutil.copyfile(wav, copy_dir / wav.name)  # `copyfile` não preserva a data
    ana, _ = analyze_or_load(copy_dir / wav.name)
    assert analyzed == ["faixa.wav"] and ana.duration == pytest.approx(3.0, abs=0.05)


def test_corrupt_cache_is_reanalyzed_and_rewritten(tmp_path: Path, analyzed: list[str]) -> None:
    wav = _write_audio(tmp_path / "faixa.wav", seconds=3.0)
    _, jpath = analyze_or_load(wav)
    jpath.write_text(jpath.read_text(encoding="utf-8")[:200], encoding="utf-8")  # gravação interrompida

    ana, jpath2 = analyze_or_load(wav)

    assert analyzed == ["faixa.wav", "faixa.wav"]
    assert jpath2 == jpath and ana.duration == pytest.approx(3.0, abs=0.05)
    assert load_analysis(jpath).duration == pytest.approx(3.0, abs=0.05)
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignora permissão de pasta")
def test_read_only_folder_still_returns_analysis(tmp_path: Path, analyzed: list[str]) -> None:
    folder = tmp_path / "somente_leitura"
    folder.mkdir()
    wav = _write_audio(folder / "faixa.wav", seconds=3.0)
    folder.chmod(0o555)
    try:
        ana, jpath = analyze_or_load(wav)
    finally:
        folder.chmod(0o755)

    assert analyzed == ["faixa.wav"]
    assert ana.duration == pytest.approx(3.0, abs=0.05) and not jpath.exists()


def _legacy_cache(audio: Path, analysis: TrackAnalysis) -> Path:
    """Cache no formato antigo (sem `source`) ao lado de `audio`, gravado depois dele."""
    sidecar = audio.with_suffix(".analysis.json")
    save_analysis(dataclasses.replace(analysis, file=str(audio)), sidecar)
    assert "source" not in json.loads(sidecar.read_text(encoding="utf-8"))
    return sidecar


def test_analysis_matches_audio_compares_duration_peak_and_loudness(
    tmp_path: Path, base_analysis: TrackAnalysis,
) -> None:
    wav = _write_audio(tmp_path / "faixa.wav", seconds=6.0)  # mesmo conteúdo analisado em `base_analysis`
    assert analysis_matches_audio(base_analysis, wav)

    longer = dataclasses.replace(base_analysis, duration=base_analysis.duration + 0.5)
    hotter = dataclasses.replace(base_analysis, true_peak_db=base_analysis.true_peak_db + 0.5)
    louder = dataclasses.replace(base_analysis, lufs=base_analysis.lufs + 0.5)
    assert not analysis_matches_audio(longer, wav)
    assert not analysis_matches_audio(hotter, wav)
    assert not analysis_matches_audio(louder, wav)
    # Com a Apple, o LUFS gravado é o dela, não o nosso: não entra na comparação
    assert analysis_matches_audio(dataclasses.replace(louder, analysis_backend="apple_music"), wav)


@pytest.mark.parametrize(
    "replacement",
    [
        pytest.param({"seconds": 5.0}, id="outra-duracao"),
        pytest.param({"seconds": 6.0, "freq": 2000.0}, id="mesma-duracao-outro-conteudo"),
    ],
)
def test_legacy_cache_detects_audio_swapped_keeping_an_older_date(
    tmp_path: Path, analyzed: list[str], base_analysis: TrackAnalysis, replacement: dict[str, float],
) -> None:
    """Regressão: sem impressão digital valia a data, e um áudio trocado por outro mais antigo passava."""
    wav = _write_audio(tmp_path / "faixa.wav", seconds=6.0)
    sidecar = _legacy_cache(wav, base_analysis)

    _write_audio(wav, **replacement)
    older_ns = sidecar.stat().st_mtime_ns - 5 * 10**9
    os.utime(wav, ns=(older_ns, older_ns))

    analyze_or_load(wav)
    assert analyzed == ["faixa.wav"]


def test_legacy_cache_matching_the_audio_is_kept_whatever_the_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analyzed: list[str], base_analysis: TrackAnalysis,
) -> None:
    """O conteúdo decide, não a data: a biblioteca já analisada é conferida uma vez, não refeita."""
    checked: list[str] = []
    real_check = engine_mod.analysis_matches_audio

    def _counting_check(analysis, path):
        checked.append(Path(path).name)
        return real_check(analysis, path)

    monkeypatch.setattr(engine_mod, "analysis_matches_audio", _counting_check)
    wav = _write_audio(tmp_path / "faixa.wav", seconds=6.0)
    sidecar = _legacy_cache(wav, base_analysis)
    newer_ns = sidecar.stat().st_mtime_ns + 5 * 10**9
    os.utime(wav, ns=(newer_ns, newer_ns))  # cópia sem preservar datas: áudio "mais novo" que o cache

    ana, jpath = analyze_or_load(wav)

    assert analyzed == [] and jpath == sidecar
    assert ana.duration == pytest.approx(6.0, abs=0.01) and len(ana.grid.times) == len(base_analysis.grid.times)
    # O cache ganhou a impressão digital: daqui em diante valida sem decodificar o áudio
    source = json.loads(sidecar.read_text(encoding="utf-8"))["source"]
    assert (source["size"], source["mtime_ns"], len(source["sha1"])) == (wav.stat().st_size, newer_ns, 40)
    analyze_or_load(wav)
    assert analyzed == [] and checked == ["faixa.wav"]


def test_legacy_cache_needs_content_check_and_matching_name(tmp_path: Path, base_analysis: TrackAnalysis) -> None:
    wav = _write_audio(tmp_path / "track.wav", seconds=6.0)
    flac = _write_audio(tmp_path / "track.flac", seconds=6.0)  # mesmo conteúdo, outro arquivo
    sidecar = _legacy_cache(wav, base_analysis)

    # Sem conferir o conteúdo não há como confiar num cache antigo
    assert load_analysis_for(wav, sidecar) is None
    # Gerado para outro arquivo de mesmo nome-base: não vale, mesmo com áudio idêntico
    assert load_analysis_for(flac, sidecar, verify_legacy=analysis_matches_audio) is None
    assert "source" not in json.loads(sidecar.read_text(encoding="utf-8"))

    assert load_analysis_for(wav, sidecar, verify_legacy=analysis_matches_audio) is not None


def test_gui_leaves_legacy_cache_to_the_analysis_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analyzed: list[str], base_analysis: TrackAnalysis,
) -> None:
    """Abrir projeto não decodifica áudio: a faixa com cache antigo vai para a fila e o job confere o conteúdo."""
    monkeypatch.setenv("AUTOMIX_HOME", str(tmp_path / "home"))
    folder = tmp_path / "musicas"
    folder.mkdir()
    wav = _write_audio(folder / "faixa.wav", seconds=6.0)
    _legacy_cache(wav, base_analysis)

    state = StudioState(workspace_dir=tmp_path / "ws")
    _, pending = state.open_project_path(folder)
    assert [p.name for p in pending] == ["faixa.wav"] and not state._tracks

    # O que o job de análise faz com a fila: confere e reaproveita o cache, sem reanalisar
    ana, jpath = analyze_or_load(wav)
    assert analyzed == []
    state.upsert_track(wav, ana, jpath)
    state.save_project()

    reopened = StudioState(workspace_dir=tmp_path / "ws")
    _, pending = reopened.open_project_path(folder)
    assert pending == [] and [r.path.name for r in reopened._tracks.values()] == ["faixa.wav"]


def test_gui_does_not_load_another_files_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, analyzed: list[str],
) -> None:
    monkeypatch.setenv("AUTOMIX_HOME", str(tmp_path / "home"))
    folder = tmp_path / "musicas"
    folder.mkdir()
    wav = _write_audio(folder / "track.wav", seconds=3.0)
    flac = _write_audio(folder / "track.flac", seconds=5.0)
    analyze_or_load(wav)

    # Pasta com `track.wav` já analisado e `track.flac` não: o FLAC entra na fila, não herda a análise do WAV
    state = StudioState(workspace_dir=tmp_path / "ws")
    _, pending = state.open_project_path(folder)
    assert [p.name for p in pending] == ["track.flac"]
    assert [(r.path.name, round(r.analysis.duration)) for r in state._tracks.values()] == [("track.wav", 3)]

    ana_flac, json_flac = analyze_or_load(flac)
    state.upsert_track(flac, ana_flac, json_flac)
    state.save_project()

    # Áudio trocado no mesmo caminho com o app fechado: ao reabrir, a faixa volta para a fila de análise
    _write_audio(wav, seconds=4.0)
    reopened = StudioState(workspace_dir=tmp_path / "ws")
    _, pending = reopened.open_project_path(folder)
    assert [p.name for p in pending] == ["track.wav"]
    assert [(r.path.name, round(r.analysis.duration)) for r in reopened._tracks.values()] == [("track.flac", 5)]

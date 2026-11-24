"""Testes unitários e de integração da camada Apple MusicUnderstanding (domínio, adaptador, projeções e CLI)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import automix.analysis.apple_music as apple_mod
import automix.analysis.features as features_mod
from automix.analysis import (
    AppleKeyRange,
    AppleKeyResult,
    AppleLoudnessResult,
    AppleMusicAnalysisError,
    AppleMusicResult,
    ApplePaceResult,
    AppleRangedValue,
    AppleRhythmResult,
    AppleStructureResult,
    AppleTimedValue,
    AppleTimeRange,
    analyze_batch_with_apple_music,
    analyze_track,
    analyze_with_apple_music,
    beat_grid_from_apple,
    clear_availability_cache,
    find_analyzer_binary,
    find_cue_candidates,
    is_apple_music_available,
    parse_apple_music_json,
    project_key_segments,
    project_ranged_values_to_beats,
    project_structure_boundaries,
    project_timed_series_to_beats,
    segment_structure,
    tonic_to_pitch_class,
)
from automix.cli import build_parser
from automix.cli import main as cli_main
from automix.domain import BeatGrid, BeatSpectralProfile, KeySegment, MusicalKey, Section, TrackAnalysis


def _make_profile(n: int = 64) -> BeatSpectralProfile:
    rms = np.full(n, 0.30, dtype=np.float32)
    low_db = np.full(n, -16.0, dtype=np.float32)
    mid_db = np.full(n, -15.0, dtype=np.float32)
    high_db = np.full(n, -20.0, dtype=np.float32)
    peak = np.ones(n, dtype=np.float32)
    cent = np.full(n, 1600.0, dtype=np.float32)
    flat = np.full(n, 0.12, dtype=np.float32)
    perc = np.full(n, 0.55, dtype=np.float32)
    voc = np.zeros(n, dtype=np.float32)
    chroma = np.full((12, n), 0.05, dtype=np.float32)
    chroma[[9, 0, 4], :] = 0.90  # A minor
    mfcc = np.zeros((13, n), dtype=np.float32)
    return BeatSpectralProfile(
        rms=rms,
        low_db=low_db,
        mid_db=mid_db,
        high_db=high_db,
        peak=peak,
        centroid=cent,
        flatness=flat,
        percussive_ratio=perc,
        vocal_activity=voc,
        chroma=chroma,
        mfcc=mfcc,
    )


def _synth_rhythmic_wav(path: Path, bpm: float = 124.0, duration_s: float = 10.0, sr: int = 44100) -> Path:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    beat_sec = 60.0 / bpm
    n_beats = int(duration_s / beat_sec)

    # Pad em Lá menor (A3, C4, E4)
    f_a = 220.0
    pad = 0.16 * (
        np.sin(2.0 * np.pi * f_a * t)
        + 0.75 * np.sin(2.0 * np.pi * (f_a * 2.0 ** (3.0 / 12.0)) * t)
        + 0.65 * np.sin(2.0 * np.pi * (f_a * 2.0 ** (7.0 / 12.0)) * t)
    )
    left = pad.copy()
    right = pad.copy()

    for b in range(n_beats):
        i0 = int(round(b * beat_sec * sr))
        if i0 >= n:
            break
        k_len = min(int(0.13 * sr), n - i0)
        kt = np.arange(k_len, dtype=np.float64) / sr
        f_inst = 50.0 + 95.0 * np.exp(-kt * 40.0)
        kick = 0.55 * np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-kt * 18.0)
        left[i0 : i0 + k_len] += kick
        right[i0 : i0 + k_len] += kick

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    stereo /= max(1.0, float(np.max(np.abs(stereo))) * 1.1)
    sf.write(str(path), stereo.T, sr, subtype="PCM_16")
    return path


# ---------------------------------------------------------------------------
# 1. JSON Parsing & Tonic Mapping
# ---------------------------------------------------------------------------


def test_parse_apple_music_json_full_contract() -> None:
    payload = {
        "schema_version": 1,
        "path": "/tmp/track.mp3",
        "available": True,
        "rhythm": {
            "bpm": 128.0,
            "beats": [0.5 * i for i in range(16)],
            "bars": [0.0, 2.0, 4.0, 6.0],
        },
        "key": {
            "ranges": [
                {"start": 0.0, "end": 8.0, "tonic": "a", "pitch_class": 9, "mode": "minor"},
            ],
        },
        "loudness": {
            "integrated": -8.42,
            "peak": -0.31,
            "momentary": [{"time": 0.4, "value": -12.1}, {"time": 0.8, "value": -9.0}],
            "short_term": [{"time": 3.0, "value": -9.5}, {"time": 6.0, "value": -8.2}],
        },
        "pace": {
            "ranges": [{"start": 0.0, "end": 4.0, "value": 85.0}, {"start": 4.0, "end": 8.0, "value": 102.5}],
        },
        "structure": {
            "sections": [{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
            "segments": [{"start": 0.0, "end": 2.0}],
            "phrases": [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 4.0}],
        },
        "instrument_activity": {
            "activity": {
                "vocal": [{"time": 0.0, "value": 0.02}, {"time": 4.0, "value": 0.85}],
                "drum": [{"time": 0.0, "value": 0.90}],
                "bass": [{"time": 0.0, "value": 0.75}],
                "other": [{"time": 0.0, "value": 0.40}],
            },
            "ranges": {
                "vocal": [{"start": 4.0, "end": 8.0}],
                "drum": [{"start": 0.0, "end": 8.0}],
                "bass": [{"start": 0.0, "end": 8.0}],
                "other": [{"start": 0.0, "end": 8.0}],
            },
        },
    }
    res = parse_apple_music_json(json.dumps(payload))
    assert res.schema_version == 1
    assert res.available is True
    assert res.rhythm is not None and res.rhythm.bpm == pytest.approx(128.0)
    assert len(res.rhythm.beats) == 16
    assert res.key is not None and res.key.ranges[0].pitch_class == 9
    assert res.loudness is not None and res.loudness.integrated == pytest.approx(-8.42)
    assert res.pace is not None and len(res.pace.ranges) == 2
    assert res.structure is not None and len(res.structure.phrases) == 2
    assert res.instrument_activity is not None
    assert len(res.instrument_activity.activity["vocal"]) == 2
    assert len(res.instrument_activity.ranges["vocal"]) == 1


def test_all_17_swift_tonic_spellings() -> None:
    expected = {
        "c": 0,
        "cSharp": 1,
        "dFlat": 1,
        "d": 2,
        "dSharp": 3,
        "eFlat": 3,
        "e": 4,
        "f": 5,
        "fSharp": 6,
        "gFlat": 6,
        "g": 7,
        "gSharp": 8,
        "aFlat": 8,
        "a": 9,
        "aSharp": 10,
        "bFlat": 10,
        "b": 11,
    }
    for tonic, pc in expected.items():
        assert tonic_to_pitch_class(tonic) == pc
        kr = AppleKeyRange.from_dict({"start": 0.0, "end": 10.0, "tonic": tonic, "mode": "minor"})
        assert kr is not None
        assert kr.pitch_class == pc


# ---------------------------------------------------------------------------
# 2. Pure Projections (BeatGrid, Timed Series, Ranged Values, Key, Structure)
# ---------------------------------------------------------------------------


def test_beat_grid_from_apple_4_4_3_4_and_fallbacks() -> None:
    # 4/4 a 120 BPM (0.5s/batida), downbeats em 1, 5, 9, 13
    beats_4 = tuple(0.2 + 0.5 * i for i in range(20))
    bars_4 = tuple(beats_4[i] + 0.01 for i in (1, 5, 9, 13, 17))
    g4 = beat_grid_from_apple(AppleRhythmResult(bpm=120.0, beats=beats_4, bars=bars_4), duration=12.0)
    assert g4 is not None
    assert g4.beats_per_bar == 4
    assert g4.downbeats == (1, 5, 9, 13, 17)
    assert g4.downbeat_phase == 1
    assert g4.bpm == pytest.approx(120.0, abs=0.05)

    # 3/4 (valsa) a 150 BPM (0.4s/batida), downbeats em 0, 3, 6, 9, 12
    beats_3 = tuple(0.4 * i for i in range(18))
    bars_3 = tuple(beats_3[i] for i in (0, 3, 6, 9, 12, 15))
    g3 = beat_grid_from_apple(AppleRhythmResult(bpm=150.0, beats=beats_3, bars=bars_3), duration=10.0)
    assert g3 is not None
    assert g3.beats_per_bar == 3
    assert g3.downbeats == (0, 3, 6, 9, 12, 15)

    # Poucas batidas (< 8) ou vazio -> None
    assert beat_grid_from_apple(None, duration=10.0) is None
    assert beat_grid_from_apple(AppleRhythmResult(bpm=120.0, beats=(), bars=()), duration=10.0) is None
    assert beat_grid_from_apple(
        AppleRhythmResult(bpm=120.0, beats=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), bars=(0.0,)),
        duration=10.0,
    ) is None

    # Sem bars -> fallback seguro para beats_per_bar=4
    g_no_bars = beat_grid_from_apple(AppleRhythmResult(bpm=120.0, beats=beats_4, bars=()), duration=12.0)
    assert g_no_bars is not None
    assert g_no_bars.beats_per_bar == 4
    assert g_no_bars.downbeats == ()


def test_project_timed_series_and_ranged_values_to_beats() -> None:
    grid = BeatGrid.regular(bpm=120.0, count=16, offset=0.0)  # cada batida = 0.5s

    # Série densa dentro das batidas + intervalo esparso interpolado
    series = [
        AppleTimedValue(time=0.1, value=0.2),
        AppleTimedValue(time=0.3, value=0.6),  # batida 0 [0.0, 0.5) -> média 0.4
        AppleTimedValue(time=0.6, value=0.8),  # batida 1 [0.5, 1.0) -> 0.8
        AppleTimedValue(time=2.25, value=0.4),  # batida 4 [2.0, 2.5) -> 0.4; batidas 2 e 3 interpoladas
    ]
    arr = project_timed_series_to_beats(series, grid, default=0.0, clip_range=(0.0, 1.0))
    assert arr.shape == (16,)
    assert arr[0] == pytest.approx(0.4, abs=1e-4)
    assert arr[1] == pytest.approx(0.8, abs=1e-4)
    assert 0.4 < arr[2] < 0.8
    assert arr[4] == pytest.approx(0.4, abs=1e-4)
    # Série vazia retorna default
    empty_arr = project_timed_series_to_beats([], grid, default=-14.0)
    assert np.allclose(empty_arr, -14.0)

    # Intervalos (pace): [0.0, 2.0) -> 80.0, [2.0, 4.0) -> 120.0, com fronteira exata em batida 4
    ranges = [
        AppleRangedValue(start=0.0, end=2.0, value=80.0),
        AppleRangedValue(start=2.0, end=4.0, value=120.0),
    ]
    pace = project_ranged_values_to_beats(ranges, grid, default=0.0)
    assert pace.shape == (16,)
    assert np.allclose(pace[:4], 80.0)
    assert np.allclose(pace[4:8], 120.0)
    assert np.allclose(pace[8:], 0.0)

    # Intervalo que cruza meio de batida ([0.0, 0.25) -> 60 e [0.25, 0.50) -> 100 => média ponderada = 80)
    split_ranges = [
        AppleRangedValue(start=0.0, end=0.25, value=60.0),
        AppleRangedValue(start=0.25, end=0.50, value=100.0),
    ]
    split_proj = project_ranged_values_to_beats(split_ranges, grid)
    assert split_proj[0] == pytest.approx(80.0, abs=1e-4)


def test_project_key_segments_single_modulation_enharmonic_and_chroma_crosscheck() -> None:
    grid = BeatGrid.regular(bpm=120.0, count=32, offset=0.0)  # 0..16s

    # Croma forte em Lá menor (A, C, E, B, D, F, G)
    chroma_am = np.zeros((12, 32), dtype=np.float32)
    for pc, w in ((9, 1.0), (0, 0.80), (4, 0.85), (11, 0.35), (2, 0.45), (5, 0.45), (7, 0.50)):
        chroma_am[pc, :] = w

    # 1. Chave única + concordância com croma -> alta confiança
    single = [AppleKeyRange(start=0.0, end=16.0, tonic="a", pitch_class=9, mode="minor")]
    k1, c1, segs1 = project_key_segments(single, grid, chroma_am)
    assert k1 == MusicalKey.parse("8A")
    assert len(segs1) == 1
    assert segs1[0] == KeySegment(0, 32, MusicalKey.parse("8A"))
    assert 0.80 <= c1 <= 1.0

    # 2. Chave relativa (C major vs croma A minor) -> confiança intermediária
    rel = [AppleKeyRange(start=0.0, end=16.0, tonic="c", pitch_class=0, mode="major")]
    k_rel, c_rel, _ = project_key_segments(rel, grid, chroma_am)
    assert k_rel == MusicalKey.parse("8B")

    # 3. Chave conflitante (F# major / gFlat major vs croma A minor) -> confiança penalizada
    clash = [AppleKeyRange(start=0.0, end=16.0, tonic="gFlat", pitch_class=6, mode="major")]
    k_clash, c_clash, _ = project_key_segments(clash, grid, chroma_am)
    assert k_clash == MusicalKey.parse("2B")  # F#/Gb major
    assert c1 > c_rel > c_clash
    assert 0.0 <= c_clash <= 1.0

    # 4. Modulação no meio da faixa: Am (0..10s = 20 batidas) -> Bm (10..16s = 12 batidas)
    mod = [
        AppleKeyRange(start=0.0, end=10.0, tonic="a", pitch_class=9, mode="minor"),
        AppleKeyRange(start=10.0, end=16.0, tonic="b", pitch_class=11, mode="minor"),
    ]
    k_mod, c_mod, segs_mod = project_key_segments(mod, grid, chroma_am)
    assert k_mod == MusicalKey.parse("8A")  # dominante por duração (10s > 6s)
    assert len(segs_mod) == 2
    assert segs_mod[0] == KeySegment(0, 20, MusicalKey.parse("8A"))
    assert segs_mod[1] == KeySegment(20, 32, MusicalKey.parse("10A"))
    assert 0.0 <= c_mod <= 1.0

    # 5. Grafias enarmônicas adjacentes (cSharp minor + dFlat minor) fundidas num único KeySegment
    enharm = [
        AppleKeyRange.from_dict({"start": 0.0, "end": 8.0, "tonic": "cSharp", "mode": "minor"}),
        AppleKeyRange.from_dict({"start": 8.0, "end": 16.0, "tonic": "dFlat", "mode": "minor"}),
    ]
    enharm_clean = [r for r in enharm if r is not None]
    k_enh, _, segs_enh = project_key_segments(enharm_clean, grid, None)
    assert k_enh == MusicalKey.parse("12A")
    assert len(segs_enh) == 1
    assert segs_enh[0] == KeySegment(0, 32, MusicalKey.parse("12A"))


def test_project_structure_boundaries() -> None:
    grid = BeatGrid.regular(bpm=120.0, count=64, offset=0.0)  # 0.5s/beat -> 32s total
    struct = AppleStructureResult(
        sections=(
            AppleTimeRange(0.0, 8.0),
            AppleTimeRange(8.0, 24.0),
            AppleTimeRange(24.0, 32.0),
        ),
        segments=(AppleTimeRange(0.0, 4.0),),
        phrases=(
            AppleTimeRange(0.0, 4.0),
            AppleTimeRange(4.0, 8.0),
            AppleTimeRange(8.0, 16.0),
            AppleTimeRange(16.0, 24.0),
        ),
    )
    sec_b, phr_b = project_structure_boundaries(struct, grid)
    assert sec_b == (16, 48)
    assert phr_b == (0, 8, 16, 32, 48)

    # Fallback para segments quando sections está vazio
    seg_only = AppleStructureResult(
        sections=(),
        segments=(AppleTimeRange(0.0, 6.0), AppleTimeRange(6.0, 16.0)),
        phrases=(),
    )
    sec_fb, phr_fb = project_structure_boundaries(seg_only, grid)
    assert sec_fb == (12, 32)
    assert phr_fb == ()


# ---------------------------------------------------------------------------
# 3. Structure & Cue Candidates with Apple Signals
# ---------------------------------------------------------------------------


def test_segment_structure_and_cues_with_apple_signals() -> None:
    n = 128
    grid = BeatGrid.regular(bpm=128.0, count=n)
    # Perfil espectral propositalmente suave para testar classificação guiada por Apple signals:
    # [0..16) intro, [16..32) buildup (pace sobe + snare/drum sem bass),
    # [32..64) drop (bass+drum altos), [64..96) breakdown (drum+bass zeram), [96..128) outro
    rms = np.full(n, 0.34, dtype=np.float32)
    rms[:16] = 0.20
    rms[16:32] = 0.33
    rms[32:64] = 0.46
    rms[64:96] = 0.30
    rms[96:] = 0.20

    low_db = np.full(n, -15.0, dtype=np.float32)
    low_db[32:64] = -10.0

    prof = BeatSpectralProfile(
        rms=rms,
        low_db=low_db,
        mid_db=np.full(n, -15.0, dtype=np.float32),
        high_db=np.full(n, -20.0, dtype=np.float32),
        peak=np.ones(n, dtype=np.float32),
        centroid=np.full(n, 1600.0, dtype=np.float32),
        flatness=np.full(n, 0.12, dtype=np.float32),
        percussive_ratio=np.full(n, 0.55, dtype=np.float32),
        vocal_activity=np.zeros(n, dtype=np.float32),
        chroma=np.full((12, n), 0.1, dtype=np.float32),
        mfcc=np.zeros((13, n), dtype=np.float32),
    )

    apple_sections = (16, 32, 64, 96)
    pace = np.full(n, 90.0, dtype=np.float32)
    pace[16:32] = np.linspace(80.0, 120.0, 16)
    pace[32:64] = 125.0
    pace[64:96] = 60.0

    bass = np.full(n, 0.20, dtype=np.float32)
    bass[16:32] = 0.10
    bass[32:64] = 0.90
    bass[64:96] = 0.08

    drum = np.full(n, 0.25, dtype=np.float32)
    drum[16:32] = 0.65
    drum[32:64] = 0.92
    drum[64:96] = 0.10

    secs = segment_structure(
        prof,
        grid,
        section_boundaries=apple_sections,
        pace_by_beat=pace,
        bass_activity=bass,
        drum_activity=drum,
    )
    by_start = {s.start_beat: s.label for s in secs}
    assert by_start[0] == "intro"
    assert by_start[16] == "buildup"
    assert by_start[32] == "drop"
    assert by_start[64] == "breakdown"
    assert by_start[96] == "outro"

    # Bônus de frase em find_cue_candidates: batida 8 (não-múltiplo de 16) supera batida 16 quando marcada como frase
    flat_prof = _make_profile(64)
    flat_prof.vocal_activity[:8] = 0.90  # vocal na entrada penaliza b=0 e b=4
    flat_grid = BeatGrid.regular(bpm=124.0, count=64)
    flat_secs = (Section(0, 64, "verse", 0.5),)
    cue_in_base, cue_out_base = find_cue_candidates(flat_prof, flat_secs, flat_grid, transition_beats=8)
    cue_in_phr, cue_out_phr = find_cue_candidates(
        flat_prof, flat_secs, flat_grid, transition_beats=8, phrase_boundaries=(8, 52),
    )
    assert cue_in_base[0] == 16
    assert cue_in_phr[0] == 8
    assert cue_out_base[0] == 48
    assert cue_out_phr[0] == 52


# ---------------------------------------------------------------------------
# 4. Domain Backward Compatibility & Round-Trip
# ---------------------------------------------------------------------------


def test_track_analysis_legacy_from_dict_roundtrip_and_helpers() -> None:
    grid = BeatGrid.regular(bpm=126.0, count=32)
    prof = _make_profile(32)
    # Confirma que BeatSpectralProfile mantém exatamente (N, 21) para compatibilidade de checkpoints PyTorch!
    assert prof.to_feature_matrix().shape == (32, 21)

    ana = TrackAnalysis(
        file="/music/test.wav",
        grid=grid,
        duration=15.2,
        key=MusicalKey.parse("8A"),
        key_confidence=0.88,
        lufs=-9.5,
        true_peak_db=-0.8,
        profile=prof,
        sections=(Section(0, 32, "drop", 0.8),),
        analysis_backend="apple_music",
        key_segments=(
            KeySegment(0, 16, MusicalKey.parse("8A")),
            KeySegment(16, 32, MusicalKey.parse("9A")),
        ),
        phrase_boundaries=(0, 8, 16, 24),
        pace_by_beat=tuple(90.0 + i for i in range(32)),
        drum_activity=tuple(0.8 for _ in range(32)),
        bass_activity=tuple(0.7 for _ in range(32)),
        other_activity=tuple(0.4 for _ in range(32)),
        loudness_short_term=tuple(-12.0 if i < 16 else -7.0 for i in range(32)),
    )

    # Helpers
    assert ana.mean_pace == pytest.approx(float(np.mean([90.0 + i for i in range(32)])))
    assert ana.key_at_range(0, 16) == MusicalKey.parse("8A")
    assert ana.key_at_range(16, 32) == MusicalKey.parse("9A")
    assert ana.key_at_range(12, 28) == MusicalKey.parse("9A")  # 12 batidas em 9A vs 4 em 8A
    assert ana.local_lufs_at_range(0, 16) == pytest.approx(-12.0)
    assert ana.local_lufs_at_range(16, 32) == pytest.approx(-7.0)
    assert ana.local_lufs_at_range(8, 24) == pytest.approx(-9.5)

    # Round-trip completo com novos campos
    d = ana.to_dict()
    rebuilt = TrackAnalysis.from_dict(d)
    assert rebuilt.analysis_backend == "apple_music"
    assert rebuilt.key_segments == ana.key_segments
    assert rebuilt.phrase_boundaries == (0, 8, 16, 24)
    assert len(rebuilt.pace_by_beat) == 32
    assert len(rebuilt.drum_activity) == 32
    assert len(rebuilt.bass_activity) == 32
    assert len(rebuilt.other_activity) == 32
    assert len(rebuilt.loudness_short_term) == 32
    assert rebuilt.local_lufs_at_range(16, 32) == pytest.approx(-7.0)

    # Retrocompatibilidade: dict legado sem nenhum dos novos campos
    legacy_dict = dict(d)
    for k in (
        "analysis_backend",
        "key_segments",
        "phrase_boundaries",
        "pace_by_beat",
        "drum_activity",
        "bass_activity",
        "other_activity",
        "loudness_short_term",
    ):
        legacy_dict.pop(k)
    legacy = TrackAnalysis.from_dict(legacy_dict)
    assert legacy.analysis_backend == "librosa"
    assert legacy.key_segments == ()
    assert legacy.phrase_boundaries == ()
    assert legacy.pace_by_beat == ()
    assert legacy.mean_pace is None
    assert legacy.key_at_range(0, 16) == legacy.key
    assert legacy.local_lufs_at_range(0, 16) == pytest.approx(legacy.lufs)


# ---------------------------------------------------------------------------
# 5. Binary Discovery, Availability, Error Handling & Batch NDJSON
# ---------------------------------------------------------------------------


def test_binary_discovery_availability_and_error_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_availability_cache()

    # Env override inexistente -> None
    monkeypatch.setenv("AUTOMIX_ANALYZER_BINARY", str(tmp_path / "missing_bin"))
    assert find_analyzer_binary() is None

    # Env override executável -> localizado
    fake_bin = tmp_path / "AutoMixAnalyzer"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("AUTOMIX_ANALYZER_BINARY", str(fake_bin))
    assert find_analyzer_binary() == fake_bin

    # Non-macOS nunca quebra e retorna False
    monkeypatch.setattr(apple_mod.sys, "platform", "linux")
    assert is_apple_music_available(force_refresh=True) is False
    assert analyze_with_apple_music(fake_bin) is None

    # macOS com --check cacheado
    monkeypatch.setattr(apple_mod.sys, "platform", "darwin")
    calls = {"n": 0}

    def _fake_check(cmd, **kwargs):
        calls["n"] += 1
        return SimpleNamespace(returncode=0, stdout=json.dumps({"available": True}), stderr="")

    monkeypatch.setattr(apple_mod.subprocess, "run", _fake_check)
    clear_availability_cache()
    assert is_apple_music_available() is True
    assert is_apple_music_available() is True
    assert calls["n"] == 1  # veio do cache!

    # Arquivo .ogg sem transcode_unsupported -> fallback transparente para None
    ogg = tmp_path / "demo.ogg"
    ogg.write_bytes(b"OggS")
    assert analyze_with_apple_music(ogg, transcode_unsupported=False) is None

    # Timeout -> None (strict=False) ou AppleMusicAnalysisError (strict=True)
    wav = _synth_rhythmic_wav(tmp_path / "t.wav", duration_s=5.0)

    def _raise_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(apple_mod.subprocess, "run", _raise_timeout)
    assert analyze_with_apple_music(wav, timeout=1.0, strict=False) is None
    with pytest.raises(AppleMusicAnalysisError) as exc_to:
        analyze_with_apple_music(wav, timeout=1.0, strict=True)
    assert exc_to.value.code == "timeout"

    # DRM: o Swift emite `has_protected_content` (AppleMusicAnalyzerError.errorCode)
    def _drm_error(cmd, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=json.dumps({"error": "Protected asset", "code": "has_protected_content"}),
        )

    monkeypatch.setattr(apple_mod.subprocess, "run", _drm_error)
    assert analyze_with_apple_music(wav, strict=False) is None
    with pytest.raises(AppleMusicAnalysisError) as exc_drm:
        analyze_with_apple_music(wav, strict=True)
    assert exc_drm.value.code == "has_protected_content"
    assert "DRM" in str(exc_drm.value)

    # Invalid JSON
    def _bad_json(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout="not-json{", stderr="")

    monkeypatch.setattr(apple_mod.subprocess, "run", _bad_json)
    assert analyze_with_apple_music(wav, strict=False) is None
    with pytest.raises(AppleMusicAnalysisError) as exc_json:
        analyze_with_apple_music(wav, strict=True)
    assert exc_json.value.code == "invalid_json"


def test_analyze_audio_sends_decoded_pcm_as_lossless_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Apple precisa ver o MESMO PCM que o render toca (sem priming de MP3/AAC do CoreAudio)."""
    fake_bin = tmp_path / "AutoMixAnalyzer"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("AUTOMIX_ANALYZER_BINARY", str(fake_bin))
    monkeypatch.setattr(apple_mod.sys, "platform", "darwin")

    rng = np.random.default_rng(7)
    stereo = (0.4 * rng.standard_normal((2, 22050))).astype(np.float32)
    stereo[0, 100] = 1.25  # acima de 0 dBFS: o WAV FLOAT não pode ceifar
    seen: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        wav_path = Path(cmd[1])
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        seen["suffix"] = wav_path.suffix
        seen["wav"] = wav_path
        seen["sr"] = sr
        seen["data"] = data.T.copy()
        payload = {"schema_version": 1, "path": str(wav_path), "available": True,
                   "rhythm": {"bpm": 120.0, "beats": [0.5 * i for i in range(12)], "bars": [0.0, 2.0, 4.0]}}
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(apple_mod.subprocess, "run", _fake_run)
    source = tmp_path / "Minha Faixa (remix).mp3"
    res = apple_mod.analyze_audio_with_apple_music(stereo, 44100, source_path=source)

    assert res is not None and res.rhythm is not None
    assert res.path == str(source.resolve())  # o resultado aponta para a faixa original, não para o WAV
    assert seen["suffix"] == ".wav" and seen["sr"] == 44100
    np.testing.assert_array_equal(seen["data"], stereo)  # bit a bit: mesma linha do tempo e sem ceifar
    assert not Path(seen["wav"]).exists()  # WAV temporário apagado ao final

    # Mono vira estéreo; fora do macOS cai no fallback sem chamar o binário
    res_mono = apple_mod.analyze_audio_with_apple_music(stereo[0], 44100, source_path=source)
    assert res_mono is not None and seen["data"].shape == (2, 22050)
    monkeypatch.setattr(apple_mod.sys, "platform", "linux")
    assert apple_mod.analyze_audio_with_apple_music(stereo, 44100, source_path=source) is None


def test_analyze_batch_ndjson_mixed_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "AutoMixAnalyzer"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("AUTOMIX_ANALYZER_BINARY", str(fake_bin))
    monkeypatch.setattr(apple_mod.sys, "platform", "darwin")

    p1 = _synth_rhythmic_wav(tmp_path / "ok.wav", duration_s=5.0)
    p2 = _synth_rhythmic_wav(tmp_path / "drm.wav", duration_s=5.0)
    p3 = tmp_path / "skip.ogg"
    p3.write_bytes(b"OggS")

    ndjson = "\n".join([
        json.dumps({
            "schema_version": 1,
            "path": str(p1.resolve()),
            "available": True,
            "rhythm": {"bpm": 124.0, "beats": [0.5 * i for i in range(10)], "bars": [0.0, 2.0, 4.0]},
        }),
        json.dumps({
            "schema_version": 1,
            "path": str(p2.resolve()),
            "available": True,
            "error": "DRM protected",
            "code": "hasProtectedContent",
        }),
    ]) + "\n"

    def _fake_batch(cmd, **kwargs):
        assert "--batch" in cmd
        return SimpleNamespace(returncode=0, stdout=ndjson, stderr="")

    monkeypatch.setattr(apple_mod.subprocess, "run", _fake_batch)
    out = analyze_batch_with_apple_music([p1, p2, p3])
    assert out[p1] is not None and out[p1].rhythm is not None
    assert out[p2] is None
    assert out[p3] is None


# ---------------------------------------------------------------------------
# 6. Pipeline Integration (`analyze_track` mocked + CLI)
# ---------------------------------------------------------------------------


def test_analyze_track_with_mocked_apple_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _synth_rhythmic_wav(tmp_path / "house.wav", bpm=120.0, duration_s=10.0)
    beats = tuple(0.5 * i for i in range(20))
    bars = tuple(0.5 * i for i in range(0, 20, 4))

    mock_apple = AppleMusicResult(
        schema_version=1,
        path=str(wav.resolve()),
        available=True,
        rhythm=AppleRhythmResult(bpm=120.0, beats=beats, bars=bars),
        key=AppleKeyResult(ranges=(
            AppleKeyRange(start=0.0, end=5.0, tonic="a", pitch_class=9, mode="minor"),
            AppleKeyRange(start=5.0, end=10.0, tonic="e", pitch_class=4, mode="minor"),
        )),
        loudness=AppleLoudnessResult(
            integrated=-10.5,
            peak=-0.5,
            momentary=(),
            short_term=(
                AppleTimedValue(time=2.0, value=-12.0),
                AppleTimedValue(time=7.0, value=-9.0),
            ),
        ),
        pace=ApplePaceResult(ranges=(
            AppleRangedValue(start=0.0, end=5.0, value=82.0),
            AppleRangedValue(start=5.0, end=10.0, value=110.0),
        )),
        structure=AppleStructureResult(
            sections=(AppleTimeRange(0.0, 4.0), AppleTimeRange(4.0, 10.0)),
            segments=(),
            phrases=(AppleTimeRange(0.0, 2.0), AppleTimeRange(2.0, 4.0), AppleTimeRange(4.0, 8.0)),
        ),
        instrument_activity=apple_mod.AppleInstrumentActivityResult(
            activity={
                "vocal": tuple(
                    AppleTimedValue(time=0.5 * i + 0.1, value=0.90 if 8 <= i < 14 else 0.05) for i in range(20)
                ),
                "drum": tuple(AppleTimedValue(time=0.5 * i + 0.1, value=0.85) for i in range(20)),
                "bass": tuple(AppleTimedValue(time=0.5 * i + 0.1, value=0.70) for i in range(20)),
                "other": tuple(AppleTimedValue(time=0.5 * i + 0.1, value=0.35) for i in range(20)),
            },
            ranges={},
        ),
    )

    monkeypatch.setattr(features_mod, "is_apple_music_available", lambda **kw: True)
    monkeypatch.setattr(features_mod, "analyze_audio_with_apple_music", lambda stereo, sr, **kw: mock_apple)

    ana = analyze_track(wav, analysis_backend="auto", prefer_neural_beats=False)
    assert ana.analysis_backend == "apple_music"
    assert len(ana.grid) == 20
    assert ana.bpm == pytest.approx(120.0, abs=0.1)
    assert ana.lufs == pytest.approx(-10.5)
    assert len(ana.key_segments) == 2
    assert ana.key_at_range(0, 8) == MusicalKey.parse("8A")
    assert ana.key_at_range(12, 18) == MusicalKey.parse("9A")
    # Verifica que vocal_activity veio do override Apple ML (e não do bandpass Mid/Side!)
    assert float(np.mean(ana.profile.vocal_activity[8:14])) == pytest.approx(0.90, abs=1e-3)
    assert float(np.mean(ana.profile.vocal_activity[:6])) == pytest.approx(0.05, abs=1e-3)
    assert len(ana.drum_activity) == 20
    assert len(ana.bass_activity) == 20
    assert len(ana.other_activity) == 20
    assert len(ana.pace_by_beat) == 20
    assert len(ana.loudness_short_term) == 20
    assert ana.phrase_boundaries == (0, 4, 8, 16)
    assert ana.profile.to_feature_matrix().shape == (20, 21)

    # Fallback gracioso quando Apple retorna None
    monkeypatch.setattr(features_mod, "analyze_audio_with_apple_music", lambda stereo, sr, **kw: None)
    ana_fb = analyze_track(wav, analysis_backend="apple", prefer_neural_beats=False)
    assert ana_fb.analysis_backend == "librosa"
    assert len(ana_fb.grid) >= 8
    assert ana_fb.key_segments == ()

    # Backend explícito librosa ignora Apple mesmo disponível
    monkeypatch.setattr(
        features_mod,
        "analyze_audio_with_apple_music",
        lambda stereo, sr, **kw: (_ for _ in ()).throw(AssertionError("não deveria chamar Apple no backend librosa")),
    )
    ana_lib = analyze_track(wav, analysis_backend="librosa")
    assert ana_lib.analysis_backend == "librosa"


def test_cli_analysis_backend_flags_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    for cmd in (
        ["analyze", "a.wav", "--analysis-backend", "librosa"],
        ["auto", "a.wav", "b.wav", "--analysis-backend", "apple", "--no-neural"],
        ["fx", "a.wav", "--effect", "echo_out", "--analysis-backend", "neural"],
        ["train", "a.wav", "--analysis-backend", "auto"],
    ):
        ns = parser.parse_args(cmd)
        assert ns.analysis_backend in ("auto", "apple", "neural", "librosa")

    wav = _synth_rhythmic_wav(tmp_path / "cli_demo.wav", bpm=122.0, duration_s=8.0)
    rc = cli_main(["analyze", str(wav), "--analysis-backend", "librosa"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "backend=librosa" in captured.out


# ---------------------------------------------------------------------------
# 7. Optional Real Integration Test (macOS 27+ com AutoMixAnalyzer compilado)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform != "darwin" or not is_apple_music_available(),
    reason="AutoMixAnalyzer / Apple MusicUnderstanding não disponível neste ambiente",
)
def test_real_apple_music_understanding_integration(tmp_path: Path) -> None:
    wav = _synth_rhythmic_wav(tmp_path / "real_apple.wav", bpm=124.0, duration_s=12.0)
    ana = analyze_track(wav, analysis_backend="apple", prefer_neural_beats=False)
    assert ana.analysis_backend == "apple_music"
    assert len(ana.grid) >= 8
    assert math.isfinite(ana.lufs) and math.isfinite(ana.true_peak_db)
    rebuilt = TrackAnalysis.from_dict(ana.to_dict())
    assert rebuilt.analysis_backend == "apple_music"
    assert len(rebuilt.grid) == len(ana.grid)


def test_trim_silent_beat_edges_drops_mute_head_and_tail() -> None:
    """A grade da Apple vai até o fim do arquivo; batidas no silêncio do fade-out precisam sair."""
    sr = 8000
    period = 0.5
    n_beats = 30
    mono = np.zeros(int(n_beats * period * sr), dtype=np.float64)
    rng = np.random.default_rng(3)
    # Música só das batidas 2..24; o resto é silêncio (ou ruído 40 dB abaixo)
    mono[int(2 * period * sr) : int(25 * period * sr)] = 0.3 * rng.standard_normal(int(23 * period * sr))
    mono[int(25 * period * sr) :] = 0.003 * rng.standard_normal(len(mono) - int(25 * period * sr))
    grid = BeatGrid(times=tuple(period * i for i in range(n_beats)), downbeats=tuple(range(0, n_beats, 4)))

    trimmed = apple_mod.trim_silent_beat_edges(grid, mono, sr)
    assert len(trimmed) == 23
    assert trimmed.times[0] == pytest.approx(1.0) and trimmed.times[-1] == pytest.approx(12.0)
    # Downbeats 4, 8, ..., 24 viram 2, 6, ..., 22 na grade cortada (mesmos instantes)
    assert trimmed.downbeats == (2, 6, 10, 14, 18, 22)
    assert [trimmed.times[d] for d in trimmed.downbeats] == [grid.times[d] for d in range(4, 25, 4)]

    # Intro suave a ~3% da mediana (-30 dB) fica; o mesmo nível no fim (fade-out) sai
    soft = mono.copy()
    soft[: int(2 * period * sr)] = 0.009 * rng.standard_normal(int(2 * period * sr))
    soft[int(25 * period * sr) :] = 0.009 * rng.standard_normal(len(soft) - int(25 * period * sr))
    kept = apple_mod.trim_silent_beat_edges(grid, soft, sr)
    assert kept.times[0] == pytest.approx(0.0) and kept.times[-1] == pytest.approx(12.0)

    # Faixa toda audível: grade intacta (mesmo objeto)
    loud = 0.3 * rng.standard_normal(len(mono))
    assert apple_mod.trim_silent_beat_edges(grid, loud, sr) is grid
    # Silêncio total ou pouca música: não corta (deixa o fallback decidir)
    assert apple_mod.trim_silent_beat_edges(grid, np.zeros_like(mono), sr) is grid


def test_apple_rhythm_problem_detects_half_time_and_inconsistent_grids() -> None:
    good = AppleRhythmResult(bpm=124.0, beats=tuple(i * 60.0 / 124.0 for i in range(40)), bars=())
    half = AppleRhythmResult(bpm=62.0, beats=tuple(i * 60.0 / 62.0 for i in range(20)), bars=())
    # Visto na prática: `bpm` diz 124 mas as batidas estão espaçadas como 125,8 BPM
    incoherent = AppleRhythmResult(bpm=124.0, beats=tuple(i * 0.4771 for i in range(40)), bars=())
    assert apple_mod.apple_rhythm_problem(good) is None
    # Andamento real variável: a mediana se afasta do `bpm`, mas a média (o que a Apple reporta) bate
    rng = np.random.default_rng(5)
    periods = np.r_[np.full(30, 0.540), np.full(10, 0.560)] + 0.002 * rng.standard_normal(40)
    beats_var = np.r_[0.0, np.cumsum(periods)]
    live = AppleRhythmResult(bpm=float(60.0 / np.mean(periods)), beats=tuple(beats_var), bars=())
    assert abs(60.0 / np.median(periods) - live.bpm) / live.bpm > 0.005
    assert apple_mod.apple_rhythm_problem(live) is None
    assert apple_mod.apple_rhythm_problem(half) == "out_of_range"
    assert apple_mod.apple_rhythm_problem(incoherent) == "inconsistent"
    assert apple_mod.apple_rhythm_problem(AppleRhythmResult(bpm=None, beats=(0.0, 0.5), bars=())) == "few_beats"
    assert apple_mod.apple_rhythm_problem(None) == "few_beats"


def test_normalize_grid_octave_doubles_half_time_and_halves_double_time() -> None:
    sr = 8000
    half = BeatGrid(times=tuple(0.25 + i * 60.0 / 62.0 for i in range(20)), downbeats=(0, 4, 8))
    doubled = apple_mod.normalize_grid_octave(half, np.zeros(sr * 22), sr)
    assert doubled.bpm == pytest.approx(124.0, abs=0.01)
    assert len(doubled) == 39 and doubled.downbeats == ()  # downbeats voltam a ser inferidos
    assert doubled.times[1] == pytest.approx(0.25 + 0.5 * 60.0 / 62.0)

    # 250 BPM com kicks só nas batidas ímpares: metade escolhe a fase dos kicks
    period = 60.0 / 250.0
    mono = np.zeros(int(sr * 12), dtype=np.float64)
    for k in range(1, 48, 2):
        i0 = int((0.1 + k * period) * sr)
        mono[i0 : i0 + 200] = np.sin(2 * np.pi * 60 * np.arange(200) / sr) * np.exp(-np.arange(200) / 60.0)
    fast = BeatGrid(times=tuple(0.1 + k * period for k in range(48)))
    halved = apple_mod.normalize_grid_octave(fast, mono, sr)
    assert halved.bpm == pytest.approx(125.0, abs=0.01)
    assert halved.times[0] == pytest.approx(0.1 + period)
    assert apple_mod.normalize_grid_octave(doubled, np.zeros(sr), sr) is doubled  # já na faixa: intacta


def test_analyze_track_retries_and_repairs_unreliable_apple_rhythm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = _synth_rhythmic_wav(tmp_path / "retry.wav", bpm=120.0, duration_s=10.0)
    good = AppleRhythmResult(bpm=120.0, beats=tuple(0.5 * i for i in range(20)), bars=tuple(2.0 * i for i in range(5)))
    half = AppleRhythmResult(bpm=60.0, beats=tuple(1.0 * i for i in range(10)), bars=())
    incoherent = AppleRhythmResult(bpm=120.0, beats=tuple(0.49 * i for i in range(20)), bars=())

    def _run(rhythms: list[AppleRhythmResult]) -> tuple[TrackAnalysis, list[object]]:
        calls: list[object] = []

        def _fake(stereo, sr, **kw):
            calls.append(kw.get("analyses"))
            r = rhythms[min(len(calls) - 1, len(rhythms) - 1)]
            return AppleMusicResult(schema_version=1, path=str(wav), available=True, rhythm=r)

        monkeypatch.setattr(features_mod, "analyze_audio_with_apple_music", _fake)
        return analyze_track(wav, analysis_backend="apple", prefer_neural_beats=False), calls

    # 1ª resposta em meio tempo, nova tentativa (só ritmo) volta certa
    ana, calls = _run([half, good])
    assert calls == [None, ["rhythm"]]
    assert ana.analysis_backend == "apple_music" and ana.bpm == pytest.approx(120.0, abs=0.1)

    # Meio tempo em todas as tentativas: corrige a oitava da grade Apple
    ana, calls = _run([half, half, half])
    assert len(calls) == 3 and ana.analysis_backend == "apple_music"
    assert ana.bpm == pytest.approx(120.0, abs=0.1) and len(ana.grid) >= 18

    # Incoerente sempre: grade do caminho antigo, resto da análise Apple mantido
    ana, calls = _run([incoherent, incoherent, incoherent])
    assert len(calls) == 3 and ana.analysis_backend == "apple_music+librosa"

    # Resposta boa de primeira: nenhuma nova tentativa
    ana, calls = _run([good])
    assert calls == [None] and ana.analysis_backend == "apple_music"


def test_dejitter_grid_fixes_trembling_beats_but_keeps_real_tempo_jumps() -> None:
    # Visto na prática: andamento médio certo (124), mas ~2/3 dos intervalos curtos (0,476) e ~1/3
    # longos (0,4995): a mediana (que define `BeatGrid.bpm`) cai nos curtos e dá ~126
    base = 60.0 / 124.0
    delta = 0.0078
    intervals = np.tile([base - delta, base + 2 * delta, base - delta], 16)
    times = np.r_[0.25, 0.25 + np.cumsum(intervals)]
    assert 60.0 / np.mean(intervals) == pytest.approx(124.0)
    shaky = BeatGrid(times=tuple(float(t) for t in times))
    assert abs(shaky.bpm - 124.0) > 1.0
    fixed = apple_mod.dejitter_grid(shaky)
    assert fixed.bpm == pytest.approx(124.0, abs=0.2)
    assert np.max(np.abs(np.asarray(fixed.times) - times)) < 0.02

    # Mudança real de andamento (meia música a 100, meia a 130): regularizar moveria batidas demais
    t1 = np.arange(40) * 0.6
    t2 = t1[-1] + 1.4 + np.arange(40) * (60.0 / 130.0)  # pausa de 1,4 s no meio
    jump = BeatGrid(times=tuple(float(t) for t in np.r_[t1, t2]))
    assert apple_mod.dejitter_grid(jump) is jump

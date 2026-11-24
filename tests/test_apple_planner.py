"""Fase 2 do Apple MusicUnderstanding: planner, seletor de cues/loops e revisor usando pace, tom local e instrumentos.

Regra de ouro testada aqui: sem os campos Apple, tudo sai exatamente como antes; com eles, as decisões mudam
só onde o sinal novo tem algo a dizer (bateria ausente, baixo duplicado, modulação, intensidade rítmica).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from automix.domain import KeySegment, MusicalKey, TrackAnalysis, harmonic_compatibility, transition_bass_overlap
from automix.planner import (
    AutoMixPlanner,
    PlanOptions,
    edge_harmonic_score,
    find_best_loop_in,
    select_cue_pair,
    track_energy,
    transition_edge_score,
)
from automix.planner.auto import _apple_window_metrics
from automix.planner.sequencer import bpm_compatibility, timbre_similarity
from automix.reviewer.audit import audit_mix_plan
from tests.test_ml_and_planner import _make_structured_long_track, _make_track

_APPLE_METRIC_KEYS = {"drum_a", "drum_b", "bass_a", "bass_b", "bass_overlap", "pace_a", "pace_b"}


def _with_apple(
    track: TrackAnalysis,
    *,
    drum: float | np.ndarray = 0.8,
    bass: float | np.ndarray = 0.7,
    other: float | np.ndarray = 0.5,
    pace: float | np.ndarray | None = None,
    key_segments: tuple[KeySegment, ...] = (),
    phrase_boundaries: tuple[int, ...] = (),
) -> TrackAnalysis:
    n = len(track.profile)

    def _arr(v: float | np.ndarray) -> tuple[float, ...]:
        a = np.full(n, float(v)) if np.isscalar(v) else np.asarray(v, dtype=np.float64)
        assert a.shape == (n,)
        return tuple(float(x) for x in a)

    return dataclasses.replace(
        track,
        analysis_backend="apple_music",
        drum_activity=_arr(drum),
        bass_activity=_arr(bass),
        other_activity=_arr(other),
        pace_by_beat=_arr(pace) if pace is not None else (),
        key_segments=key_segments,
        phrase_boundaries=phrase_boundaries,
    )


def _legacy_edge_score(a: TrackAnalysis, b: TrackAnalysis) -> float:
    """Fórmula do sequenciador antes da Fase 2 (cópia literal) para provar o no-op."""
    s_bpm = bpm_compatibility(a.bpm, b.bpm)
    s_harm = harmonic_compatibility(a.key, b.key, allow_pitch_shift=True).score
    s_timbre = timbre_similarity(a.embedding, b.embedding)
    e_jump = b.mean_energy - a.mean_energy
    if e_jump >= 0.0:
        s_energy = max(0.75, 1.0 - max(0.0, e_jump - 0.45) * 0.5)
    else:
        s_energy = max(0.0, 1.0 - max(0.0, (-e_jump) - 0.18) * 1.4)
    return 0.36 * s_bpm + 0.36 * s_harm + 0.16 * s_timbre + 0.12 * s_energy


def test_without_apple_data_scoring_and_plan_are_unchanged() -> None:
    tracks = [
        _make_structured_long_track("a.wav", 124.0, "8A", 0.55),
        _make_structured_long_track("b.wav", 125.0, "9A", 0.60, vocal_in_mid=0.5),
        _make_track("c.wav", 123.0, "8B", 0.45, vocal_in_intro=0.6, n_beats=128),
    ]
    for a in tracks:
        assert track_energy(a) == a.mean_energy
        assert a.instrument_mean("drum", 0, 16) is None and a.pace_intensity_at_range(0, 16) is None
        assert a.mean_pace_intensity is None and not a.has_instrument_activity
        for b in tracks:
            if a is not b:
                assert transition_edge_score(a, b) == pytest.approx(_legacy_edge_score(a, b), abs=0.0)
                assert _apple_window_metrics(a, b, (40, 56), (0, 16)) == {}
                assert transition_bass_overlap(a, b, 56, 0, 16) is None

    plan = AutoMixPlanner(PlanOptions(ddsp_steps=10)).plan(list(tracks))
    for tr in plan.transitions:
        assert not (_APPLE_METRIC_KEYS & set(tr.metrics))
    audit = audit_mix_plan(plan, {t.file: t for t in tracks})
    assert all(ta.analysis_backend == "librosa" and ta.instrument_presence == {} for ta in audit.tracks)
    assert all(tx.bass_overlap is None and tx.local_key_a is None for tx in audit.transitions)
    assert not any(i.code == "KEY_CHANGE_IN_TRANSITION" for i in audit.issues)


def test_pace_intensity_normalizes_by_bar_rate_and_feeds_energy() -> None:
    calm = _make_track("calm.wav", 120.0, "8A", 0.5, n_beats=64)
    drive = _make_track("drive.wav", 120.0, "8A", 0.5, n_beats=64)
    # Mesmo volume/RMS; só o pace difere: 7,5 eventos/min (BPM/16) vs 30 (BPM/4 = 1 por compasso)
    calm = _with_apple(calm, pace=7.5)
    drive = _with_apple(drive, pace=np.r_[np.full(32, 15.0), np.full(32, 45.0)])
    assert calm.mean_pace_intensity == pytest.approx(0.25)
    assert drive.pace_intensity_at_range(0, 32) == pytest.approx(0.5)
    assert drive.pace_intensity_at_range(32, 64) == pytest.approx(1.0)  # 45 > teto: recorta em 1.0
    assert calm.mean_energy == pytest.approx(drive.mean_energy)
    assert track_energy(drive) > track_energy(calm)
    assert track_energy(calm) == pytest.approx(0.65 * calm.mean_energy + 0.35 * 0.25)


def test_edge_harmony_uses_modulated_tail_and_head_keys() -> None:
    a = _make_track("a.wav", 124.0, "8A", 0.5, n_beats=192)
    b = _make_track("b.wav", 124.0, "3A", 0.5, n_beats=192)
    # A está em 8A no geral mas modula para 3A nas últimas 64 batidas: a virada A->B fica no mesmo tom
    a_mod = _with_apple(a, key_segments=(
        KeySegment(0, 128, MusicalKey.parse("8A")),
        KeySegment(128, 192, MusicalKey.parse("3A")),
    ))
    s_global = harmonic_compatibility(a.key, b.key, allow_pitch_shift=True).score
    s_edge = harmonic_compatibility(MusicalKey.parse("3A"), b.key, allow_pitch_shift=True).score
    assert edge_harmonic_score(a, b) == pytest.approx(s_global)
    assert edge_harmonic_score(a_mod, b) == pytest.approx(0.5 * s_global + 0.5 * s_edge)
    assert edge_harmonic_score(a_mod, b) > edge_harmonic_score(a, b)


def test_planner_measures_harmony_and_pitch_shift_on_transition_windows() -> None:
    a = _make_track("a.wav", 124.0, "8A", 0.5, n_beats=128)
    b = _make_track("b.wav", 124.0, "3A", 0.5, n_beats=128)
    a_mod = _with_apple(a, key_segments=(
        KeySegment(0, 48, MusicalKey.parse("8A")),
        KeySegment(48, 128, MusicalKey.parse("3A")),
    ))
    b_apple = _with_apple(b)
    opts = PlanOptions(ddsp_steps=10, energy_arc="keep_order", allow_pitch_shift=False)
    plan = AutoMixPlanner(opts).plan([a_mod, b_apple])
    tr = plan.transitions[0]
    # Janela de saída de A está toda em 3A: compatibilidade perfeita com B (3A), não 8A->3A
    assert tr.metrics["camelot_compat"] == pytest.approx(1.0)
    # Instrumentos presentes nas duas faixas; pace não foi fornecido, então não aparece
    assert {"drum_a", "drum_b", "bass_a", "bass_b", "bass_overlap"} <= set(tr.metrics)
    assert "pace_a" not in tr.metrics and "pace_b" not in tr.metrics

    # Com pitch-shift liberado, a recomendação também sai do tom da janela (0 st, já é o mesmo tom)
    plan_ps = AutoMixPlanner(dataclasses.replace(opts, allow_pitch_shift=True)).plan([a_mod, b_apple])
    assert plan_ps.tracks[1].pitch_shift_semitones == 0
    plan_ps_legacy = AutoMixPlanner(dataclasses.replace(opts, allow_pitch_shift=True)).plan([a, b])
    legacy_shift = harmonic_compatibility(a.key, b.key, allow_pitch_shift=True).pitch_shift
    assert plan_ps_legacy.tracks[1].pitch_shift_semitones == legacy_shift


def test_bass_overlap_is_reported_but_does_not_bias_cue_choice() -> None:
    """Penalizar baixo duplo na escolha de cues piorou o DDSP em pares reais; agora é só métrica."""
    a = _make_structured_long_track("a.wav", 124.0, "8A", 0.55)
    b = _make_structured_long_track("b.wav", 124.0, "8A", 0.60)
    base = select_cue_pair(a, b, camelot_score=1.0)
    a_full, b_full = _with_apple(a, bass=1.0), _with_apple(b, bass=1.0)
    full = select_cue_pair(a_full, b_full, camelot_score=1.0)
    assert (full.cue_out_a, full.cue_in_b) == (base.cue_out_a, base.cue_in_b)
    assert full.score == pytest.approx(base.score)
    overlap = transition_bass_overlap(a_full, b_full, full.cue_out_a, full.cue_in_b, full.transition_beats)
    assert overlap == pytest.approx(1.0)
    metrics = _apple_window_metrics(a_full, b_full, (full.cue_out_a - full.transition_beats, full.cue_out_a),
                                    (full.cue_in_b, full.cue_in_b + full.transition_beats))
    assert metrics["bass_overlap"] == pytest.approx(1.0)


def test_bass_overlap_aligns_transition_beats_even_when_window_is_clipped() -> None:
    a = _make_track("a.wav", 124.0, "8A", 0.5, n_beats=64)
    b = _make_track("b.wav", 124.0, "8A", 0.5, n_beats=64)
    # A tem baixo só nas batidas 0..3; B só nas batidas 12..15
    a_ap = _with_apple(a, bass=np.r_[np.ones(4), np.zeros(60)])
    b_ap = _with_apple(b, bass=np.r_[np.zeros(12), np.ones(4), np.zeros(48)])
    # cue_out=4 com 16 batidas: transição k toca A[k-12] e B[k]; A[0..3] cai em k=12..15 junto com B[12..15]
    assert transition_bass_overlap(a_ap, b_ap, 4, 0, 16) == pytest.approx(1.0)  # só as 4 batidas válidas
    assert transition_bass_overlap(a_ap, b_ap, 16, 0, 16) == pytest.approx(0.0)  # A[0..3] com B[0..3]
    assert transition_bass_overlap(a, b_ap, 16, 0, 16) is None  # A sem dados Apple


def test_loop_in_requires_drums_when_apple_says_there_are_none() -> None:
    b = _make_structured_long_track("b.wav", 124.0, "8A", 0.60, intro_energy=0.8, intro_perc=0.6)
    loop = find_best_loop_in(b, cue_in=0, transition_beats=16)
    assert loop is not None  # heurística acústica acha groove no intro
    assert find_best_loop_in(_with_apple(b, drum=0.9), cue_in=0, transition_beats=16) == loop
    # Apple: intro sem bateria nenhuma -> não há groove para provocar com Loop-In
    assert find_best_loop_in(_with_apple(b, drum=0.0), cue_in=0, transition_beats=16) is None


def test_audit_exposes_apple_signals_and_flags_modulation() -> None:
    a = _make_track("a.wav", 124.0, "8A", 0.5, n_beats=128)
    b = _make_track("b.wav", 124.0, "3A", 0.5, n_beats=128)
    a_mod = _with_apple(a, pace=31.0, key_segments=(
        KeySegment(0, 48, MusicalKey.parse("8A")),
        KeySegment(48, 128, MusicalKey.parse("3A")),
    ), bass=np.r_[np.zeros(64), np.ones(64)])
    # B tem um único trecho de tom (a Apple sempre devolve >= 1): isso não é modulação
    b_apple = _with_apple(b, pace=15.5, drum=0.0, key_segments=(KeySegment(0, 128, MusicalKey.parse("3A")),))
    assert a_mod.has_modulation and not b_apple.has_modulation
    plan = AutoMixPlanner(PlanOptions(ddsp_steps=10, energy_arc="keep_order", allow_pitch_shift=False)).plan(
        [a_mod, b_apple],
    )
    audit = audit_mix_plan(plan, {a_mod.file: a_mod, b_apple.file: b_apple})
    ta, tb = audit.tracks
    assert ta.analysis_backend == "apple_music"
    assert ta.mean_pace_intensity == pytest.approx(1.0)
    assert set(ta.instrument_presence) == {"vocal", "drum", "bass", "other"}
    assert [ks["key"] for ks in ta.key_segments] == ["8A", "3A"]
    assert tb.mean_pace_intensity == pytest.approx(0.5)

    tx = audit.transitions[0]
    assert tx.local_key_a == "3A" and tx.local_key_b is None
    assert tx.effective_key_a == "3A" and tx.camelot_score == pytest.approx(1.0)
    assert tx.drum_b_mean == pytest.approx(0.0)
    assert tx.pace_a == pytest.approx(1.0) and tx.pace_b == pytest.approx(0.5)
    assert tx.bass_overlap is not None
    codes = [i.code for i in audit.issues if i.target == "transition:0"]
    assert "KEY_CHANGE_IN_TRANSITION" in codes
    assert "HARMONIC_CLASH" not in codes  # 8A->3A no geral, mas a janela já está em 3A

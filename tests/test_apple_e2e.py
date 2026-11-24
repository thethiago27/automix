"""Ponta a ponta com o Apple MusicUnderstanding de verdade: análise -> planner (Fase 2) -> auditoria -> render.

Só roda no macOS 27+ com o `AutoMixAnalyzer` compilado. As asserções evitam detalhes que dependem de
empates do planner, porque a análise da Apple varia alguns µs entre execuções.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from automix.analysis import analyze_track, is_apple_music_available
from automix.dsp import measure_lufs, measure_true_peak_db
from automix.planner import AutoMixPlanner, PlanOptions
from automix.render import render_mix
from automix.reviewer.audit import audit_mix_plan, audit_rendered_transition
from tests.test_e2e import _synthesize_edm_track

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not is_apple_music_available(),
    reason="AutoMixAnalyzer / Apple MusicUnderstanding não disponível neste ambiente",
)


def test_apple_backend_plans_audits_and_renders_a_set(tmp_path: Path) -> None:
    music_dir = tmp_path / "apple_set"
    music_dir.mkdir()
    paths = [
        _synthesize_edm_track(music_dir / "01_am.wav", bpm=122.0, root_hz=55.00, duration_s=24.0),
        _synthesize_edm_track(music_dir / "02_em.wav", bpm=124.0, root_hz=82.41, duration_s=24.0),
        _synthesize_edm_track(music_dir / "03_bm.wav", bpm=125.0, root_hz=61.74, duration_s=24.0),
    ]
    analyses = [analyze_track(p, analysis_backend="apple", prefer_neural_beats=False) for p in paths]
    for ana, bpm in zip(analyses, (122.0, 124.0, 125.0)):
        # Nestas faixas sintéticas curtas a Apple às vezes erra o ritmo (meio tempo / grade incoerente):
        # o pipeline refaz, corrige a oitava ou usa a grade antiga (`apple_music+librosa`), nunca aceita o erro
        assert ana.analysis_backend.startswith("apple_music")
        assert ana.bpm == pytest.approx(bpm, abs=1.0)
        assert ana.has_instrument_activity and len(ana.pace_by_beat) == len(ana.grid)
        assert ana.key_segments and ana.phrase_boundaries
        # Faixas sintéticas sem voz: a Apple diz ~0 (a heurística antiga dava ~0,4)
        assert ana.vocal_density < 0.15

    plan = AutoMixPlanner(PlanOptions(mix_mode="club", creativity="festival", ddsp_steps=25)).plan(analyses)
    plan.validate()
    for tr in plan.transitions:
        assert {"drum_a", "drum_b", "bass_a", "bass_b", "bass_overlap", "pace_a", "pace_b"} <= set(tr.metrics)
        assert np.isfinite(tr.metrics["ddsp_loss"]) and tr.metrics["ddsp_loss"] < 5.0  # nada de janela muda

    by_file = {a.file: a for a in analyses}
    ana_map = {e.id: by_file[e.file] for e in plan.tracks}
    aud = audit_mix_plan(plan, ana_map, base_dir=tmp_path)
    assert aud.overall_score >= 60.0
    assert all(ta.analysis_backend.startswith("apple_music") and ta.instrument_presence for ta in aud.tracks)
    assert all(tx.bass_overlap is not None and tx.pace_a is not None for tx in aud.transitions)

    rendered = render_mix(plan, base_dir=tmp_path)
    assert np.all(np.isfinite(rendered.audio))
    sr = plan.master.sample_rate
    assert -16.5 <= measure_lufs(rendered.audio, sr) <= -12.0
    assert measure_true_peak_db(rendered.audio, sr) <= -0.95

    tr_aud = audit_rendered_transition(plan, 0, analyses=ana_map, base_dir=tmp_path)
    assert np.isfinite(tr_aud.lufs_during)
    assert abs(tr_aud.kick_shift_ms) <= 10.0  # grade Apple + ancoragem do render mantêm os kicks juntos

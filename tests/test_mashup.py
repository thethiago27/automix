"""Mashup na virada (`stem_mode="vocal_mashup_a"`): a voz de A sobre o instrumental de B.

O separador é trocado por um falso que separa tons puros por frequência. Assim o teste vale sem o Demucs
instalado e mede exatamente o que cada stem fez dentro do render.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import automix.planner.auto as auto_mod
import automix.render.engine as engine_mod
from automix.analysis.stems import Stems
from automix.domain import (
    AutomationCurves,
    BeatGrid,
    BeatSpectralProfile,
    EffectSpec,
    MusicalKey,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
)
from automix.dsp import measure_lufs
from automix.io.mixplan_io import dump_mixplan, load_mixplan
from automix.ml.ddsp_mixer import _apply_stem_mode_to_profiles
from automix.planner import AutoMixPlanner, PlanOptions
from automix.planner.mashup import check_mashup
from automix.render.engine import _apply_vocal_mashup_shaping, _vocal_mashup_gains, render_transition

SR = 22050
BPM = 120.0

# Um tom por stem e por deck, longe uns dos outros para o separador falso não misturar
TONES = {
    "a": {"bass": 60.0, "other": 330.0, "vocals": 1000.0, "drums": 4000.0},
    "b": {"bass": 110.0, "other": 520.0, "vocals": 1500.0, "drums": 6000.0},
}
STEM_OF_FREQ = {f: stem for deck in TONES.values() for stem, f in deck.items()}


def _tones(seconds: float, amps: dict[str, float], deck: str) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    mono = sum(amp * np.sin(2.0 * np.pi * TONES[deck][stem] * t) for stem, amp in amps.items())
    return np.stack([mono, mono]).astype(np.float32)


def _fake_separator(backend: str):
    def separate(audio: np.ndarray, sr: int = SR, backend_arg: str = "auto", cache_dir=None, **_: object) -> Stems:
        x = np.asarray(audio, dtype=np.float64)
        spec = np.fft.rfft(x, axis=1)
        freqs = np.fft.rfftfreq(x.shape[1], 1.0 / sr)
        out = {}
        for stem in ("drums", "bass", "vocals", "other"):
            mask = np.zeros_like(freqs, dtype=bool)
            for f, owner in STEM_OF_FREQ.items():
                if owner == stem:
                    mask |= np.abs(freqs - f) <= 20.0
            out[stem] = np.fft.irfft(spec * mask[None, :], n=x.shape[1], axis=1).astype(np.float32)
        return Stems(backend=backend, **out)  # type: ignore[arg-type]

    return separate


def _tone_amp(x: np.ndarray, f: float, t0: float, t1: float) -> float:
    """Amplitude do tom `f` em `[t0, t1)` s (DFT com janela de Hann)."""
    seg = np.asarray(x, dtype=np.float64)
    seg = seg.mean(axis=0) if seg.ndim == 2 else seg
    seg = seg[int(t0 * SR) : int(t1 * SR)]
    t = np.arange(len(seg)) / SR
    w = np.hanning(len(seg))
    return float(2.0 * abs(np.sum(seg * w * np.exp(-2j * np.pi * f * t))) / np.sum(w))


def _render(stem_mode: str, curves: AutomationCurves, backend: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine_mod, "separate_stems", _fake_separator(backend))
    audio_a = _tones(24.0, {"bass": 0.15, "other": 0.15, "vocals": 0.2, "drums": 0.05}, "a")
    audio_b = _tones(24.0, {"bass": 0.15, "other": 0.15, "vocals": 0.2, "drums": 0.05}, "b")
    grid = BeatGrid.regular(bpm=BPM, count=64)
    ea = TrackEntry(id="a", file="a.wav", bpm=BPM, key="8A", lufs=-14.0, cue_in=0, cue_out=32)
    eb = TrackEntry(id="b", file="b.wav", bpm=BPM, key="8A", lufs=-14.0, cue_in=0, cue_out=32)
    spec = TransitionSpec(
        from_id="a", to_id="b", style="stem_vocal_bridge", beats=16, tempo_ramp="constant",
        use_stems=True, stem_mode=stem_mode, curves=curves,  # type: ignore[arg-type]
    )
    return render_transition(audio_a, grid, ea, audio_b, grid, eb, spec, SR)


def test_mashup_gains_follow_the_bars() -> None:
    beat = int(0.5 * SR)
    beat_samples = np.arange(17, dtype=np.int64) * beat
    n = int(beat_samples[-1])
    g = _vocal_mashup_gains(beat_samples, n, 4, SR, voc_gain=1.5)
    assert g is not None
    body = slice(4 * beat + 10, 12 * beat - 10)
    # Miolo: só o instrumental de B e a voz de A (com o ganho pedido); voz de B muda
    assert np.allclose(g["inst_a"][body], 0.0, atol=1e-6) and np.allclose(g["bass_a"][body], 0.0)
    assert np.allclose(g["inst_b"][body], 1.0) and np.allclose(g["bass_b"][body], 1.0)
    assert np.allclose(g["voc_a"][body], 1.5) and np.allclose(g["voc_b"][body], 0.0)
    # Os dois baixos nunca soam juntos: a troca é seca, no 1º tempo do 2º compasso
    assert float(np.max(np.minimum(g["bass_a"], g["bass_b"]))) <= 0.5
    assert g["bass_b"][4 * beat] == pytest.approx(1.0) and g["bass_b"][4 * beat - int(0.04 * SR)] == 0.0
    # Começa como A inteira e termina como B inteira, com a voz de A zerada antes da emenda
    assert g["inst_a"][0] == pytest.approx(1.0) and g["voc_a"][0] == pytest.approx(1.0)
    assert g["inst_b"][0] == pytest.approx(0.0) and g["voc_b"][0] == pytest.approx(0.0)
    assert np.all(g["voc_a"][-int(0.02 * SR) :] == 0.0) and g["voc_b"][-1] == pytest.approx(1.0)
    # Sem 3 compassos (entrada, miolo, saída) não há mashup
    assert _vocal_mashup_gains(beat_samples[:9], int(beat_samples[8]), 4, SR) is None


def test_mashup_vocal_gain_matches_instrumentals_and_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "separate_stems", _fake_separator("demucs"))
    beat_samples = np.arange(17, dtype=np.int64) * int(0.5 * SR)
    for b_inst_amp in (0.3, 1.2):
        seg_a = _tones(8.0, {"bass": 0.15, "other": 0.15, "vocals": 0.2}, "a")
        seg_b = _tones(8.0, {"bass": b_inst_amp, "other": b_inst_amp, "vocals": 0.2}, "b")
        res = _apply_vocal_mashup_shaping(seg_a, seg_b, SR, beat_samples, 4, None)
        assert res is not None
        _, _, voc = res
        inst_a = _tones(8.0, {"bass": 0.15, "other": 0.15}, "a")[:, 2 * SR : 6 * SR]
        inst_b = _tones(8.0, {"bass": b_inst_amp, "other": b_inst_amp}, "b")[:, 2 * SR : 6 * SR]
        want_db = float(np.clip(measure_lufs(inst_b, SR) - measure_lufs(inst_a, SR), -6.0, 6.0))
        got_db = 20.0 * np.log10(_tone_amp(voc, 1000.0, 3.0, 5.0) / 0.2)
        assert got_db == pytest.approx(want_db, abs=0.3)
    assert want_db == pytest.approx(6.0)  # instrumental de B 18 dB mais alto: a voz sobe só o limite de 6 dB


@pytest.mark.parametrize("curves_name", ["mashup_template", "equal_power"])
def test_render_mashup_keeps_vocal_a_over_b_and_mutes_vocal_b(
    curves_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    curves = (
        AutomationCurves.stem_mashup_template(33)
        if curves_name == "mashup_template"
        else AutomationCurves.equal_power(33)
    )
    rtr = _render("vocal_mashup_a", curves, "demucs", monkeypatch)
    out = rtr.audio
    end_s = 8.0
    ref_voc_a = _tone_amp(out, TONES["a"]["vocals"], 0.05, 0.45)
    assert ref_voc_a == pytest.approx(0.2, rel=0.15)
    # A voz de A segue no miolo mesmo quando o fader de A cai (equal-power: 0,45 em u = 0,7)
    for t0 in (2.5, 4.0, 5.3):
        assert _tone_amp(out, TONES["a"]["vocals"], t0, t0 + 0.5) == pytest.approx(ref_voc_a, rel=0.12)
    # Voz de B muda e instrumental de A fora durante o miolo
    for f in (TONES["b"]["vocals"], TONES["a"]["other"], TONES["a"]["bass"]):
        assert _tone_amp(out, f, 2.5, 5.5) < 0.01
    # Fim: a voz de A já saiu e a de B voltou antes da emenda com o solo de B
    assert _tone_amp(out, TONES["a"]["vocals"], end_s - 0.12, end_s - 0.02) < 0.15 * ref_voc_a
    assert _tone_amp(out, TONES["b"]["vocals"], end_s - 0.25, end_s - 0.02) > 0.15
    if curves_name == "mashup_template":
        # Com as curvas do planner, o instrumental de B soa inteiro no miolo
        for stem in ("other", "bass"):
            assert _tone_amp(out, TONES["b"][stem], 2.5, 5.5) == pytest.approx(0.15, rel=0.15)


def test_render_mashup_vocal_stops_with_vinyl_brake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "separate_stems", _fake_separator("demucs"))
    audio_a = _tones(24.0, {"bass": 0.15, "other": 0.15, "vocals": 0.2, "drums": 0.05}, "a")
    audio_b = np.zeros_like(audio_a)
    grid = BeatGrid.regular(bpm=BPM, count=64)
    ea = TrackEntry(id="a", file="a.wav", bpm=BPM, key="8A", lufs=-14.0, cue_in=0, cue_out=32)
    eb = TrackEntry(id="b", file="b.wav", bpm=BPM, key="8A", lufs=-14.0, cue_in=0, cue_out=32)
    spec = TransitionSpec(
        from_id="a", to_id="b", style="vinyl_brake_cut", beats=16, tempo_ramp="constant",
        use_stems=True, stem_mode="vocal_mashup_a", curves=AutomationCurves.stem_mashup_template(33),
        fx_out=EffectSpec(kind="vinyl_brake", at_beat=4.0, duration_beats=2.0, params={}),
    )
    rtr = render_transition(audio_a, grid, ea, audio_b, grid, eb, spec, SR)
    # O vinil termina na batida 6 (3,0 s); depois disso nada de A, nem a voz
    assert _tone_amp(rtr.audio, TONES["a"]["vocals"], 3.1, 7.5) < 0.005


def test_render_mashup_falls_back_to_vocal_bridge_with_dsp_stems(monkeypatch: pytest.MonkeyPatch) -> None:
    curves = AutomationCurves.stem_mashup_template(33)
    mashup = _render("vocal_mashup_a", curves, "dsp", monkeypatch)
    bridge = _render("vocal_bridge_a", curves, "dsp", monkeypatch)
    assert np.allclose(mashup.audio, bridge.audio, atol=1e-6)


def _track(file: str, *, vocal_from: int, bpm: float = 124.0, camelot: str = "8A", n_beats: int = 64) -> TrackAnalysis:
    """Faixa sintética com voz forte de `vocal_from` até o fim e intro instrumental."""
    voc = np.full(n_beats, 0.08, dtype=np.float32)
    voc[vocal_from:] = 0.9
    key = MusicalKey.parse(camelot)
    chroma = np.full((12, n_beats), 0.05, dtype=np.float32)
    chroma[key.tonic, :] = 1.0
    chroma[(key.tonic + 7) % 12, :] = 0.8
    chroma[(key.tonic + (4 if key.mode == "major" else 3)) % 12, :] = 0.7
    full = lambda v: np.full(n_beats, v, dtype=np.float32)  # noqa: E731
    prof = BeatSpectralProfile(
        rms=full(0.6), low_db=full(-10.0), mid_db=full(-14.0), high_db=full(-18.0), peak=full(1.0),
        centroid=full(1800.0), flatness=full(0.12), percussive_ratio=full(0.55), vocal_activity=voc,
        chroma=chroma, mfcc=np.zeros((13, n_beats), dtype=np.float32),
    )
    return TrackAnalysis(
        file=file, grid=BeatGrid.regular(bpm=bpm, count=n_beats), duration=n_beats * 60.0 / bpm,
        key=key, key_confidence=0.85, lufs=-10.0, true_peak_db=-0.5, profile=prof,
        cue_in_candidates=(0, 8), cue_out_candidates=(n_beats - 4, n_beats - 8),
        embedding=tuple(float(x) for x in np.linspace(0.6, 0.7, 28)),
    )


def test_check_mashup_gates() -> None:
    a, b = _track("a.wav", vocal_from=20), _track("b.wav", vocal_from=56)
    base = dict(
        style="bass_swap", pitch_a=0, pitch_b=0, camelot_score=1.0, b_scale=1.0,
        has_loops=False, creativity="club", neural_stems=True,
    )
    ok = check_mashup(a, b, 60, 0, 16, **base)  # type: ignore[arg-type]
    assert ok.ok and ok.vocal_a == pytest.approx(0.9) and ok.tiv == pytest.approx(1.0)
    refusals = {
        "sem Demucs": dict(neural_stems=False),
        "sutil": dict(creativity="subtle"),
        "corte com vinil": dict(style="vinyl_brake_cut"),
        "backspin": dict(style="backspin_cut"),
        "loop": dict(has_loops=True),
        "half-time": dict(b_scale=0.5),
        "tom vizinho distante": dict(camelot_score=0.80),
    }
    for name, override in refusals.items():
        assert not check_mashup(a, b, 60, 0, 16, **{**base, **override}).ok, name  # type: ignore[arg-type]
    assert not check_mashup(a, b, 60, 0, 8, **base).ok  # type: ignore[arg-type]
    assert not check_mashup(_track("a.wav", vocal_from=58), b, 60, 0, 16, **base).ok  # type: ignore[arg-type]
    assert not check_mashup(a, _track("b.wav", vocal_from=56, bpm=136.0), 60, 0, 16, **base).ok  # type: ignore[arg-type]
    # Saída de A num trecho 20 dB mais baixo que o resto da faixa: a voz sumiria sob B mesmo com +6 dB
    quiet_rms = np.where(np.arange(64) >= 40, 0.06, 0.6).astype(np.float32)
    quiet_a = dataclasses.replace(a, profile=dataclasses.replace(a.profile, rms=quiet_rms))
    quiet = check_mashup(quiet_a, b, 60, 0, 16, **base)  # type: ignore[arg-type]
    assert not quiet.ok and quiet.level_gap_db > 6.0
    # Tons que não batem batida a batida (trítono, mesmo com a nota de Camelot boa)
    assert not check_mashup(a, _track("b.wav", vocal_from=56, camelot="2A"), 60, 0, 16, **base).ok  # type: ignore[arg-type]
    # O pitch-shift dos decks entra na conta: B um semitom abaixo e transposto +1 volta a casar com A
    b_low = _track("b.wav", vocal_from=56, camelot="1A")
    assert check_mashup(a, b_low, 60, 0, 16, **{**base, "pitch_b": 1}).ok  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("style", "demucs", "expect_mashup"),
    [("riser_drop_swap", True, True), ("vinyl_brake_cut", True, False), ("riser_drop_swap", False, False)],
)
def test_planner_converts_fitting_transitions_into_mashups(
    style: str, demucs: bool, expect_mashup: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auto_mod, "_demucs_available", lambda: demucs)
    monkeypatch.setattr(auto_mod, "infer_acoustic_style_target", lambda *args, **kwargs: style)
    tracks = [_track("a.wav", vocal_from=20), _track("b.wav", vocal_from=20)]
    opt = PlanOptions(
        creativity="club", transition_beats=16, ddsp_steps=2, allow_loops=False, allow_cuts=False,
        add_track_fx=False,
    )
    plan = AutoMixPlanner(opt).plan(tracks)
    tr = plan.transitions[0]
    if expect_mashup:
        assert (tr.style, tr.use_stems, tr.stem_mode) == ("stem_vocal_bridge", True, "vocal_mashup_a")
        assert tr.fx_out is None and tr.fx_in is None
        assert tr.curves == AutomationCurves.stem_mashup_template(33)
        assert tr.metrics["mashup_vocal_a"] >= 0.5 and "ddsp_loss" in tr.metrics
        # O modo sobrevive ao YAML do plano
        again = load_mixplan_text(dump_mixplan(plan))
        assert again.transitions[0].stem_mode == "vocal_mashup_a"
    else:
        assert tr.stem_mode != "vocal_mashup_a"


def load_mixplan_text(text: str):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "plan.yaml"
        p.write_text(text, encoding="utf-8")
        return load_mixplan(p)


def test_ddsp_profile_of_mashup_mutes_b_vocal_until_the_last_bar() -> None:
    a, b = _track("a.wav", vocal_from=0), _track("b.wav", vocal_from=0)
    pa, pb = a.profile.slice_beats(0, 16), b.profile.slice_beats(0, 16)
    pa2, pb2 = _apply_stem_mode_to_profiles(pa, pb, "vocal_mashup_a")
    assert np.allclose(pb2.vocal_activity[:12], 0.0) and pb2.vocal_activity[-1] > 0.5
    assert np.allclose(pa2.vocal_activity[:12], pa.vocal_activity[:12])
    assert float(pa2.percussive_ratio[5]) == 0.0 and float(pa2.low_db[8]) < float(pa.low_db[8]) - 20.0

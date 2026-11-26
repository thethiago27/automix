"""Testes do motor de render: emendas sem perda de conteúdo, sem buracos e com o pulso contínuo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from automix.domain import (
    AutomationCurves,
    BeatCut,
    BeatGrid,
    EffectSpec,
    LoopSpec,
    MasterConfig,
    MixPlan,
    TrackEntry,
    TransitionSpec,
)
from automix.render import TimelinePart, assemble_timeline, build_tracklist_and_cue, render_mix
from automix.render.engine import (
    POST_FADER_FX_KINDS,
    STOP_DECK_FX_KINDS,
    _apply_stem_transition_shaping,
    _build_looped_deck_b,
    _detect_active_vocal_mask,
    render_transition,
)


def test_assemble_timeline_is_lossless_for_identical_overlaps() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 10_000)).astype(np.float32)
    parts = [
        TimelinePart(audio=x[:, : 4000 + 300], tail=300),       # sobrepõe o início do próximo
        TimelinePart(audio=x[:, 4000:7000]),
        TimelinePart(audio=x[:, 7000 - 200 :], lead=200),       # sobrepõe o fim do anterior
    ]
    out, spans = assemble_timeline(parts, sr=44100)
    assert spans == [(0, 4000), (4000, 7000), (7000, 10_000)]
    assert out.shape == x.shape
    assert np.max(np.abs(out - x)) < 1e-5, "a emenda pulou, repetiu ou alterou o áudio"


def _track(path: Path, bpm: float, pad_hz: float, sr: int = 44100, seconds: float = 32.0) -> Path:
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = 0.1 * np.sin(2 * np.pi * pad_hz * t)
    kt = np.arange(int(0.12 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-kt * 40)) * kt) * np.exp(-kt * 25)
    for b in np.arange(0.0, seconds - 0.2, 60.0 / bpm):
        i = int(round(b * sr))
        y[i : i + len(kick)] += kick[: max(0, min(len(kick), n - i))]
    sf.write(str(path), np.stack([y, y], axis=1).astype(np.float32), sr, subtype="FLOAT")
    return path


def test_render_mix_transition_is_gapless_and_keeps_the_pulse(tmp_path: Path) -> None:
    """Regressão do "engasgo": buraco de ~90 ms + repetição no fim de cada virada e kicks derivando."""
    sr = 44100
    a = _track(tmp_path / "a.wav", 122.0, pad_hz=600.0)
    b = _track(tmp_path / "b.wav", 128.0, pad_hz=760.0)
    tracks = [
        TrackEntry(id="a", file=str(a), bpm=122.0, key="8A", lufs=-14.0, cue_in=4, cue_out=48),
        TrackEntry(id="b", file=str(b), bpm=128.0, key="8A", lufs=-14.0, cue_in=8, cue_out=56),
    ]
    plan = MixPlan(
        tracks=tracks,
        transitions=[TransitionSpec(from_id="a", to_id="b", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res = render_mix(plan, stem_cache_dir=None)
    rtr = res.transitions[0]
    assert abs(rtr.ramp.bpm_start - 122.0) < 0.05 and abs(rtr.ramp.bpm_end - 128.0) < 0.05
    assert rtr.a_seam_coherence > 0.95 and rtr.b_seam_coherence > 0.8

    # 1) Nenhum buraco: a banda dos pads (500-1000 Hz) é contínua de uma faixa para a outra
    sos = signal.butter(4, [500 / (sr / 2), 1000 / (sr / 2)], btype="band", output="sos")
    pad_band = signal.sosfiltfilt(sos, res.audio.mean(axis=0))
    w = int(0.005 * sr)
    rms = np.sqrt(np.convolve(pad_band**2, np.ones(w) / w, mode="same"))
    s0, s1 = res.transition_offsets[0]
    for seam in (s0, s1, s1 + rtr.tail_samples):
        local = rms[seam - int(0.15 * sr) : seam + int(0.15 * sr)]
        ref = float(np.median(rms[seam - sr : seam + sr]))
        assert 20 * np.log10(local.min() / ref) > -6.0, "queda de nível/buraco na emenda"

    # 2) Pulso contínuo: nenhum kick pula ou repete (só a variação suave da rampa de BPM)
    m = res.audio.mean(axis=0)
    low = np.abs(signal.sosfiltfilt(signal.butter(4, 150 / (sr / 2), output="sos"), m))
    env = signal.sosfiltfilt(signal.butter(2, 200 / (sr / 2), output="sos"), low)
    above = env > 0.3 * env.max()
    starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    onsets: list[int] = []
    for s in starts:
        if not onsets or s - onsets[-1] > 0.15 * sr:
            onsets.append(int(s))
    ioi_ms = np.diff(np.asarray(onsets) / sr) * 1000.0
    assert len(ioi_ms) > 40
    assert np.all((ioi_ms > 465.0) & (ioi_ms < 495.0)), "intervalo entre kicks fora de 122-128 BPM"
    assert np.max(np.abs(np.diff(ioi_ms))) < 8.0, "salto de pulso (engasgo) entre batidas consecutivas"


def test_render_mix_with_cuts_solo_loops_and_transition_loops(tmp_path: Path) -> None:
    """Renderiza um set com corte interno (BeatCut), loop solo e loop_out/loop_in na transição."""
    sr = 44100
    a = _track(tmp_path / "loop_a.wav", 124.0, pad_hz=520.0, seconds=36.0)
    b = _track(tmp_path / "loop_b.wav", 124.0, pad_hz=680.0, seconds=36.0)

    base_plan = MixPlan(
        tracks=[
            TrackEntry(id="a", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56),
            TrackEntry(id="b", file=str(b), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="bass_swap", beats=8)],
        master=MasterConfig(),
    )
    smart_plan = MixPlan(
        tracks=[
            TrackEntry(
                id="a", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56,
                cuts=(BeatCut(start_beat=16, end_beat=32, reason="pular trecho"),),
                loops=(LoopSpec(at_beat=8.0, length_beats=4.0, repeats=2, mode="ramp_hpf", role="solo_hook"),),
            ),
            TrackEntry(
                id="b", file=str(b), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=56,
                fx=(EffectSpec(kind="sub_drop", at_beat=24.0, duration_beats=4.0, params={"level": 0.4}),),
            ),
        ],
        transitions=[
            TransitionSpec(
                from_id="a", to_id="b", style="loop_out_blend", beats=8,
                loop_a=LoopSpec(at_beat=48.0, length_beats=4.0, repeats=2, mode="ramp_hpf", role="loop_out"),
                loop_b=LoopSpec(at_beat=0.0, length_beats=4.0, repeats=2, mode="repeat", role="loop_in"),
                fx_out=EffectSpec(kind="noise_riser", at_beat=0.0, duration_beats=4.0, params={"mode": "up"}),
            ),
        ],
        master=MasterConfig(mix_mode="club", creativity="club"),
    )
    smart_plan.validate()

    res_base = render_mix(base_plan, stem_cache_dir=None)
    res_smart = render_mix(smart_plan, stem_cache_dir=None)

    assert np.all(np.isfinite(res_smart.audio))
    assert res_smart.audio.shape[0] == 2
    # Corte removeu 16 batidas, loop solo adicionou 4 batidas extra => líquido ~ -12 batidas (~ -5.8s)
    beat_sec = 60.0 / 124.0
    delta_sec = (res_smart.audio.shape[1] - res_base.audio.shape[1]) / sr
    assert abs(delta_sec - (-12.0 * beat_sec)) < 1.2, f"variação de duração inesperada: {delta_sec:.2f}s"


def test_render_mix_half_time_and_double_time_no_extreme_stretch(tmp_path: Path) -> None:
    """Pares 140<->70 BPM casam em metade/dobro sem esticar áudio por 2x/0.5x."""
    a_140 = _track(tmp_path / "a140.wav", 140.0, pad_hz=550.0, seconds=34.0)
    b_70 = _track(tmp_path / "b70.wav", 70.0, pad_hz=740.0, seconds=34.0)

    # 140 BPM -> 70 BPM (B em half-time: b_scale = 2.0 => bpm_b_eff ≈ 140)
    plan_down = MixPlan(
        tracks=[
            TrackEntry(id="a", file=str(a_140), bpm=140.0, key="8A", lufs=-14.0, cue_in=0, cue_out=60),
            TrackEntry(id="b", file=str(b_70), bpm=70.0, key="8A", lufs=-14.0, cue_in=4, cue_out=32),
        ],
        transitions=[TransitionSpec(from_id="a", to_id="b", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res_down = render_mix(plan_down, stem_cache_dir=None)
    rtr_down = res_down.transitions[0]
    assert abs(rtr_down.ramp.bpm_start - 140.0) < 1.0
    assert abs(rtr_down.ramp.bpm_end - 140.0) < 1.0
    assert rtr_down.a_seam_coherence > 0.90
    assert rtr_down.b_seam_coherence > 0.75
    assert np.all(np.isfinite(res_down.audio))

    # 70 BPM -> 140 BPM (B em double-time: b_scale = 0.5 => bpm_b_eff ≈ 70)
    plan_up = MixPlan(
        tracks=[
            TrackEntry(id="b", file=str(b_70), bpm=70.0, key="8A", lufs=-14.0, cue_in=0, cue_out=32),
            TrackEntry(id="a", file=str(a_140), bpm=140.0, key="8A", lufs=-14.0, cue_in=4, cue_out=60),
        ],
        transitions=[TransitionSpec(from_id="b", to_id="a", style="eq_blend", beats=8, tempo_ramp="s_curve")],
        master=MasterConfig(),
    )
    res_up = render_mix(plan_up, stem_cache_dir=None)
    rtr_up = res_up.transitions[0]
    assert abs(rtr_up.ramp.bpm_start - 70.0) < 1.0
    assert abs(rtr_up.ramp.bpm_end - 70.0) < 1.0
    assert rtr_up.a_seam_coherence > 0.90
    assert rtr_up.b_seam_coherence > 0.75
    assert np.all(np.isfinite(res_up.audio))


def test_build_tracklist_and_cue_offsets(tmp_path: Path) -> None:
    """RenderResult registra track_offsets e build_tracklist_and_cue gera CUE sheet padrão."""
    a = _track(tmp_path / "01_First_Tune.wav", 124.0, pad_hz=550.0, seconds=26.0)
    b = _track(tmp_path / "02_Second_Tune.wav", 124.0, pad_hz=720.0, seconds=26.0)
    plan = MixPlan(
        tracks=[
            TrackEntry(id="t1", file=str(a), bpm=124.0, key="8A", lufs=-14.0, cue_in=0, cue_out=40),
            TrackEntry(id="t2", file=str(b), bpm=124.0, key="9A", lufs=-14.0, cue_in=4, cue_out=44),
        ],
        transitions=[TransitionSpec(from_id="t1", to_id="t2", style="bass_swap", beats=8)],
        master=MasterConfig(),
    )
    res = render_mix(plan, stem_cache_dir=None)
    assert len(res.track_offsets) == 2
    assert res.track_offsets[0] == 0
    assert res.track_offsets[1] == res.transition_offsets[0][0]

    tracklist, cue_text = build_tracklist_and_cue(plan, res, "my_set.wav", title="Club Night")
    assert len(tracklist) == 2
    assert tracklist[0]["timestamp"] == "00:00"
    assert tracklist[1]["start_sec"] > 0.0
    assert 'TITLE "Club Night"' in cue_text
    assert 'FILE "my_set.wav" WAVE' in cue_text
    assert "TRACK 01 AUDIO" in cue_text
    assert "INDEX 01 00:00:00" in cue_text
    assert "TRACK 02 AUDIO" in cue_text
    assert "REM BPM 124.00" in cue_text
    assert "REM KEY 9A" in cue_text


def test_stop_deck_fx_prevents_track_a_resurrection() -> None:
    """P0.1: vinyl_brake_cut e backspin_cut zeram explicitamente Track A pós-parada (<= -80 dBFS)."""
    assert STOP_DECK_FX_KINDS == frozenset({"vinyl_brake", "backspin"})
    assert POST_FADER_FX_KINDS == frozenset({"echo_out", "spiral_echo", "reverb_wash"})

    sr = 44100
    bpm = 120.0
    n = sr * 16
    t = np.arange(n, dtype=np.float32) / sr
    audio_a = np.stack([0.35 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)
    audio_b = np.zeros_like(audio_a)
    grid = BeatGrid.regular(bpm=bpm, count=64)
    ea = TrackEntry(id="a", file="a.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)
    eb = TrackEntry(id="b", file="b.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)

    # Curva adversária: fader A permanece em 0.85 após o corte em u=0.5 para testar trava pós-stop
    u = np.linspace(0.0, 1.0, 33)
    ones = tuple(1.0 for _ in u)
    zeros = tuple(0.0 for _ in u)
    curves = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(0.85 for _ in u),
        gain_b=zeros,
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )

    for fx_kind, style in (("vinyl_brake", "vinyl_brake_cut"), ("backspin", "backspin_cut")):
        spec = TransitionSpec(
            from_id="a", to_id="b", style=style, beats=8,
            fx_out=EffectSpec(kind=fx_kind, at_beat=2.0, duration_beats=2.0, params={}),
            curves=curves,
        )
        rtr = render_transition(audio_a, grid, ea, audio_b, grid, eb, spec, sr)
        # Após beat 4 (2.0 s em 120 BPM), Track A nunca pode ressuscitar
        post_stop = rtr.audio[:, int(round(2.02 * sr)) :]
        post_db = 20.0 * np.log10(float(np.sqrt(np.mean(post_stop**2))) + 1e-12)
        assert post_db <= -80.0, f"{style}: Track A vazou pós-stop ({post_db:.1f} dBFS)"


def test_post_fader_tail_fx_and_sub_drop_routing() -> None:
    """P0.1: echo_out/reverb_wash/spiral_echo preservam cauda MID+HI (> -40 dBFS) com LOW <= -50 dBFS após ga==0."""
    sr = 44100
    bpm = 120.0
    n = sr * 16
    t = np.arange(n, dtype=np.float32) / sr
    audio_a = np.stack([
        0.35 * np.sin(2.0 * np.pi * 75.0 * t) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t),
        0.35 * np.sin(2.0 * np.pi * 75.0 * t) + 0.25 * np.sin(2.0 * np.pi * 660.0 * t),
    ], axis=0).astype(np.float32)
    audio_b = np.zeros_like(audio_a)
    grid = BeatGrid.regular(bpm=bpm, count=64)
    ea = TrackEntry(id="a", file="a.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)
    eb = TrackEntry(id="b", file="b.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)

    u = np.linspace(0.0, 1.0, 33)
    ga = tuple(float(1.0 if x < 0.5 else 0.0) for x in u)
    gb = tuple(float(0.0 if x < 0.5 else 1.0) for x in u)
    ones = tuple(1.0 for _ in u)
    zeros = tuple(0.0 for _ in u)
    curves = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=ga, gain_b=gb,
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )

    sos_lo = signal.butter(4, 180.0 / (0.5 * sr), btype="lowpass", output="sos")
    sos_hi = signal.butter(4, 200.0 / (0.5 * sr), btype="highpass", output="sos")

    for kind in ("echo_out", "reverb_wash", "spiral_echo"):
        spec = TransitionSpec(
            from_id="a", to_id="b", style="echo_out", beats=8,
            fx_out=EffectSpec(kind=kind, at_beat=0.0, duration_beats=4.0, params={}),
            curves=curves,
        )
        rtr = render_transition(audio_a, grid, ea, audio_b, grid, eb, spec, sr)
        low_full = signal.sosfiltfilt(sos_lo, rtr.audio, axis=1)
        mh_full = signal.sosfiltfilt(sos_hi, rtr.audio, axis=1)
        # Primeira batida pós-corte de gain_a (em u=0.5 => t=2.0 s)
        s0 = int(round(2.05 * sr))
        s1 = int(round(2.85 * sr))
        mh_db = 20.0 * np.log10(float(np.sqrt(np.mean(mh_full[:, s0:s1] ** 2))) + 1e-12)
        low_db = 20.0 * np.log10(float(np.sqrt(np.mean(low_full[:, s0:s1] ** 2))) + 1e-12)
        assert mh_db > -40.0, f"{kind}: cauda pós-fader apagada ({mh_db:.1f} dBFS)"
        assert low_db <= -60.0, f"{kind}: sub-grave < 180 Hz vazou na cauda ({low_db:.1f} dBFS)"

    # sub_drop em fx_in é injetado pós-fader sem atenuação de gb = 0.5
    audio_b_mid = np.stack([0.22 * np.sin(2.0 * np.pi * 880.0 * t)] * 2, axis=0).astype(np.float32)
    curves_half_b = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(0.0 for _ in u),
        gain_b=tuple(0.5 for _ in u),
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    curves_full_b = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(0.0 for _ in u),
        gain_b=ones,
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    sub_spec = EffectSpec(kind="sub_drop", at_beat=4.0, duration_beats=2.0, params={"level": 0.45, "decay_beats": 2.0})
    rtr_half = render_transition(
        audio_b * 0.0, grid, ea, audio_b_mid, grid, eb,
        TransitionSpec(from_id="a", to_id="b", style="riser_drop_swap", beats=8, fx_in=sub_spec, curves=curves_half_b),
        sr,
    )
    rtr_full = render_transition(
        audio_b * 0.0, grid, ea, audio_b_mid, grid, eb,
        TransitionSpec(from_id="a", to_id="b", style="riser_drop_swap", beats=8, fx_in=sub_spec, curves=curves_full_b),
        sr,
    )
    low_half = signal.sosfiltfilt(sos_lo, rtr_half.audio, axis=1)[:, int(2.02 * sr) : int(2.5 * sr)]
    low_full_b = signal.sosfiltfilt(sos_lo, rtr_full.audio, axis=1)[:, int(2.02 * sr) : int(2.5 * sr)]
    # A energia do sub_drop abaixo de 180 Hz é praticamente idêntica com gb=0.5 ou gb=1.0 (não cai -6 dB!)
    ratio_db = 20.0 * np.log10(
        float(np.sqrt(np.mean(low_half**2))) / (float(np.sqrt(np.mean(low_full_b**2))) + 1e-12)
    )
    assert abs(ratio_db) < 0.8, f"sub_drop foi atenuado por gb=0.5 ({ratio_db:+.2f} dB)"


def test_loop_b_non_swallowing_and_loop_a_alignment() -> None:
    """P1.4: _build_looped_deck_b não engole compassos e retoma com alta coerência."""
    sr = 44100
    bpm = 120.0
    n = sr * 32
    beat_n = int(round(sr * 60.0 / bpm))
    y_b = np.zeros(n, dtype=np.float32)
    for k in range(64):
        i0 = k * beat_n
        i1 = min(n, (k + 1) * beat_n)
        tk = np.arange(i1 - i0, dtype=np.float32) / sr
        y_b[i0:i1] = 0.28 * np.sin(2.0 * np.pi * (300.0 + 40.0 * k) * tk)
    audio_b = np.stack([y_b, y_b], axis=0).astype(np.float32)

    t_a = np.arange(n, dtype=np.float32) / sr
    audio_a = np.stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t_a)] * 2, axis=0).astype(np.float32)
    grid = BeatGrid.regular(bpm=bpm, count=64)

    # Verifica buffer virtual diretamente: continuação a partir da batida 8 (4+4) preservada após 12 batidas de teaser
    loop_b = LoopSpec(at_beat=4.0, length_beats=4.0, repeats=3, mode="repeat", role="loop_in")
    virt_b = _build_looped_deck_b(audio_b, grid, start_b=4.0, beats=16.0, loop_spec=loop_b, sr=sr)
    # Em virt_b, beat 4..16 = teaser (3x [4..8]), e após beat 16 toca beat 8..12 original (620..740 Hz)
    assert np.allclose(
        virt_b[:, 16 * beat_n + 500 : 17 * beat_n - 500],
        audio_b[:, 8 * beat_n + 500 : 9 * beat_n - 500],
        atol=1e-4,
    )

    ea = TrackEntry(id="a", file="a.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=32)
    eb = TrackEntry(id="b", file="b.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=4, cue_out=40)
    spec = TransitionSpec(
        from_id="a", to_id="b", style="loop_out_blend", beats=16,
        loop_a=LoopSpec(at_beat=8.0, length_beats=4.0, repeats=4, mode="repeat", role="loop_out"),
        loop_b=loop_b,
    )
    rtr = render_transition(audio_a, grid, ea, audio_b, grid, eb, spec, sr)
    resume_beat = float(rtr.b_resume_seconds or 0.0) * (bpm / 60.0)
    assert 12.0 <= resume_beat <= 13.0, f"b_resume_seconds engoliu compassos (beat={resume_beat:.2f})"
    assert rtr.b_seam_coherence > 0.90, f"b_seam_coherence baixa: {rtr.b_seam_coherence:.3f}"
    assert rtr.a_seam_coherence > 0.90, f"a_seam_coherence falsamente penalizada com loop_a: {rtr.a_seam_coherence:.3f}"


def test_multi_deck_stem_vocal_guard_and_staggered_drum_swap() -> None:
    """P3: vocal_duck_a/vocal_bridge_a impedem choque vocal > 2.0 s e drum_swap escalona entrada sem flamming."""
    sr = 22050
    n = sr * 8
    t = np.arange(n, dtype=np.float32) / sr

    # Proxy harmônico mono central na banda vocal (280..3600 Hz) + grave < 210 Hz em ambos os decks
    va_wave = 0.28 * np.sin(2.0 * np.pi * 1150.0 * t) + 0.22 * np.sin(2.0 * np.pi * 80.0 * t)
    vb_wave = 0.28 * np.sin(2.0 * np.pi * 1450.0 * t) + 0.22 * np.sin(2.0 * np.pi * 95.0 * t)
    voc_a = np.stack([va_wave, va_wave], axis=0).astype(np.float32)
    voc_b = np.stack([vb_wave, vb_wave], axis=0).astype(np.float32)

    from automix.analysis import separate_stems

    for mode in ("vocal_duck_a", "vocal_bridge_a"):
        a_out, b_out = _apply_stem_transition_shaping(voc_a, voc_b, sr, mode, cache_dir=None)
        sa = separate_stems(a_out, sr=sr, backend="dsp")
        sb = separate_stems(b_out, sr=sr, backend="dsp")
        act_a = _detect_active_vocal_mask(sa.vocals, sr)
        act_b = _detect_active_vocal_mask(sb.vocals, sr)
        overlap_s = float(np.sum(act_a & act_b)) / float(sr)
        assert overlap_s <= 2.0, f"{mode}: sobreposição vocal simultânea durou {overlap_s:.2f} s (> 2.0 s)"

    # drum_swap: entrada escalonada drums (0.25) -> bass (0.45) -> other/vocals (>=0.65) em b_out
    beat_n = int(round(sr * 0.5))
    b_sig = np.zeros((2, n), dtype=np.float32)
    # Transientes percussivos em todas as batidas + sub 80 Hz contínuo + harmonia 1300 Hz
    for k in range(16):
        i0 = k * beat_n
        kt = np.arange(min(int(0.02 * sr), n - i0), dtype=np.float32) / sr
        click = (0.5 * np.sin(2.0 * np.pi * 3500.0 * kt) * np.exp(-kt * 250.0)).astype(np.float32)
        b_sig[:, i0 : i0 + len(click)] += click[None, :]
    b_bed = 0.22 * np.sin(2.0 * np.pi * 80.0 * t) + 0.18 * np.sin(2.0 * np.pi * 1300.0 * t)
    a_bed = 0.22 * np.sin(2.0 * np.pi * 95.0 * t) + 0.18 * np.sin(2.0 * np.pi * 900.0 * t)
    b_sig += np.stack([b_bed, b_bed], axis=0).astype(np.float32)
    a_sig = np.stack([a_bed, a_bed], axis=0).astype(np.float32)

    _, b_swapped = _apply_stem_transition_shaping(a_sig, b_sig, sr, "drum_swap", cache_dir=None)
    sb_out = separate_stems(b_swapped, sr=sr, backend="dsp")
    # Entre u=0.30 e u=0.40, drums de B já entraram enquanto bass e vocals de B ainda estão suprimidos
    w0, w1 = int(0.30 * n), int(0.40 * n)
    drums_mid_rms = float(np.sqrt(np.mean(sb_out.drums[:, w0:w1] ** 2)))
    bass_mid_rms = float(np.sqrt(np.mean(sb_out.bass[:, w0:w1] ** 2)))
    voc_mid_rms = float(np.sqrt(np.mean(sb_out.vocals[:, w0:w1] ** 2)))
    bass_end_rms = float(np.sqrt(np.mean(sb_out.bass[:, int(0.85 * n) :] ** 2)))
    assert drums_mid_rms > 1.5 * bass_mid_rms
    assert bass_mid_rms < 0.25 * bass_end_rms
    assert voc_mid_rms < 0.15 * float(np.sqrt(np.mean(sb_out.vocals[:, int(0.88 * n) :] ** 2)) + 1e-12)


def test_solo_loop_expands_before_fx_preserving_riser_and_post_loop_sub_drop() -> None:
    """Loops solo expandem primeiro: noise_riser sobe continuamente sobre o roll e sub_drop cai após o roll."""
    from automix.dsp import design_lr4_3band
    from automix.render import render_solo_part

    sr = 44100
    bpm = 120.0  # 1 batida = 0.5 s
    grid = BeatGrid.regular(bpm=bpm, count=32)
    n = int(16.0 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # Cama médio-aguda constante sem sub-grave (< 120 Hz zero) para medir riser e sub_drop com precisão
    bed = (0.12 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    deck = np.stack([bed, bed], axis=0)

    # Loop em [8..12] com repeats=2 adiciona +4 batidas (+2.0 s), transformando [0..20] em 24 batidas (12.0 s)
    loops = (LoopSpec(at_beat=8.0, length_beats=4.0, repeats=2, mode="repeat", role="buildup_roll"),)
    fx = (
        # Noise riser com mix_dry=0 em [4..12] original -> deve cobrir [4..16] expandido (2.0 s .. 8.0 s)
        EffectSpec(
            kind="noise_riser",
            at_beat=4.0,
            duration_beats=8.0,
            params={"mode": "up", "start_hz": 300.0, "end_hz": 7500.0, "level": 0.7, "mix_dry": 0.0},
        ),
        # Sub drop na batida 12 original (saída do loop) -> deve cair em 8.0 s (batida 16 expandida), não em 6.0 s!
        EffectSpec(
            kind="sub_drop",
            at_beat=12.0,
            duration_beats=2.0,
            params={"start_hz": 90.0, "end_hz": 38.0, "level": 0.9, "decay_beats": 2.0},
        ),
    )

    part = render_solo_part(deck, sr, grid, t0=0.0, t1=10.0, crossover=design_lr4_3band(sr), fx=fx, loops=loops)
    out = part.audio
    assert abs(out.shape[1] / sr - 12.0) < 0.05

    # 1. Na 2ª metade do roll expandido (6.2..7.8 s), o riser está mais forte que na 1ª metade (4.2..5.8 s)
    rms_loop_half1 = float(np.sqrt(np.mean(out[:, int(4.2 * sr) : int(5.8 * sr)] ** 2)))
    rms_loop_half2 = float(np.sqrt(np.mean(out[:, int(6.2 * sr) : int(7.8 * sr)] ** 2)))
    assert rms_loop_half2 > rms_loop_half1 * 1.35, (
        f"riser foi repetido pelo loop em vez de subir continuamente ({rms_loop_half1:.4f} vs {rms_loop_half2:.4f})"
    )

    # 2. O sub-grave (< 120 Hz) do sub_drop dispara em 8.0..9.0 s (pós-loop), não em 6.0..7.0 s
    sos_sub = signal.butter(4, 120.0 / (0.5 * sr), btype="lowpass", output="sos")
    sub_band = signal.sosfiltfilt(sos_sub, out, axis=1)
    sub_during_loop = float(np.sqrt(np.mean(sub_band[:, int(6.05 * sr) : int(7.5 * sr)] ** 2)))
    sub_at_drop = float(np.sqrt(np.mean(sub_band[:, int(8.02 * sr) : int(8.9 * sr)] ** 2)))
    assert sub_at_drop > 0.02 and sub_at_drop > sub_during_loop * 10.0


def test_post_fader_wet_routing_is_continuous_across_005_threshold() -> None:
    """Regressão: limiar 0.05 no wet causava salto invertido (~5% vs 100%, +26 dB) entre 0.049 e 0.051."""
    from automix.domain import TempoRamp
    from automix.render.engine import _accumulate_post_fader_wet

    sr = 44100
    bpm = 120.0
    ramp = TempoRamp(bpm_start=bpm, bpm_end=bpm, beats=8.0, curve="constant")
    n = int(round(ramp.duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    dry = np.stack([0.30 * np.sin(2.0 * np.pi * 1000.0 * t)] * 2, axis=0).astype(np.float32)
    fx = EffectSpec(kind="echo_out", at_beat=0.0, duration_beats=4.0, params={"tail_beats": 2.0})

    bus_lo = np.zeros_like(dry)
    bus_hi = np.zeros_like(dry)
    bus_zero = np.zeros_like(dry)
    _accumulate_post_fader_wet(bus_lo, dry, np.full(n, 0.049, dtype=np.float32), sr, bpm, ramp, fx, n, n)
    _accumulate_post_fader_wet(bus_hi, dry, np.full(n, 0.051, dtype=np.float32), sr, bpm, ramp, fx, n, n)
    _accumulate_post_fader_wet(bus_zero, dry, np.zeros(n, dtype=np.float32), sr, bpm, ramp, fx, n, n)

    rms_lo = float(np.sqrt(np.mean(bus_lo**2)))
    rms_hi = float(np.sqrt(np.mean(bus_hi**2)))
    assert float(np.max(np.abs(bus_zero))) == 0.0
    assert rms_hi > rms_lo > 0.0
    ratio = rms_hi / rms_lo
    assert abs(ratio - (0.051 / 0.049)) < 0.02, f"degrau no roteamento wet: razão={ratio:.3f} (esperado ~1.041)"


def test_insert_fx_musical_exit_and_no_double_filter_sweep() -> None:
    """Regressão: insert FX usa saída musical (sem tranco de 8 ms) e não empilha filtro DDSP + fx_out=filter_sweep."""
    from automix.domain import TempoRamp
    from automix.render.engine import _apply_insert_fx

    sr = 44100
    bpm = 120.0
    ramp = TempoRamp(bpm_start=bpm, bpm_end=bpm, beats=8.0, curve="constant")
    n = int(round(ramp.duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    buf = np.stack([
        0.40 * np.sin(2.0 * np.pi * 80.0 * t) + 0.20 * np.sin(2.0 * np.pi * 900.0 * t),
    ] * 2, axis=0).astype(np.float32)
    fx = EffectSpec(
        kind="filter_sweep", at_beat=2.0, duration_beats=4.0, params={"mode": "hp", "start_hz": 80.0, "end_hz": 2400.0},
    )
    _apply_insert_fx(buf, sr, bpm, ramp, fx, n, n, stop_deck_after=False, return_to_dry_at_end=True)

    sos_lo = signal.butter(4, 180.0 / (0.5 * sr), btype="lowpass", output="sos")
    lo = signal.sosfiltfilt(sos_lo, buf[0])
    end_idx = int(round(ramp.time(6.0) * sr))
    rms_before = float(np.sqrt(np.mean(lo[end_idx - int(0.030 * sr) : end_idx - int(0.010 * sr)] ** 2)))
    rms_after = float(np.sqrt(np.mean(lo[end_idx : end_idx + int(0.020 * sr)] ** 2)))
    jump_db = 20.0 * np.log10((rms_after + 1e-12) / (rms_before + 1e-12))
    assert abs(jump_db) < 4.0, f"salto espectral abrupto no insert FX ({jump_db:+.1f} dB)"

    # Dupla filtragem bloqueada: quando fx_out='filter_sweep' existe, filter_a_knob DDSP não é empilhado em série
    n_deck = sr * 16
    td = np.arange(n_deck, dtype=np.float32) / sr
    audio_a = np.stack([0.30 * np.sin(2.0 * np.pi * 240.0 * td)] * 2, axis=0).astype(np.float32)
    audio_b = np.zeros_like(audio_a)
    grid = BeatGrid.regular(bpm=bpm, count=64)
    ea = TrackEntry(id="a", file="a.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)
    eb = TrackEntry(id="b", file="b.wav", bpm=bpm, key="8A", lufs=-14.0, cue_in=0, cue_out=24)
    u = np.linspace(0.0, 1.0, 33)
    ones = tuple(1.0 for _ in u)
    zeros = tuple(0.0 for _ in u)
    c_with_knob = AutomationCurves(
        u=tuple(float(x) for x in u),
        gain_a=tuple(float(1.0 - x) for x in u),
        gain_b=tuple(float(x) for x in u),
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=tuple(float(0.8 * x) for x in u),
        filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    c_zero_knob = AutomationCurves(
        u=c_with_knob.u,
        gain_a=c_with_knob.gain_a, gain_b=c_with_knob.gain_b,
        eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
        eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
        filter_a_knob=zeros, filter_b_knob=zeros,
        fx_a_wet=zeros, fx_b_wet=zeros,
    )
    rtr_both = render_transition(
        audio_a, grid, ea, audio_b, grid, eb,
        TransitionSpec(from_id="a", to_id="b", style="filter_sweep", beats=8, fx_out=fx, curves=c_with_knob),
        sr,
    )
    rtr_only_fx = render_transition(
        audio_a, grid, ea, audio_b, grid, eb,
        TransitionSpec(from_id="a", to_id="b", style="filter_sweep", beats=8, fx_out=fx, curves=c_zero_knob),
        sr,
    )
    assert np.allclose(rtr_both.audio, rtr_only_fx.audio, atol=1e-5)

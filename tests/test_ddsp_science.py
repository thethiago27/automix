"""Testes unitários científicos P2/P3 do DDSP Mixer, PsychoacousticMixLoss, Otimizador e Trainer."""

from __future__ import annotations

import numpy as np
import torch

from automix.domain import BeatSpectralProfile, LoopSpec
from automix.ml import (
    DifferentiableDJMixer,
    PsychoacousticMixLoss,
    build_transition_context,
    decode_mixer_params,
    infer_acoustic_style_target,
    optimize_transition_ddsp,
    weights_for_style,
)
from automix.ml.optimizer import _initial_raw_for_style


def _make_profile(
    n: int = 64,
    low_db: float | np.ndarray = -10.0,
    mid_db: float | np.ndarray = -14.0,
    high_db: float | np.ndarray = -18.0,
    vocal: float | np.ndarray = 0.0,
) -> BeatSpectralProfile:
    def _arr(v: float | np.ndarray) -> np.ndarray:
        return np.full(n, v, dtype=np.float32) if np.isscalar(v) else np.asarray(v, dtype=np.float32)

    low = _arr(low_db)
    mid = _arr(mid_db)
    high = _arr(high_db)
    rms = np.sqrt(10.0 ** (low / 10.0) + 10.0 ** (mid / 10.0) + 10.0 ** (high / 10.0)).astype(np.float32)
    chroma = np.full((12, n), 0.05, dtype=np.float32)
    chroma[[0, 4, 7], :] = 1.0
    return BeatSpectralProfile(
        rms=rms,
        low_db=low,
        mid_db=mid,
        high_db=high,
        peak=np.ones(n, dtype=np.float32),
        centroid=np.full(n, 1800.0, dtype=np.float32),
        flatness=np.full(n, 0.12, dtype=np.float32),
        percussive_ratio=np.full(n, 0.55, dtype=np.float32),
        vocal_activity=_arr(vocal),
        chroma=chroma,
        mfcc=np.zeros((13, n), dtype=np.float32),
    )


def test_build_transition_context_preserves_full_track_contrast() -> None:
    # Faixa A: drop alto (-6 dB) nos primeiros 48b e outro calmo (-24 dB) nos últimos 16b
    low_a = np.full(64, -6.0, dtype=np.float32)
    low_a[48:] = -24.0
    mid_a = np.full(64, -10.0, dtype=np.float32)
    mid_a[48:] = -24.0
    prof_a = _make_profile(64, low_db=low_a, mid_db=mid_a, high_db=-20.0)

    # Faixa B: intro calmo (-24 dB) nos primeiros 16b e drop alto (-6 dB) depois
    low_b = np.full(64, -6.0, dtype=np.float32)
    low_b[:16] = -24.0
    mid_b = np.full(64, -10.0, dtype=np.float32)
    mid_b[:16] = -24.0
    prof_b = _make_profile(64, low_db=low_b, mid_db=mid_b, high_db=-20.0)

    ctx = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=16, n_beats=16)
    # Normalização pela faixa inteira preserva o contraste entre outro calmo de A e drop de B
    assert float(ctx.low_b.mean()) > 10.0 * float(ctx.low_a.mean())


def test_build_transition_context_loop_stem_and_b_scale_aware() -> None:
    low_a = np.linspace(-24.0, -6.0, 64, dtype=np.float32)
    voc_a = np.full(64, 0.85, dtype=np.float32)
    prof_a = _make_profile(64, low_db=low_a, vocal=voc_a)

    low_b = np.full(64, -8.0, dtype=np.float32)
    low_b[:8] = -20.0
    prof_b = _make_profile(64, low_db=low_b, vocal=0.0)

    loop_a = LoopSpec(at_beat=0.0, length_beats=4.0, repeats=4, mode="repeat", role="loop_out")
    loop_b = LoopSpec(at_beat=0.0, length_beats=4.0, repeats=2, mode="repeat", role="loop_in")
    ctx_loop = build_transition_context(
        prof_a, prof_b, cue_out_a=64, cue_in_b=8, n_beats=16,
        loop_a=loop_a, loop_b=loop_b, stem_mode="vocal_duck_a", b_scale=0.5,
    )
    ctx_raw = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=8, n_beats=16)
    # loop_a em at_beat=0 (calmo) tem muito menos grave que os últimos 16b de A; vocal_duck_a atenua vocal_a
    assert float(ctx_loop.low_a.mean()) < 0.25 * float(ctx_raw.low_a.mean())
    assert float(ctx_loop.vocal_a[0, -1]) < 0.1 * float(ctx_raw.vocal_a[0, -1])
    # loop_b teaser em 0..8 (-20 dB) derruba o começo de B comparado ao cue_in_b=8 (-8 dB)
    assert float(ctx_loop.low_b[0, 0]) < 0.5 * float(ctx_raw.low_b[0, 0])

    # stem_mode="drum_swap" reduz grave pré-swap de B e pós-swap de A; b_scale=0.5 dobra alcance em B
    low_b2 = np.full(64, -8.0, dtype=np.float32)
    low_b2[16:32] = -22.0
    prof_b2 = _make_profile(64, low_db=low_b2, vocal=0.0)
    ctx_drum = build_transition_context(
        prof_a, prof_b2, cue_out_a=64, cue_in_b=0, n_beats=16, stem_mode="drum_swap", b_scale=0.5,
    )
    assert float(ctx_drum.low_b[0, 0]) < float(ctx_drum.low_b[0, 16])
    assert float(ctx_drum.low_b[0, -1]) < 0.25 * float(ctx_drum.low_b[0, 16])


def test_ddsp_mixer_fx_wet_nonzero_gradient_and_k_weighting() -> None:
    prof_a = _make_profile(64, low_db=-10.0, mid_db=-12.0, high_db=-14.0)
    prof_b = _make_profile(64, low_db=-10.0, mid_db=-12.0, high_db=-14.0)
    ctx = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=0, n_beats=16, n_points=33)

    raw = torch.nn.Parameter(torch.zeros((1, 33, 12)))
    dec = decode_mixer_params(raw)
    mixer = DifferentiableDJMixer()
    mix = mixer(ctx, dec)

    # K-weighting ITU-R BS.1770-5: 0.72 * low + 1.00 * mid + 1.38 * high
    expected_ref_a = 0.72 * ctx.low_a + 1.00 * ctx.mid_a + 1.38 * ctx.high_a
    assert torch.allclose(mix["ref_a_loud"], expected_ref_a, atol=1e-6)
    assert torch.all(mix["wet_mid_a"][:, 4:] > 0.0)
    assert torch.all(mix["wet_high_a"][:, 4:] > 0.0)

    # Gradiente não-nulo nos canais fx_a_wet (10) e fx_b_wet (11)
    target = mix["mix_mid"].sum() + mix["mix_high"].sum() + mix["mix_loud"].sum()
    target.backward()
    assert raw.grad is not None
    assert float(torch.linalg.norm(raw.grad[..., 10])) > 1e-4
    assert float(torch.linalg.norm(raw.grad[..., 11])) > 1e-4


def test_tension_release_loss_allows_predrop_dip_and_full_release() -> None:
    prof_a = _make_profile(64, low_db=-8.0, mid_db=-12.0, high_db=-16.0)
    prof_b = _make_profile(64, low_db=-8.0, mid_db=-12.0, high_db=-16.0)
    ctx = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=0, n_beats=16, n_points=33)
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style("drop_swap"))

    t = 33
    u = np.linspace(0.0, 1.0, t)

    # Curva plana (sem dip pré-drop)
    from automix.ml.ddsp_mixer import encode_monotonic_dec, encode_monotonic_inc

    ga_flat = np.cos(0.5 * np.pi * u)
    gb_flat = np.sin(0.5 * np.pi * u)
    flat_raw = torch.zeros((1, t, 12))
    flat_raw[0, :, 0] = torch.from_numpy(encode_monotonic_dec(ga_flat))
    flat_raw[0, :, 1] = torch.from_numpy(encode_monotonic_inc(gb_flat))
    flat_raw[0, :, 2:8] = 1.5
    flat_raw[0, 0, 10:12] = -6.0
    dec_flat = decode_mixer_params(flat_raw, allow_filter=False, allow_fx_a=False, allow_fx_b=False)

    # Curva com dip de -7.5 dB no Low em u ∈ [0.25, 0.50) e soltura plena em u ≥ 0.50
    dip_amp = np.ones(t, dtype=np.float32)
    tau = np.clip((u - 0.25) / 0.25, 0.0, 1.0)
    dip_pow = 1.0 - (1.0 - 0.178) * (tau ** 1.5)
    dip_amp[(u >= 0.25) & (u < 0.50)] = np.sqrt(dip_pow[(u >= 0.25) & (u < 0.50)])

    ga_dip = np.where(u < 0.50, 1.0, 0.01)
    gb_dip = np.where(u < 0.50, 0.01, 1.0)
    eq_a_low = np.where(u < 0.50, dip_amp, 0.01)
    eq_b_low = np.where(u < 0.50, 0.01, 1.0)

    dip_raw = torch.zeros((1, t, 12))
    dip_raw[0, :, 0] = torch.from_numpy(encode_monotonic_dec(ga_dip))
    dip_raw[0, :, 1] = torch.from_numpy(encode_monotonic_inc(gb_dip))
    dip_raw[0, :, 2] = torch.logit(torch.tensor(np.clip(eq_a_low / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, :, 5] = torch.logit(torch.tensor(np.clip(eq_b_low / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, :, 3] = torch.logit(torch.tensor(np.clip(np.where(u < 0.50, 1.0, 0.01) / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, :, 4] = torch.logit(torch.tensor(np.clip(np.where(u < 0.50, 1.0, 0.01) / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, :, 6] = torch.logit(torch.tensor(np.clip(np.where(u < 0.50, 0.01, 1.0) / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, :, 7] = torch.logit(torch.tensor(np.clip(np.where(u < 0.50, 0.01, 1.0) / 1.15, 1e-3, 1 - 1e-3)))
    dip_raw[0, 0, 10:12] = -6.0
    dec_dip = decode_mixer_params(dip_raw, allow_filter=False, allow_fx_a=False, allow_fx_b=False)

    loss_flat, terms_flat = loss_fn(ctx, dec_flat, mixer(ctx, dec_flat))
    loss_dip, terms_dip = loss_fn(ctx, dec_dip, mixer(ctx, dec_dip))
    assert float(terms_dip["tension_release"]) < float(terms_flat["tension_release"])
    assert float(loss_dip) < float(loss_flat)


def test_moderate_erb_unmasking_prefers_10db_over_clash_and_overcut() -> None:
    prof_a = _make_profile(32, low_db=-12.0, mid_db=-10.0, high_db=-12.0, vocal=0.85)
    prof_b = _make_profile(32, low_db=-12.0, mid_db=-10.0, high_db=-12.0, vocal=0.0)
    ctx = build_transition_context(prof_a, prof_b, cue_out_a=32, cue_in_b=0, n_beats=16, n_points=33)
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style("eq_blend"))

    def _erb_for_b_attenuation(gain_scale: float) -> float:
        t = 33
        g = torch.full((1, t), 0.707)
        one = torch.ones((1, t))
        att = torch.full((1, t), gain_scale)
        zero = torch.zeros((1, t))
        from automix.ml.ddsp_mixer import DecodedCurves

        dec = DecodedCurves(
            gain_a=g, gain_b=g,
            eq_a_low=one, eq_a_mid=one, eq_a_high=one,
            eq_b_low=zero, eq_b_mid=att, eq_b_high=att,
            filter_a_knob=zero, filter_b_knob=zero,
            fx_a_wet=zero, fx_b_wet=zero,
        )
        per = loss_fn.per_sample_terms(ctx, dec, mixer(ctx, dec))
        return float(per["erb_unmask"].item())

    l_clash = _erb_for_b_attenuation(1.0)         # SMR = 0 dB (choque)
    l_10db = _erb_for_b_attenuation(10 ** -0.5)   # SMR = 10 dB (-10 dB em potência)
    l_overcut = _erb_for_b_attenuation(0.1)       # SMR = 20 dB (over-cut!)
    assert l_10db < l_clash
    assert l_10db < l_overcut


def test_filter_tv_reg_and_vinyl_brake_cut_gain_drop() -> None:
    prof_a = _make_profile(64, low_db=-10.0, mid_db=-14.0, high_db=-18.0)
    prof_b = _make_profile(64, low_db=-10.0, mid_db=-14.0, high_db=-18.0)
    ctx = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=0, n_beats=16, n_points=33)
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style("filter_sweep"))

    t = 33
    from automix.ml.ddsp_mixer import DecodedCurves

    one = torch.ones((1, t))
    zero = torch.zeros((1, t))
    smooth_sweep = torch.linspace(0.0, 0.8, t).unsqueeze(0)
    jagged_sweep = torch.tensor([0.8 if i % 2 == 0 else -0.8 for i in range(t)]).unsqueeze(0)

    dec_sm = DecodedCurves(one, one, one, one, one, one, one, one, smooth_sweep, zero, zero, zero)
    dec_jg = DecodedCurves(one, one, one, one, one, one, one, one, jagged_sweep, zero, zero, zero)
    flt_sm = float(loss_fn.per_sample_terms(ctx, dec_sm, mixer(ctx, dec_sm))["filter_reg"].item())
    flt_jg = float(loss_fn.per_sample_terms(ctx, dec_jg, mixer(ctx, dec_jg))["filter_reg"].item())
    assert flt_sm < 0.05
    assert flt_jg > 10.0 * flt_sm

    # loop_out_blend permite filtro ativo
    curves_loop, _ = optimize_transition_ddsp(prof_a, prof_b, 64, 0, 16, style="loop_out_blend", steps=15)
    assert len(curves_loop.u) == 33

    # vinyl_brake_cut e backspin_cut derrubam gain_a para ~0.0 em u = 0.50 (fim do efeito)
    for style in ("vinyl_brake_cut", "backspin_cut"):
        raw = torch.from_numpy(_initial_raw_for_style(style, 33))  # type: ignore[arg-type]
        init_dec = decode_mixer_params(raw, allow_filter=True)
        assert float(init_dec.gain_a[0, 16].item()) < 0.05
        curves, _ = optimize_transition_ddsp(prof_a, prof_b, 64, 0, 16, style=style, steps=40)  # type: ignore[arg-type]
        assert curves.gain_a[16] < 0.15


def test_infer_acoustic_style_target_breaks_bass_swap_funnel() -> None:
    assert (
        infer_acoustic_style_target(
            124.0, 124.0, 0.05, 0.65, 0.15, archetype="drop_outro_x_buildup_drop"
        )
        == "riser_drop_swap"
    )
    assert (
        infer_acoustic_style_target(124.0, 124.0, 0.05, 0.65, 0.05, archetype="drop_x_drop")
        == "drop_swap"
    )
    assert (
        infer_acoustic_style_target(
            124.0, 124.0, 0.05, 0.55, 0.02, has_loop_out=True, has_loop_in=True, creativity="club"
        )
        == "loop_out_blend"
    )
    assert (
        infer_acoustic_style_target(124.0, 124.0, 0.16, 0.50, 0.0, has_stems=True)
        == "stem_vocal_bridge"
    )
    assert (
        infer_acoustic_style_target(124.0, 124.0, 0.05, 0.45, 0.0, tiv_similarity=0.40, creativity="club")
        == "filter_sweep"
    )
    assert (
        infer_acoustic_style_target(124.0, 124.0, 0.05, 0.15, 0.0, creativity="subtle")
        == "crossfade"
    )
    # Retrocompatibilidade posicional preservada
    assert infer_acoustic_style_target(124.0, 124.0, 0.0, 0.10, 0.0) == "bass_swap"


def test_ddsp_monotonic_faders_style_filters_and_wet_smoothness() -> None:
    """Faders, filtros e envios wet são monotônicos por construção, filtros respeitam estilo e wet entra na suavidade."""
    from automix.domain import TRANSITION_STYLES, AutomationCurves
    from automix.ml.ddsp_mixer import DecodedCurves

    torch.manual_seed(7)
    adv_raw = torch.randn(4, 33, 12) * 4.0

    # 1. Mesmo sob entradas adversárias, faders, filtros e envios wet nunca invertem direção
    for style in TRANSITION_STYLES:
        dec = decode_mixer_params(adv_raw, allow_filter=True, style=style)
        assert torch.all(dec.gain_a[:, 1:] <= dec.gain_a[:, :-1] + 1e-6), f"{style}: gain_a não-monotônico"
        assert torch.all(dec.gain_b[:, 1:] >= dec.gain_b[:, :-1] - 1e-6), f"{style}: gain_b não-monotônico"
        assert torch.allclose(dec.gain_a[:, 0], torch.ones(4), atol=1e-6)
        assert torch.allclose(dec.gain_a[:, -1], torch.zeros(4), atol=1e-6)
        assert torch.allclose(dec.gain_b[:, 0], torch.zeros(4), atol=1e-6)
        assert torch.allclose(dec.gain_b[:, -1], torch.ones(4), atol=1e-6)
        assert torch.all(dec.fx_a_wet[:, 1:] >= dec.fx_a_wet[:, :-1] - 1e-6)
        assert torch.all(dec.fx_b_wet[:, 1:] <= dec.fx_b_wet[:, :-1] + 1e-6)

        if style in ("bass_swap", "eq_blend", "stem_vocal_bridge", "crossfade"):
            assert float(dec.filter_a_knob.abs().max()) == 0.0
            assert float(dec.filter_b_knob.abs().max()) == 0.0
            if style == "crossfade":
                for eq_t in (
                    dec.eq_a_low, dec.eq_a_mid, dec.eq_a_high,
                    dec.eq_b_low, dec.eq_b_mid, dec.eq_b_high,
                ):
                    assert torch.allclose(eq_t, torch.ones_like(eq_t), atol=1e-6)
        elif style == "filter_sweep":
            assert torch.all(dec.filter_a_knob >= -1e-6)
            assert torch.all(dec.filter_a_knob[:, 1:] >= dec.filter_a_knob[:, :-1] - 1e-6)
            assert torch.all(dec.filter_b_knob <= 1e-6)
            assert torch.all(dec.filter_b_knob[:, 1:] >= dec.filter_b_knob[:, :-1] - 1e-6)
        elif style in ("riser_drop_swap", "echo_out", "drop_swap", "vinyl_brake_cut", "backspin_cut"):
            assert torch.all(dec.filter_a_knob >= -1e-6)
            assert float(dec.filter_b_knob.abs().max()) == 0.0

    # 2. Penalidade de suavidade inclui fx_a_wet/fx_b_wet e penaliza oscilações curtas e faders não-monotônicos
    prof_a = _make_profile(64, low_db=-10.0, mid_db=-12.0, high_db=-14.0)
    prof_b = _make_profile(64, low_db=-10.0, mid_db=-12.0, high_db=-14.0)
    ctx = build_transition_context(prof_a, prof_b, cue_out_a=64, cue_in_b=0, n_beats=16, n_points=33)
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style("echo_out"))

    u = torch.linspace(0.0, 1.0, 33).unsqueeze(0)
    one = torch.ones((1, 33))
    zero = torch.zeros((1, 33))
    smooth_wet = 0.7 * u
    jagged_wet = torch.tensor([[0.7 if i % 2 == 1 else 0.05 for i in range(33)]], dtype=torch.float32)

    dec_smooth_wet = DecodedCurves(1.0 - u, u, one, one, one, one, one, one, zero, zero, smooth_wet, zero)
    dec_jagged_wet = DecodedCurves(1.0 - u, u, one, one, one, one, one, one, zero, zero, jagged_wet, zero)
    s_smooth = float(loss_fn.per_sample_terms(ctx, dec_smooth_wet, mixer(ctx, dec_smooth_wet))["smoothness"].item())
    s_jagged = float(loss_fn.per_sample_terms(ctx, dec_jagged_wet, mixer(ctx, dec_jagged_wet))["smoothness"].item())
    assert s_jagged > s_smooth * 10.0, f"wet oscilante não foi penalizado ({s_smooth:.4f} vs {s_jagged:.4f})"

    # 3. Otimização real preserva monotonicidade e saltos curtos em filter_sweep e echo_out
    for style in ("filter_sweep", "echo_out", "bass_swap"):
        curves, _ = optimize_transition_ddsp(prof_a, prof_b, 64, 0, 16, style=style, steps=60)  # type: ignore[arg-type]
        ga = np.asarray(curves.gain_a)
        gb = np.asarray(curves.gain_b)
        fa = np.asarray(curves.filter_a_knob)
        fb = np.asarray(curves.filter_b_knob)
        fxa = np.asarray(curves.fx_a_wet)
        assert float(np.max(np.diff(ga))) <= 1e-5
        assert float(np.min(np.diff(gb))) >= -1e-5
        assert float(np.min(np.diff(fa))) >= -1e-5
        assert float(np.min(np.diff(fb))) >= -1e-5
        assert float(np.min(np.diff(fxa))) >= -1e-5
        assert float(np.max(np.abs(np.diff(fxa)))) < 0.25

    # 4. Estilo crossfade retorna equal-power puro (EQ plano 1.0, filtro 0.0, sem FX wet)
    xf_curves, xf_metrics = optimize_transition_ddsp(prof_a, prof_b, 64, 0, 16, style="crossfade", steps=40)
    assert xf_curves == AutomationCurves.equal_power(33)
    assert xf_metrics["improvement_pct"] == 0.0
    assert np.isfinite(xf_metrics["total"])

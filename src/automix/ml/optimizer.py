"""Otimizador DDSP Zero-Shot: encontra por gradiente as curvas ótimas de EQ, fader e filtro
para qualquer par de músicas diretamente a partir dos seus espectros alinhados.
"""

from __future__ import annotations

import numpy as np
import torch

from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import AutomationCurves, BeatSpectralProfile, EffectSpec, LoopSpec, TransitionStyle
from .ddsp_mixer import (
    STYLE_FILTER_LIMITS,
    DecodedCurves,
    DifferentiableDJMixer,
    TransitionContext,
    build_transition_context,
    decode_mixer_params,
    encode_monotonic_dec,
    encode_monotonic_inc,
    encode_signed_sweep,
)
from .losses import PsychoacousticMixLoss, weights_for_style

_POST_FADER_FX_KINDS: frozenset[str] = frozenset({"echo_out", "spiral_echo", "reverb_wash"})


def _logit(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    c = np.clip(x, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def _initial_raw_for_style(style: TransitionStyle, n_points: int) -> np.ndarray:
    """Semente inicial musicalmente sensata (e estritamente monotônica em faders/filtros/wet)."""
    u = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
    raw = np.zeros((1, n_points, 12), dtype=np.float32)
    sign_a, max_a, sign_b, max_b = STYLE_FILTER_LIMITS[style]

    # Envios wet começam praticamente fechados (salvo estilos com cauda pós-fader)
    raw[0, 0, 10] = -4.0
    raw[0, 0, 11] = -4.0
    # Filtros começam fechados até o estilo semear uma varredura expressiva
    raw[0, 0, 8] = -3.5
    raw[0, 0, 9] = -3.5

    if style in ("bass_swap", "loop_out_blend"):
        tmpl = AutomationCurves.bass_swap_template(n_points, swap_u=0.5)
        raw[0, :, 0] = encode_monotonic_dec(np.asarray(tmpl.gain_a))
        raw[0, :, 1] = encode_monotonic_inc(np.asarray(tmpl.gain_b))
        raw[0, :, 2] = _logit(np.asarray(tmpl.eq_a_low) / 1.15)
        raw[0, :, 3] = _logit(np.asarray(tmpl.eq_a_mid) / 1.15)
        raw[0, :, 4] = _logit(np.asarray(tmpl.eq_a_high) / 1.15)
        raw[0, :, 5] = _logit(np.asarray(tmpl.eq_b_low) / 1.15)
        raw[0, :, 6] = _logit(np.asarray(tmpl.eq_b_mid) / 1.15)
        raw[0, :, 7] = _logit(np.asarray(tmpl.eq_b_high) / 1.15)
    elif style == "filter_sweep":
        # A varre HPF positivo saindo; B abre de LPF negativo para flat
        raw[0, :, 0] = encode_monotonic_dec(np.clip(1.0 - u ** 1.4, 0.0, 1.0))
        raw[0, :, 1] = encode_monotonic_inc(np.clip(u ** 0.75, 0.0, 1.0))
        raw[0, :, 2:8] = 1.4  # EQ perto de 1.0
        raw[0, :, 8] = encode_signed_sweep(
            0.78 * (u ** 1.3), increasing_mag=True, max_abs=max_a, fixed_sign=sign_a,
        )
        raw[0, :, 9] = encode_signed_sweep(
            -0.62 * ((1.0 - u) ** 1.3), increasing_mag=False, max_abs=max_b, fixed_sign=sign_b,
        )
    elif style == "echo_out":
        # Entrega mais rápida no último terço com cauda de eco pós-fader em A
        raw[0, :, 0] = encode_monotonic_dec(1.0 / (1.0 + np.exp(12.0 * (u - 0.62))))
        raw[0, :, 1] = encode_monotonic_inc(1.0 / (1.0 + np.exp(-12.0 * (u - 0.52))))
        raw[0, :, 2:8] = 1.2
        raw[0, :, 10] = encode_signed_sweep(
            0.72 * (u ** 1.3), increasing_mag=True, max_abs=0.85, fixed_sign=1,
        )
    elif style in ("vinyl_brake_cut", "backspin_cut"):
        # Fader A cai íngreme para ~0.0 exatamente em u = 0.50 (fim do freio/backspin!)
        raw[0, :, 0] = encode_monotonic_dec(1.0 / (1.0 + np.exp(28.0 * (u - 0.36))), eps=1e-5)
        raw[0, :, 1] = encode_monotonic_inc(1.0 / (1.0 + np.exp(-24.0 * (u - 0.48))), eps=1e-5)
        raw[0, :, 2:8] = 1.2
    elif style in ("drop_swap", "riser_drop_swap"):
        # Troca limpa e rápida exatamente no meio (u=0.5); riser_drop_swap adiciona HPF crescente em A
        raw[0, :, 0] = encode_monotonic_dec(1.0 / (1.0 + np.exp(18.0 * (u - 0.52))))
        raw[0, :, 1] = encode_monotonic_inc(1.0 / (1.0 + np.exp(-18.0 * (u - 0.48))))
        raw[0, :, 2] = _logit(1.0 / (1.0 + np.exp(24.0 * (u - 0.5))))
        raw[0, :, 5] = _logit(1.0 / (1.0 + np.exp(-24.0 * (u - 0.5))))
        raw[0, :, 3:5] = 1.2
        raw[0, :, 6:8] = 1.2
        if style == "riser_drop_swap":
            raw[0, :, 8] = encode_signed_sweep(
                0.68 * (u ** 1.2), increasing_mag=True, max_abs=max_a, fixed_sign=sign_a,
            )
    elif style == "crossfade":
        tmpl = AutomationCurves.equal_power(n_points)
        raw[0, :, 0] = encode_monotonic_dec(np.asarray(tmpl.gain_a))
        raw[0, :, 1] = encode_monotonic_inc(np.asarray(tmpl.gain_b))
        raw[0, :, 2:8] = _logit(np.full(n_points, 1.0 / 1.15, dtype=np.float32))[:, None]
    else:  # eq_blend / stem_vocal_bridge
        tmpl = AutomationCurves.equal_power(n_points)
        raw[0, :, 0] = encode_monotonic_dec(np.asarray(tmpl.gain_a))
        raw[0, :, 1] = encode_monotonic_inc(np.asarray(tmpl.gain_b))
        # Bass swap suave por padrão mesmo em eq_blend
        swap = 1.0 / (1.0 + np.exp(-14.0 * (u - 0.5)))
        raw[0, :, 2] = _logit((1.0 - swap) / 1.15)
        raw[0, :, 5] = _logit(swap / 1.15)
        raw[0, :, 3:5] = 1.2
        raw[0, :, 6:8] = 1.2

    return raw


def _curves_to_decoded(curves: AutomationCurves, device: torch.device) -> DecodedCurves:
    def _t(seq: tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(seq, dtype=torch.float32, device=device).unsqueeze(0)

    return DecodedCurves(
        gain_a=_t(curves.gain_a), gain_b=_t(curves.gain_b),
        eq_a_low=_t(curves.eq_a_low), eq_a_mid=_t(curves.eq_a_mid), eq_a_high=_t(curves.eq_a_high),
        eq_b_low=_t(curves.eq_b_low), eq_b_mid=_t(curves.eq_b_mid), eq_b_high=_t(curves.eq_b_high),
        filter_a_knob=_t(curves.filter_a_knob), filter_b_knob=_t(curves.filter_b_knob),
        fx_a_wet=_t(curves.fx_a_wet), fx_b_wet=_t(curves.fx_b_wet),
    )


def evaluate_curves(
    ctx: TransitionContext,
    curves: AutomationCurves,
    style: TransitionStyle = "bass_swap",
) -> dict[str, float]:
    """Avalia quantitativamente um conjunto de curvas sob a função de perda psicoacústica."""
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style(style))
    with torch.no_grad():
        dec = _curves_to_decoded(curves, ctx.low_a.device)
        mix = mixer(ctx, dec)
        _, terms = loss_fn(ctx, dec, mix)
    return {k: float(v.item()) for k, v in terms.items()}


def optimize_transition_ddsp(
    profile_a: BeatSpectralProfile,
    profile_b: BeatSpectralProfile,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    style: TransitionStyle = "bass_swap",
    bpm_a: float = 124.0,
    bpm_b: float = 124.0,
    camelot_score: float = 0.9,
    n_points: int = 33,
    steps: int = 120,
    lr: float = 0.06,
    init_curves: AutomationCurves | None = None,
    should_cancel: CancelCheck | None = None,
    loop_a: LoopSpec | None = None,
    loop_b: LoopSpec | None = None,
    stem_mode: str = "none",
    b_scale: float = 1.0,
    fx_out: EffectSpec | None = None,
    fx_in: EffectSpec | None = None,
) -> tuple[AutomationCurves, dict[str, float]]:
    """Otimiza as curvas contínuas de mixagem via gradiente através do DifferentiableDJMixer.

    Retorna `(curvas_otimizadas, metricas_auditoria)` incluindo melhoria percentual sobre
    um crossfade equal-power convencional. `should_cancel` é conferido a cada passo
    (levanta `OperationCancelled`).
    """
    ctx = build_transition_context(
        profile_a, profile_b, cue_out_a, cue_in_b, n_beats,
        bpm_a=bpm_a, bpm_b=bpm_b, camelot_score=camelot_score,
        n_points=n_points, device="cpu",
        loop_a=loop_a, loop_b=loop_b, stem_mode=stem_mode, b_scale=b_scale,
    )
    mixer = DifferentiableDJMixer()
    loss_fn = PsychoacousticMixLoss(weights_for_style(style))
    sign_a, max_a, sign_b, max_b = STYLE_FILTER_LIMITS[style]
    allow_filter = (sign_a != 0 and max_a > 0.0) or (sign_b != 0 and max_b > 0.0)
    # Evita dupla filtragem quando um insert `filter_sweep` explícito já atua no deck
    allow_filter_a = not (fx_out is not None and fx_out.kind == "filter_sweep")
    allow_filter_b = not (fx_in is not None and fx_in.kind == "filter_sweep")
    # Só ativa envio wet no DDSP quando o deck tem FX pós-fader (ou estilo `echo_out` sem fx_out explícito)
    allow_fx_a = (fx_out.kind in _POST_FADER_FX_KINDS) if fx_out is not None else (style == "echo_out")
    allow_fx_b = (fx_in.kind in _POST_FADER_FX_KINDS) if fx_in is not None else False

    # Baseline equal-power para auditoria objetiva
    equal_power_curves = AutomationCurves.equal_power(n_points)
    baseline_metrics = evaluate_curves(ctx, equal_power_curves, style=style)

    if style == "crossfade":
        # Crossfade limpo: equal-power puro (EQ plano 1.0, filtro 0.0, sem FX wet), sem esculpir bandas via DDSP
        raise_if_cancelled(should_cancel)
        base_total = max(1e-6, baseline_metrics["total"])
        result_terms = dict(baseline_metrics)
        result_terms["baseline_loss"] = base_total
        result_terms["improvement_pct"] = 0.0
        return equal_power_curves, result_terms

    if init_curves is not None and len(init_curves.u) == n_points:
        raw_init = np.zeros((1, n_points, 12), dtype=np.float32)
        raw_init[0, :, 0] = encode_monotonic_dec(np.asarray(init_curves.gain_a))
        raw_init[0, :, 1] = encode_monotonic_inc(np.asarray(init_curves.gain_b))
        raw_init[0, :, 2] = _logit(np.asarray(init_curves.eq_a_low) / 1.15)
        raw_init[0, :, 3] = _logit(np.asarray(init_curves.eq_a_mid) / 1.15)
        raw_init[0, :, 4] = _logit(np.asarray(init_curves.eq_a_high) / 1.15)
        raw_init[0, :, 5] = _logit(np.asarray(init_curves.eq_b_low) / 1.15)
        raw_init[0, :, 6] = _logit(np.asarray(init_curves.eq_b_mid) / 1.15)
        raw_init[0, :, 7] = _logit(np.asarray(init_curves.eq_b_high) / 1.15)
        raw_init[0, :, 8] = encode_signed_sweep(
            np.asarray(init_curves.filter_a_knob),
            increasing_mag=True,
            max_abs=max_a if max_a > 0.0 else 0.85,
            fixed_sign=sign_a if sign_a != 0 else None,
        )
        raw_init[0, :, 9] = encode_signed_sweep(
            np.asarray(init_curves.filter_b_knob),
            increasing_mag=False,
            max_abs=max_b if max_b > 0.0 else 0.85,
            fixed_sign=sign_b if sign_b != 0 else None,
        )
        raw_init[0, :, 10] = encode_signed_sweep(
            np.asarray(init_curves.fx_a_wet), increasing_mag=True, max_abs=0.85, fixed_sign=1,
        )
        raw_init[0, :, 11] = encode_signed_sweep(
            np.asarray(init_curves.fx_b_wet), increasing_mag=False, max_abs=0.85, fixed_sign=1,
        )
    else:
        raw_init = _initial_raw_for_style(style, n_points)

    params = torch.nn.Parameter(torch.from_numpy(raw_init))
    opt = torch.optim.Adam([params], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    best_loss = float("inf")
    best_curves = AutomationCurves.equal_power(n_points)
    best_terms: dict[str, float] = {}

    for _ in range(steps):
        raise_if_cancelled(should_cancel)
        opt.zero_grad()
        dec = decode_mixer_params(
            params,
            allow_filter=allow_filter,
            style=style,
            allow_filter_a=allow_filter_a,
            allow_filter_b=allow_filter_b,
            allow_fx_a=allow_fx_a,
            allow_fx_b=allow_fx_b,
        )
        mix = mixer(ctx, dec)
        loss, terms = loss_fn(ctx, dec, mix)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([params], max_norm=2.0)
        opt.step()
        sched.step()

        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_curves = dec.to_automation_curves(0)
            best_terms = {k: float(v.item()) for k, v in terms.items()}

    base_total = max(1e-6, baseline_metrics["total"])
    improvement_pct = 100.0 * (base_total - best_loss) / base_total
    best_terms["baseline_loss"] = base_total
    best_terms["improvement_pct"] = improvement_pct
    return best_curves, best_terms


def evaluate_transition_curves(
    profile_a: BeatSpectralProfile,
    profile_b: BeatSpectralProfile,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    curves: AutomationCurves,
    style: TransitionStyle = "bass_swap",
    bpm_a: float = 124.0,
    bpm_b: float = 124.0,
    camelot_score: float = 0.9,
    loop_a: LoopSpec | None = None,
    loop_b: LoopSpec | None = None,
    stem_mode: str = "none",
    b_scale: float = 1.0,
) -> dict[str, float]:
    """As métricas de `optimize_transition_ddsp` para curvas fixas, sem otimizar (ex.: o template do mashup)."""
    ctx = build_transition_context(
        profile_a, profile_b, cue_out_a, cue_in_b, n_beats,
        bpm_a=bpm_a, bpm_b=bpm_b, camelot_score=camelot_score,
        n_points=len(curves.u), device="cpu",
        loop_a=loop_a, loop_b=loop_b, stem_mode=stem_mode, b_scale=b_scale,
    )
    terms = evaluate_curves(ctx, curves, style=style)
    base_total = max(1e-6, evaluate_curves(ctx, AutomationCurves.equal_power(len(curves.u)), style=style)["total"])
    terms["baseline_loss"] = base_total
    terms["improvement_pct"] = 100.0 * (base_total - terms["total"]) / base_total
    return terms

"""Função de perda psicoacústica composta para otimização DDSP e treino da rede neural DJ."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..domain import TRANSITION_STYLES, TransitionStyle
from .ddsp_mixer import DecodedCurves, TransitionContext


@dataclass(frozen=True)
class LossWeights:
    loudness: float = 2.4
    bass_clash: float = 3.8
    vocal_clash: float = 4.2
    spectral_masking: float = 1.4
    smoothness: float = 1.2
    band_balance: float = 0.9
    filter_reg: float = 0.35
    tension_release: float = 0.0
    erb_unmask: float = 1.0
    is_drop_style: bool = False


def weights_for_style(style: TransitionStyle) -> LossWeights:
    """Ajusta os pesos psicoacústicos conforme a intenção musical do estilo DJ."""
    if style == "bass_swap":
        return LossWeights(
            loudness=2.5, bass_clash=5.0, vocal_clash=4.0, spectral_masking=1.3, smoothness=1.0, filter_reg=0.8,
            tension_release=0.0, erb_unmask=1.0, is_drop_style=False,
        )
    if style == "eq_blend":
        return LossWeights(
            loudness=2.8, bass_clash=3.6, vocal_clash=4.2, spectral_masking=1.8, smoothness=1.8, filter_reg=0.9,
            tension_release=0.0, erb_unmask=1.4, is_drop_style=False,
        )
    if style == "filter_sweep":
        return LossWeights(
            loudness=2.2, bass_clash=3.5, vocal_clash=3.8, spectral_masking=1.5, smoothness=1.3, filter_reg=0.12,
            tension_release=0.0, erb_unmask=1.2, is_drop_style=False,
        )
    if style == "echo_out":
        return LossWeights(
            loudness=1.8, bass_clash=4.0, vocal_clash=4.5, spectral_masking=1.6, smoothness=0.9, filter_reg=0.25,
            tension_release=1.2, erb_unmask=1.0, is_drop_style=True,
        )
    if style == "stem_vocal_bridge":
        return LossWeights(
            loudness=2.4, bass_clash=4.5, vocal_clash=5.5, spectral_masking=1.4, smoothness=1.4, filter_reg=0.5,
            tension_release=0.0, erb_unmask=1.4, is_drop_style=False,
        )
    if style == "drop_swap":
        return LossWeights(
            loudness=2.4, bass_clash=5.2, vocal_clash=4.0, spectral_masking=1.6, smoothness=0.5, filter_reg=0.4,
            tension_release=2.2, erb_unmask=0.9, is_drop_style=True,
        )
    if style == "loop_out_blend":
        return LossWeights(
            loudness=2.6, bass_clash=5.0, vocal_clash=3.6, spectral_masking=1.4, smoothness=1.5, filter_reg=0.22,
            tension_release=0.0, erb_unmask=1.3, is_drop_style=False,
        )
    if style == "riser_drop_swap":
        return LossWeights(
            loudness=2.2, bass_clash=5.4, vocal_clash=4.2, spectral_masking=1.6, smoothness=0.6, filter_reg=0.15,
            tension_release=2.4, erb_unmask=0.9, is_drop_style=True,
        )
    if style == "crossfade":
        return LossWeights(
            loudness=3.2, bass_clash=0.4, vocal_clash=0.6, spectral_masking=0.3, smoothness=2.8,
            band_balance=1.2, filter_reg=1.0, tension_release=0.0, erb_unmask=0.0, is_drop_style=False,
        )
    if style == "backspin_cut":
        return LossWeights(
            loudness=1.5, bass_clash=4.8, vocal_clash=4.5, spectral_masking=1.8, smoothness=0.35, filter_reg=0.25,
            tension_release=1.8, erb_unmask=0.8, is_drop_style=True,
        )
    # vinyl_brake_cut
    return LossWeights(
        loudness=1.5, bass_clash=4.5, vocal_clash=4.5, spectral_masking=1.8, smoothness=0.4, filter_reg=0.3,
        tension_release=1.8, erb_unmask=0.8, is_drop_style=True,
    )


# Ordem dos termos ponderáveis da perda (colunas de `style_weight_table`).
WEIGHT_FIELDS: tuple[str, ...] = (
    "loudness",
    "bass_clash",
    "vocal_clash",
    "spectral_masking",
    "band_balance",
    "smoothness",
    "filter_reg",
    "tension_release",
    "erb_unmask",
)


def style_weight_table(styles: tuple[TransitionStyle, ...] = TRANSITION_STYLES) -> torch.Tensor:
    """Pesos de `weights_for_style` de cada estilo: tensor `(n_estilos, len(WEIGHT_FIELDS))`.

    Indexado pelo rótulo de estilo, dá os pesos por exemplo de um lote com estilos diferentes.
    """
    rows = [[float(getattr(weights_for_style(s), f)) for f in WEIGHT_FIELDS] for s in styles]
    return torch.tensor(rows, dtype=torch.float32)


def drop_style_mask(styles: tuple[TransitionStyle, ...] = TRANSITION_STYLES) -> torch.Tensor:
    """Máscara booleana `(n_estilos,)` indicando quais estilos usam envelope de tensão-liberação (drop/cut)."""
    return torch.tensor([bool(weights_for_style(s).is_drop_style) for s in styles], dtype=torch.bool)


def _per_sample_mean(x: torch.Tensor) -> torch.Tensor:
    """Média de tudo exceto a dimensão do lote: `(B, ...)` -> `(B,)`."""
    return x.reshape(x.shape[0], -1).mean(dim=1)


class PsychoacousticMixLoss(nn.Module):
    """Avalia a qualidade de engenharia de som de uma transição de forma 100% diferenciável."""

    def __init__(self, weights: LossWeights | None = None):
        super().__init__()
        self.w = weights or LossWeights()

    def per_sample_terms(
        self,
        ctx: TransitionContext,
        curves: DecodedCurves,
        mix: dict[str, torch.Tensor],
        *,
        is_drop_style: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Cada termo da perda separado por exemplo do lote: `{nome: (B,)}`, chaves de `WEIGHT_FIELDS`."""
        t = ctx.low_a.shape[1]
        u = torch.linspace(0.0, 1.0, t, device=ctx.low_a.device, dtype=ctx.low_a.dtype).unsqueeze(0)

        # 1. Continuidade de Loudness + Envelope de Tensão-Liberação (drop/cut styles)
        eps = 1e-4
        lin_loud = (1.0 - u) * mix["ref_a_loud"] + u * mix["ref_b_loud"]
        lin_low = (1.0 - u) * ctx.low_a + u * ctx.low_b

        # Pre-drop breath & dip de -6..-9 dB em Low (0.178 ≈ -7.5 dB) em u ∈ [0.25, 0.50), soltura plena em u ≥ 0.50
        tau = torch.clamp((u - 0.25) / 0.25, 0.0, 1.0)
        low_dip = 1.0 - (1.0 - 0.178) * (tau ** 1.5)
        loud_dip = 1.0 - 0.45 * (tau ** 2.0)
        tension_low = torch.where(
            u < 0.25, lin_low, torch.where(u < 0.50, lin_low * low_dip, ctx.low_b)
        )
        tension_loud = torch.where(
            u < 0.25, lin_loud, torch.where(u < 0.50, lin_loud * loud_dip, mix["ref_b_loud"])
        )

        if is_drop_style is not None:
            drop_m = is_drop_style.to(device=ctx.low_a.device, dtype=torch.bool).view(-1, 1)
            target_loud = torch.where(drop_m, tension_loud, lin_loud)
            target_low = torch.where(drop_m, tension_low, lin_low)
        else:
            target_loud = tension_loud if self.w.is_drop_style else lin_loud
            target_low = tension_low if self.w.is_drop_style else lin_low

        log_mix = torch.log(mix["mix_loud"] + eps)
        log_ref = torch.log(target_loud + eps)
        l_loud = _per_sample_mean((log_mix - log_ref) ** 2)

        l_tension = 0.15 * (
            _per_sample_mean((torch.log(mix["mix_low"] + eps) - torch.log(tension_low + eps)) ** 2)
            + 0.6 * _per_sample_mean((log_mix - torch.log(tension_loud + eps)) ** 2)
        )

        # 2. Penalidade de Choque de Grave (Bass Clash): nunca somar dois kicks/sub-basses!
        bass_norm = torch.mean(ctx.low_a + ctx.low_b, dim=1, keepdim=True) + eps
        l_bass = _per_sample_mean(torch.sqrt(mix["p_low_a"] * mix["p_low_b"] + 1e-9) / bass_norm)

        # 3. Penalidade de Choque Vocal (Vocal Clash): evita duas vozes cantando juntas!
        l_vocal = _per_sample_mean(torch.sqrt(mix["p_voc_a"] * mix["p_voc_b"] + 1e-9))

        # 4. Mascaramento Espectral & Tensão Harmônica (Tonnetz):
        harm_weight = 1.0 + 2.5 * ctx.tonnetz_dist
        mid_norm = torch.mean(ctx.mid_a + ctx.mid_b, dim=1, keepdim=True) + eps
        high_norm = torch.mean(ctx.high_a + ctx.high_b, dim=1, keepdim=True) + eps
        mid_overlap = torch.sqrt(mix["p_mid_a"] * mix["p_mid_b"] + 1e-9) / mid_norm
        high_overlap = torch.sqrt(mix["p_high_a"] * mix["p_high_b"] + 1e-9) / high_norm
        l_mask = _per_sample_mean(harm_weight * (0.7 * mid_overlap + 0.3 * high_overlap))

        # 5. Equilíbrio Espectral por Banda (usa tension_low para estilos de drop/cut!)
        target_mid = (1.0 - u) * ctx.mid_a + u * ctx.mid_b
        target_high = (1.0 - u) * ctx.high_a + u * ctx.high_b
        l_bal = (
            _per_sample_mean((torch.log(mix["mix_low"] + eps) - torch.log(target_low + eps)) ** 2)
            + 0.7 * _per_sample_mean((torch.log(mix["mix_mid"] + eps) - torch.log(target_mid + eps)) ** 2)
            + 0.5 * _per_sample_mean((torch.log(mix["mix_high"] + eps) - torch.log(target_high + eps)) ** 2)
        ) / 2.2

        # 6. Suavidade dos movimentos de fader/EQ/filtro/FX wet (1ª e 2ª derivadas, reversões curtas e saltos)
        all_curves = torch.stack([
            curves.gain_a, curves.gain_b,
            curves.eq_a_low, curves.eq_a_mid, curves.eq_a_high,
            curves.eq_b_low, curves.eq_b_mid, curves.eq_b_high,
            curves.filter_a_knob, curves.filter_b_knob,
            curves.fx_a_wet, curves.fx_b_wet,
        ], dim=-1)  # (B, T, 12)
        d1 = all_curves[:, 1:, :] - all_curves[:, :-1, :]
        d2 = d1[:, 1:, :] - d1[:, :-1, :]
        # Penaliza oscilações curtas (reversões de sinal entre passos consecutivos) em todas as curvas
        rev_prod = -(d1[:, :-1, :] * d1[:, 1:, :])
        l_rev = _per_sample_mean(torch.sqrt(F.relu(rev_prod) + 1e-8) - 1e-4)
        # Regularização específica para envios wet (TV, curvatura e limite de salto por passo)
        d1_fx = d1[..., 10:12]
        d2_fx = d2[..., 10:12]
        l_fx_smooth = (
            _per_sample_mean(torch.sqrt(d1_fx ** 2 + 1e-8) - 1e-4) * 1.2
            + _per_sample_mean(d2_fx ** 2) * 24.0
            + _per_sample_mean(F.relu(torch.abs(d1_fx) - 0.14) ** 2) * 16.0
        )
        # Penalidade explícita de monotonicidade em faders (age também sobre curvas legadas/externas)
        fader_back_a = F.relu(curves.gain_a[:, 1:] - curves.gain_a[:, :-1])
        fader_back_b = F.relu(curves.gain_b[:, :-1] - curves.gain_b[:, 1:])
        l_fader_mono = (
            _per_sample_mean(fader_back_a + fader_back_b) * 8.0
            + _per_sample_mean(fader_back_a ** 2 + fader_back_b ** 2) * 30.0
        )
        l_smooth = (
            _per_sample_mean(d1 ** 2) * 3.0
            + _per_sample_mean(d2 ** 2) * 20.0
            + l_rev * 4.5
            + l_fx_smooth
            + l_fader_mono
        )

        # 7. Regularização de filtro por Variação Total suave por partes (não esmaga varreduras expressivas a zero!)
        df_a1 = curves.filter_a_knob[:, 1:] - curves.filter_a_knob[:, :-1]
        df_b1 = curves.filter_b_knob[:, 1:] - curves.filter_b_knob[:, :-1]
        df_a2 = df_a1[:, 1:] - df_a1[:, :-1]
        df_b2 = df_b1[:, 1:] - df_b1[:, :-1]
        tv_1 = _per_sample_mean(
            (torch.sqrt(df_a1 ** 2 + 1e-8) - 1e-4) + (torch.sqrt(df_b1 ** 2 + 1e-8) - 1e-4)
        )
        tv_2 = _per_sample_mean(df_a2 ** 2 + df_b2 ** 2)
        l_flt = tv_1 + 4.0 * tv_2

        # 8. Desmascaramento ERB cross-adaptativo moderado (Vega & Janer 2010: MC >= 0.7, SMR ~ 10 dB)
        ga2 = curves.gain_a ** 2
        gb2 = curves.gain_b ** 2
        w_focal_a = torch.sigmoid(8.0 * ((ctx.vocal_a - ctx.vocal_b) + 0.15 * (1.0 - 2.0 * u)))
        pa_mid_out = mix["p_mid_a"] + mix.get("wet_mid_a", 0.0)
        pb_mid_out = mix["p_mid_b"] + mix.get("wet_mid_b", 0.0)
        pa_high_out = mix["p_high_a"] + mix.get("wet_high_a", 0.0)
        pb_high_out = mix["p_high_b"] + mix.get("wet_high_b", 0.0)

        def _erb_band_loss(
            in_a: torch.Tensor,
            in_b: torch.Tensor,
            out_a: torch.Tensor,
            out_b: torch.Tensor,
        ) -> torch.Tensor:
            e_a = 10.0 * torch.log10(in_a + 1e-8)
            e_b = 10.0 * torch.log10(in_b + 1e-8)
            mc = torch.clamp(1.0 - torch.abs(e_a - e_b) / 60.0, 0.0, 1.0)
            both_open = torch.sigmoid(15.0 * (torch.minimum(ga2, gb2) - 0.15))
            mc_active = mc * torch.sigmoid(25.0 * (mc - 0.68)) * both_open

            smr_ab = 10.0 * torch.log10((out_a + 1e-8) / (out_b + 1e-8))
            smr_ba = -smr_ab
            smr_focal = torch.where(w_focal_a >= 0.5, smr_ab, smr_ba)

            under = F.relu(10.0 - smr_focal) / 10.0
            over = F.relu(smr_focal - 18.0) / 10.0
            target_dev = (smr_focal - 10.0) / 10.0
            pen = under ** 2 + 1.5 * (over ** 2) + 0.15 * over + 0.05 * (target_dev ** 2)
            return _per_sample_mean(mc_active * pen)

        erb_mid = _erb_band_loss(ctx.mid_a * ga2, ctx.mid_b * gb2, pa_mid_out, pb_mid_out)
        erb_high = _erb_band_loss(ctx.high_a * ga2, ctx.high_b * gb2, pa_high_out, pb_high_out)
        low_excl = _per_sample_mean(torch.minimum(mix["p_low_a"], mix["p_low_b"]) / bass_norm)
        l_erb = 0.12 * (0.60 * erb_mid + 0.40 * erb_high + 0.30 * low_excl)

        return {
            "loudness": l_loud,
            "bass_clash": l_bass,
            "vocal_clash": l_vocal,
            "spectral_masking": l_mask,
            "band_balance": l_bal,
            "smoothness": l_smooth,
            "filter_reg": l_flt,
            "tension_release": l_tension,
            "erb_unmask": l_erb,
        }

    @staticmethod
    def weighted_per_sample(terms: dict[str, torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        """Perda total por exemplo com pesos próprios de cada um: `weights` `(B, len(WEIGHT_FIELDS))` -> `(B,)`."""
        stacked = torch.stack([terms[f] for f in WEIGHT_FIELDS], dim=-1)
        return (stacked * weights).sum(dim=-1)

    def forward(
        self,
        ctx: TransitionContext,
        curves: DecodedCurves,
        mix: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        per = self.per_sample_terms(ctx, curves, mix)
        total_b = sum(float(getattr(self.w, f)) * per[f] for f in WEIGHT_FIELDS)
        total = total_b.mean()

        terms = {"total": total}
        terms.update({k: per[k].mean() for k in WEIGHT_FIELDS if k != "filter_reg"})
        return total, terms

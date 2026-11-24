"""Mixer DJ Diferenciável em PyTorch (DDSP) para otimização e aprendizado de transições.

Implementa:
- Parametrização diferenciável com condições de contorno exatas em u=0 (100% A) e u=1 (100% B);
- Resposta diferenciável de filtro bipolar DJ Color FX (LPF/HPF) sobre as 3 sub-bandas;
- Soma de potência acústica diferenciável para otimização por gradiente e treino de redes neurais.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..domain import AutomationCurves, BeatSpectralProfile, LoopSpec, tonnetz_distance


@dataclass(frozen=True)
class TransitionContext:
    """Tensores espectrais alinhados por passo temporal `T` ao longo da transição."""

    low_a: torch.Tensor          # (B, T) potência linear banda grave A
    mid_a: torch.Tensor          # (B, T) potência linear banda média A
    high_a: torch.Tensor         # (B, T) potência linear banda aguda A
    low_b: torch.Tensor          # (B, T) potência linear banda grave B
    mid_b: torch.Tensor          # (B, T) potência linear banda média B
    high_b: torch.Tensor         # (B, T) potência linear banda aguda B
    vocal_a: torch.Tensor        # (B, T) atividade/amplitude vocal A [0, 1]
    vocal_b: torch.Tensor        # (B, T) atividade/amplitude vocal B [0, 1]
    tonnetz_dist: torch.Tensor   # (B, T) distância harmônica Tonnetz [0, 1]
    seq_features: torch.Tensor   # (B, T, 48) entrada completa para TransitionPolicyNet


def _resample_1d(arr: np.ndarray, n_points: int) -> np.ndarray:
    if len(arr) == n_points:
        return arr.astype(np.float32)
    src_x = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    return np.interp(dst_x, src_x, arr.astype(np.float64)).astype(np.float32)


def _resample_2d(mat: np.ndarray, n_points: int) -> np.ndarray:
    if mat.shape[1] == n_points:
        return mat.astype(np.float32)
    out = np.empty((mat.shape[0], n_points), dtype=np.float32)
    for r in range(mat.shape[0]):
        out[r] = _resample_1d(mat[r], n_points)
    return out


def _tile_profile(seg: BeatSpectralProfile, target_beats: int) -> BeatSpectralProfile:
    """Repete ciclicamente um segmento `seg` até atingir `target_beats` batidas."""
    m = max(1, len(seg))
    idx = np.arange(max(1, target_beats)) % m
    return BeatSpectralProfile(
        rms=seg.rms[idx],
        low_db=seg.low_db[idx],
        mid_db=seg.mid_db[idx],
        high_db=seg.high_db[idx],
        peak=seg.peak[idx],
        centroid=seg.centroid[idx],
        flatness=seg.flatness[idx],
        percussive_ratio=seg.percussive_ratio[idx],
        vocal_activity=seg.vocal_activity[idx],
        chroma=seg.chroma[:, idx],
        mfcc=seg.mfcc[:, idx],
    )


def _concat_profiles(a: BeatSpectralProfile, b: BeatSpectralProfile) -> BeatSpectralProfile:
    """Concatena dois `BeatSpectralProfile` no eixo das batidas."""
    return BeatSpectralProfile(
        rms=np.concatenate([a.rms, b.rms]),
        low_db=np.concatenate([a.low_db, b.low_db]),
        mid_db=np.concatenate([a.mid_db, b.mid_db]),
        high_db=np.concatenate([a.high_db, b.high_db]),
        peak=np.concatenate([a.peak, b.peak]),
        centroid=np.concatenate([a.centroid, b.centroid]),
        flatness=np.concatenate([a.flatness, b.flatness]),
        percussive_ratio=np.concatenate([a.percussive_ratio, b.percussive_ratio]),
        vocal_activity=np.concatenate([a.vocal_activity, b.vocal_activity]),
        chroma=np.concatenate([a.chroma, b.chroma], axis=1),
        mfcc=np.concatenate([a.mfcc, b.mfcc], axis=1),
    )


def _apply_stem_mode_to_profiles(
    pa: BeatSpectralProfile,
    pb: BeatSpectralProfile,
    stem_mode: str,
) -> tuple[BeatSpectralProfile, BeatSpectralProfile]:
    """Modela os envelopes por batida de acordo com `stem_mode` antes da otimização DDSP."""
    if stem_mode == "none":
        return pa, pb

    ua = np.linspace(0.0, 1.0, max(1, len(pa)), dtype=np.float32)
    ub = np.linspace(0.0, 1.0, max(1, len(pb)), dtype=np.float32)

    if stem_mode == "vocal_duck_a":
        voc_g = np.clip(1.0 - ua / 0.40, 0.0, 1.0) ** 1.5
        mid_scale = 1.0 - 0.45 * np.clip(pa.vocal_activity, 0.0, 1.0) * (1.0 - voc_g)
        pa_out = BeatSpectralProfile(
            rms=pa.rms,
            low_db=pa.low_db,
            mid_db=(pa.mid_db + 20.0 * np.log10(np.clip(mid_scale, 0.25, 1.0))).astype(np.float32),
            high_db=pa.high_db,
            peak=pa.peak,
            centroid=pa.centroid,
            flatness=pa.flatness,
            percussive_ratio=pa.percussive_ratio,
            vocal_activity=(pa.vocal_activity * voc_g).astype(np.float32),
            chroma=pa.chroma,
            mfcc=pa.mfcc,
        )
        return pa_out, pb

    if stem_mode == "vocal_bridge_a":
        inst_g = np.clip(1.0 - ua / 0.45, 0.0, 1.0)
        voc_g = np.clip(1.0 - np.maximum(0.0, ua - 0.35) / 0.50, 0.0, 1.0)
        inst_db = 20.0 * np.log10(np.clip(inst_g, 0.06, 1.0))
        mid_mix = np.maximum(inst_g, np.clip(pa.vocal_activity, 0.0, 1.0) * voc_g)
        pa_out = BeatSpectralProfile(
            rms=(pa.rms * np.clip(mid_mix, 0.10, 1.0)).astype(np.float32),
            low_db=(pa.low_db + inst_db).astype(np.float32),
            mid_db=(pa.mid_db + 20.0 * np.log10(np.clip(mid_mix, 0.08, 1.0))).astype(np.float32),
            high_db=(pa.high_db + 0.7 * inst_db).astype(np.float32),
            peak=pa.peak,
            centroid=pa.centroid,
            flatness=pa.flatness,
            percussive_ratio=(pa.percussive_ratio * inst_g).astype(np.float32),
            vocal_activity=(pa.vocal_activity * voc_g).astype(np.float32),
            chroma=pa.chroma,
            mfcc=pa.mfcc,
        )
        return pa_out, pb

    if stem_mode == "vocal_mashup_a":
        # Espelha `_vocal_mashup_gains` do render em batidas (compasso de 4): o instrumental de A sai no 1º compasso,
        # a voz de A segue até o último e a voz de B só volta no último compasso
        bpb = 4.0
        ia = np.arange(len(pa), dtype=np.float32)
        ib = np.arange(len(pb), dtype=np.float32)
        inst_g = np.clip(1.0 - ia / bpb, 0.0, 1.0)
        voc_g = np.clip((len(pa) - ia) / bpb, 0.0, 1.0)
        voc_b_g = np.clip((ib - (len(pb) - bpb)) / bpb, 0.0, 1.0)
        inst_db = 20.0 * np.log10(np.clip(inst_g, 0.06, 1.0))
        mid_mix = np.maximum(inst_g, np.clip(pa.vocal_activity, 0.0, 1.0) * voc_g)
        mid_scale_b = 1.0 - 0.45 * np.clip(pb.vocal_activity, 0.0, 1.0) * (1.0 - voc_b_g)
        pa_out = BeatSpectralProfile(
            rms=(pa.rms * np.clip(mid_mix, 0.10, 1.0)).astype(np.float32),
            low_db=(pa.low_db + inst_db).astype(np.float32),
            mid_db=(pa.mid_db + 20.0 * np.log10(np.clip(mid_mix, 0.08, 1.0))).astype(np.float32),
            high_db=(pa.high_db + 0.7 * inst_db).astype(np.float32),
            peak=pa.peak,
            centroid=pa.centroid,
            flatness=pa.flatness,
            percussive_ratio=(pa.percussive_ratio * inst_g).astype(np.float32),
            vocal_activity=(pa.vocal_activity * voc_g).astype(np.float32),
            chroma=pa.chroma,
            mfcc=pa.mfcc,
        )
        pb_out = BeatSpectralProfile(
            rms=pb.rms,
            low_db=pb.low_db,
            mid_db=(pb.mid_db + 20.0 * np.log10(np.clip(mid_scale_b, 0.25, 1.0))).astype(np.float32),
            high_db=pb.high_db,
            peak=pb.peak,
            centroid=pb.centroid,
            flatness=pb.flatness,
            percussive_ratio=pb.percussive_ratio,
            vocal_activity=(pb.vocal_activity * voc_b_g).astype(np.float32),
            chroma=pb.chroma,
            mfcc=pb.mfcc,
        )
        return pa_out, pb_out

    if stem_mode == "drum_swap":
        swap_a = (1.0 / (1.0 + np.exp(-20.0 * (ua - 0.5)))).astype(np.float32)
        swap_b = (1.0 / (1.0 + np.exp(-20.0 * (ub - 0.5)))).astype(np.float32)
        pa_out = BeatSpectralProfile(
            rms=pa.rms,
            low_db=(pa.low_db + 20.0 * np.log10(np.clip(1.0 - 0.65 * swap_a, 0.25, 1.0))).astype(np.float32),
            mid_db=pa.mid_db,
            high_db=pa.high_db,
            peak=pa.peak,
            centroid=pa.centroid,
            flatness=pa.flatness,
            percussive_ratio=(pa.percussive_ratio * (1.0 - 0.60 * swap_a)).astype(np.float32),
            vocal_activity=pa.vocal_activity,
            chroma=pa.chroma,
            mfcc=pa.mfcc,
        )
        pb_out = BeatSpectralProfile(
            rms=pb.rms,
            low_db=(pb.low_db + 20.0 * np.log10(np.clip(0.30 + 0.70 * swap_b, 0.25, 1.0))).astype(np.float32),
            mid_db=pb.mid_db,
            high_db=pb.high_db,
            peak=pb.peak,
            centroid=pb.centroid,
            flatness=pb.flatness,
            percussive_ratio=(pb.percussive_ratio * (0.25 + 0.75 * swap_b)).astype(np.float32),
            vocal_activity=pb.vocal_activity,
            chroma=pb.chroma,
            mfcc=pb.mfcc,
        )
        return pa_out, pb_out

    return pa, pb


def build_transition_context(
    profile_a: BeatSpectralProfile,
    profile_b: BeatSpectralProfile,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    bpm_a: float = 124.0,
    bpm_b: float = 124.0,
    camelot_score: float = 0.9,
    n_points: int = 33,
    device: str | torch.device = "cpu",
    loop_a: LoopSpec | None = None,
    loop_b: LoopSpec | None = None,
    stem_mode: str = "none",
    b_scale: float = 1.0,
) -> TransitionContext:
    """Extrai tensores sincronizados na janela de transição com suporte a loops, stems e escala de faixa inteira."""
    n_a_beats = max(1, int(n_beats))
    eff_b_scale = max(0.25, float(b_scale))
    n_b_beats = max(1, int(round(n_a_beats / eff_b_scale)))

    if loop_a is not None:
        la0 = int(round(loop_a.at_beat))
        la_len = max(1, int(round(loop_a.length_beats)))
        pa = _tile_profile(profile_a.slice_beats(la0, la0 + la_len), n_a_beats)
    else:
        pa = profile_a.slice_beats(cue_out_a - n_a_beats, cue_out_a)

    if loop_b is not None:
        lb0 = int(round(loop_b.at_beat))
        lb_len = max(1, int(round(loop_b.length_beats)))
        max_teaser = max(lb_len, n_b_beats - min(4, max(1, n_b_beats // 4)))
        teaser_beats = min(int(round(loop_b.total_beats)), max_teaser, n_b_beats)
        pb_head = _tile_profile(profile_b.slice_beats(lb0, lb0 + lb_len), teaser_beats)
        if teaser_beats < n_b_beats:
            pb_tail = profile_b.slice_beats(cue_in_b + teaser_beats, cue_in_b + n_b_beats)
            pb = _concat_profiles(pb_head, pb_tail)
        else:
            pb = pb_head
    else:
        pb = profile_b.slice_beats(cue_in_b, cue_in_b + n_b_beats)

    pa, pb = _apply_stem_mode_to_profiles(pa, pb, stem_mode)

    def _band_power(db: np.ndarray) -> np.ndarray:
        amp = 10.0 ** (np.clip(db, -65.0, 0.0) / 20.0)
        return _resample_1d(amp * amp, n_points)

    la, ma, ha = _band_power(pa.low_db), _band_power(pa.mid_db), _band_power(pa.high_db)
    lb, mb, hb = _band_power(pb.low_db), _band_power(pb.mid_db), _band_power(pb.high_db)

    # Normaliza pela potência integrada de cada faixa inteira (preserva contraste entre outro calmo e drop!)
    scale_a = max(1e-7, float(profile_a.integrated_power_ref()))
    scale_b = max(1e-7, float(profile_b.integrated_power_ref()))
    la, ma, ha = la / scale_a, ma / scale_a, ha / scale_a
    lb, mb, hb = lb / scale_b, mb / scale_b, hb / scale_b

    va = _resample_1d(np.clip(pa.vocal_activity, 0.0, 1.0), n_points)
    vb = _resample_1d(np.clip(pb.vocal_activity, 0.0, 1.0), n_points)

    ca = _resample_2d(pa.chroma, n_points)
    cb = _resample_2d(pb.chroma, n_points)
    td = tonnetz_distance(ca, cb).astype(np.float32)

    # Matriz de features (T, 48) para a rede neural — usa referência da faixa inteira para preservar contraste
    rms_ref_a = float(np.percentile(profile_a.rms, 95)) if len(profile_a.rms) else 1.0
    rms_ref_b = float(np.percentile(profile_b.rms, 95)) if len(profile_b.rms) else 1.0
    peak_ref_a = float(np.percentile(profile_a.peak, 95)) if len(profile_a.peak) else 1.0
    peak_ref_b = float(np.percentile(profile_b.peak, 95)) if len(profile_b.peak) else 1.0
    fa = _resample_2d(pa.to_feature_matrix(rms_ref=rms_ref_a, peak_ref=peak_ref_a).T, n_points).T  # (T, 21)
    fb = _resample_2d(pb.to_feature_matrix(rms_ref=rms_ref_b, peak_ref=peak_ref_b).T, n_points).T  # (T, 21)

    bpm_ratio = float(np.clip((bpm_b * eff_b_scale) / max(1.0, bpm_a) - 1.0, -0.5, 0.5))
    cross = np.stack([
        td,
        np.sqrt(np.clip(la * lb, 0.0, 10.0)),
        np.sqrt(np.clip(ma * mb, 0.0, 10.0)),
        va * vb,
        np.full(n_points, bpm_ratio, dtype=np.float32),
        np.full(n_points, float(camelot_score), dtype=np.float32),
    ], axis=1)  # (T, 6)

    seq = np.concatenate([fa, fb, cross], axis=1).astype(np.float32)  # (T, 48)

    def _t(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x).unsqueeze(0).to(device=device, dtype=torch.float32)

    return TransitionContext(
        low_a=_t(la), mid_a=_t(ma), high_a=_t(ha),
        low_b=_t(lb), mid_b=_t(mb), high_b=_t(hb),
        vocal_a=_t(va), vocal_b=_t(vb),
        tonnetz_dist=_t(td),
        seq_features=_t(seq),
    )


def _filter_band_response(knob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resposta diferenciável em amplitude do DJ Color Filter (`knob` ∈ [-1, +1]) nas 3 bandas.

    Aproxima a atenuação de um filtro SVF de 12 dB/oitava centrado nas frequências
    representativas das 3 bandas (Low=90 Hz, Mid=800 Hz, High=6000 Hz):
    - `knob < 0` (LPF): f_c = 20000 * (90/20000)^(-knob)
    - `knob > 0` (HPF): f_c = 20 * (9500/20)^(knob)
    """
    lp_amt = torch.clamp(-knob, min=0.0, max=1.0)
    hp_amt = torch.clamp(knob, min=0.0, max=1.0)

    log_fc_lp = np.log(20000.0) + lp_amt * np.log(90.0 / 20000.0)
    log_fc_hp = np.log(20.0) + hp_amt * np.log(9500.0 / 20.0)

    # Transição suave de 2ª ordem em log-frequência (sharpness ≈ 2.2 em escala natural-log ≈ 12 dB/oitava)
    slope = 2.2
    wet_lp = torch.clamp(lp_amt / 0.05, 0.0, 1.0)
    wet_hp = torch.clamp(hp_amt / 0.05, 0.0, 1.0)

    def _resp(band_hz: float) -> torch.Tensor:
        log_f = float(np.log(band_hz))
        h_lp = torch.sigmoid(slope * (log_fc_lp - log_f))
        h_hp = torch.sigmoid(slope * (log_f - log_fc_hp))
        g_lp = 1.0 - wet_lp * (1.0 - h_lp)
        g_hp = 1.0 - wet_hp * (1.0 - h_hp)
        return g_lp * g_hp

    return _resp(90.0), _resp(800.0), _resp(6000.0)


@dataclass
class DecodedCurves:
    """Curvas decodificadas diferenciáveis com forma `(B, T)`."""

    gain_a: torch.Tensor
    gain_b: torch.Tensor
    eq_a_low: torch.Tensor
    eq_a_mid: torch.Tensor
    eq_a_high: torch.Tensor
    eq_b_low: torch.Tensor
    eq_b_mid: torch.Tensor
    eq_b_high: torch.Tensor
    filter_a_knob: torch.Tensor
    filter_b_knob: torch.Tensor
    fx_a_wet: torch.Tensor
    fx_b_wet: torch.Tensor

    def to_automation_curves(self, batch_idx: int = 0) -> AutomationCurves:
        t = self.gain_a.shape[1]
        u = tuple(float(x) for x in np.linspace(0.0, 1.0, t))

        def _row(ten: torch.Tensor) -> tuple[float, ...]:
            arr = ten[batch_idx].detach().cpu().numpy()
            return tuple(float(v) for v in arr)

        return AutomationCurves(
            u=u,
            gain_a=_row(self.gain_a),
            gain_b=_row(self.gain_b),
            eq_a_low=_row(self.eq_a_low),
            eq_a_mid=_row(self.eq_a_mid),
            eq_a_high=_row(self.eq_a_high),
            eq_b_low=_row(self.eq_b_low),
            eq_b_mid=_row(self.eq_b_mid),
            eq_b_high=_row(self.eq_b_high),
            filter_a_knob=_row(self.filter_a_knob),
            filter_b_knob=_row(self.filter_b_knob),
            fx_a_wet=_row(self.fx_a_wet),
            fx_b_wet=_row(self.fx_b_wet),
        )


def decode_mixer_params(raw: torch.Tensor, allow_filter: bool = True) -> DecodedCurves:
    """Decodifica tensor irrestrito `(B, T, 12)` em curvas fisicamente válidas com contorno exato.

    Contornos impostos analiticamente:
    - Em u=0: gain_a=1, eq_a=1, filter_a=0, fx_a=0; gain_b=0
    - Em u=1: gain_a=0; gain_b=1, eq_b=1, filter_b=0, fx_b=0
    """
    _, t, _ = raw.shape
    u = torch.linspace(0.0, 1.0, t, device=raw.device, dtype=raw.dtype).unsqueeze(0)  # (1, T)
    # Janelas suaves de contorno (exatamente 0 nos extremos que precisam ser fixados)
    env_a = torch.cos(0.5 * np.pi * u) ** 2       # 1 em u=0, 0 em u=1
    env_b = torch.sin(0.5 * np.pi * u) ** 2       # 0 em u=0, 1 em u=1
    interior = torch.sin(np.pi * u)               # 0 em u=0 e u=1, 1 no meio

    # Faders: interpolam livremente no interior mas respeitam 1->0 (A) e 0->1 (B)
    sig_ga = torch.sigmoid(raw[..., 0])
    sig_gb = torch.sigmoid(raw[..., 1])
    gain_a = env_a + interior * (sig_ga - env_a)
    gain_b = env_b + interior * (sig_gb - env_b)

    # EQ 3 bandas em [0.0, 1.15]: A parte de 1.0 em u=0; B termina em 1.0 em u=1
    def _eq_a(ch: int) -> torch.Tensor:
        val = 1.15 * torch.sigmoid(raw[..., ch])
        # Garante EQ=1.0 em u=0
        return 1.0 * (1.0 - torch.clamp(u / 0.12, 0.0, 1.0)) + val * torch.clamp(u / 0.12, 0.0, 1.0)

    def _eq_b(ch: int) -> torch.Tensor:
        val = 1.15 * torch.sigmoid(raw[..., ch])
        # Garante EQ=1.0 em u=1
        tail = torch.clamp((1.0 - u) / 0.12, 0.0, 1.0)
        return 1.0 * (1.0 - tail) + val * tail

    eq_a_low = _eq_a(2)
    eq_a_mid = _eq_a(3)
    eq_a_high = _eq_a(4)
    eq_b_low = _eq_b(5)
    eq_b_mid = _eq_b(6)
    eq_b_high = _eq_b(7)

    if allow_filter:
        # Filter knob limitado em [-0.85, +0.85] e zerado no lado aberto da respectiva faixa
        fade_in_a = torch.clamp(u / 0.15, 0.0, 1.0)
        fade_out_b = torch.clamp((1.0 - u) / 0.15, 0.0, 1.0)
        filter_a_knob = 0.85 * torch.tanh(raw[..., 8]) * fade_in_a
        filter_b_knob = 0.85 * torch.tanh(raw[..., 9]) * fade_out_b
    else:
        filter_a_knob = torch.zeros_like(gain_a)
        filter_b_knob = torch.zeros_like(gain_b)

    fx_a_wet = 0.85 * torch.sigmoid(raw[..., 10]) * torch.clamp(u / 0.25, 0.0, 1.0)
    fx_b_wet = 0.85 * torch.sigmoid(raw[..., 11]) * torch.clamp((1.0 - u) / 0.25, 0.0, 1.0)

    return DecodedCurves(
        gain_a=gain_a, gain_b=gain_b,
        eq_a_low=eq_a_low, eq_a_mid=eq_a_mid, eq_a_high=eq_a_high,
        eq_b_low=eq_b_low, eq_b_mid=eq_b_mid, eq_b_high=eq_b_high,
        filter_a_knob=filter_a_knob, filter_b_knob=filter_b_knob,
        fx_a_wet=fx_a_wet, fx_b_wet=fx_b_wet,
    )


def _causal_tail_smooth(sig: torch.Tensor, tau: float = 1.6, taps: int = 5) -> torch.Tensor:
    """Suaviza energia wet causalmente para a frente no tempo simulando persistência de cauda echo/reverb."""
    t_len = sig.shape[1]
    k_len = min(t_len, taps)
    if k_len <= 1:
        return sig
    idx = torch.arange(k_len - 1, -1, -1, device=sig.device, dtype=sig.dtype)
    kern = torch.exp(-idx / tau)
    kern = (kern / kern.sum()).view(1, 1, k_len)
    padded = F.pad(sig.unsqueeze(1), (k_len - 1, 0))
    return F.conv1d(padded, kern).squeeze(1)


class DifferentiableDJMixer(nn.Module):
    """Simulador diferenciável de mixer DJ de 3 bandas + filtro Color FX + envio wet pós-fader MID+HI."""

    def forward(self, ctx: TransitionContext, curves: DecodedCurves) -> dict[str, torch.Tensor]:
        fl_a, fm_a, fh_a = _filter_band_response(curves.filter_a_knob)
        fl_b, fm_b, fh_b = _filter_band_response(curves.filter_b_knob)

        # Ganhos efetivos em potência = (gain * eq * filter)^2
        ga2 = curves.gain_a ** 2
        gb2 = curves.gain_b ** 2

        p_low_a = ctx.low_a * ga2 * (curves.eq_a_low * fl_a) ** 2
        p_mid_a = ctx.mid_a * ga2 * (curves.eq_a_mid * fm_a) ** 2
        p_high_a = ctx.high_a * ga2 * (curves.eq_a_high * fh_a) ** 2

        p_low_b = ctx.low_b * gb2 * (curves.eq_b_low * fl_b) ** 2
        p_mid_b = ctx.mid_b * gb2 * (curves.eq_b_mid * fm_b) ** 2
        p_high_b = ctx.high_b * gb2 * (curves.eq_b_high * fh_b) ** 2

        # Envio wet pós-fader em MID+HI apenas (zero sub-grave < 200 Hz, com persistência causal de cauda)
        wet_scale = 0.45
        wet_mid_a = _causal_tail_smooth(wet_scale * ctx.mid_a * (curves.eq_a_mid * fm_a * curves.fx_a_wet) ** 2)
        wet_high_a = _causal_tail_smooth(wet_scale * ctx.high_a * (curves.eq_a_high * fh_a * curves.fx_a_wet) ** 2)
        wet_mid_b = _causal_tail_smooth(wet_scale * ctx.mid_b * (curves.eq_b_mid * fm_b * curves.fx_b_wet) ** 2)
        wet_high_b = _causal_tail_smooth(wet_scale * ctx.high_b * (curves.eq_b_high * fh_b * curves.fx_b_wet) ** 2)

        # Presença vocal efetiva (vocais vivem na banda média + influência do filtro/fader)
        p_voc_a = (ctx.vocal_a ** 2) * ga2 * (curves.eq_a_mid * fm_a) ** 2
        p_voc_b = (ctx.vocal_b ** 2) * gb2 * (curves.eq_b_mid * fm_b) ** 2

        # Potência total por banda no mix (sinais independentes somam em potência)
        mix_low = p_low_a + p_low_b
        mix_mid = p_mid_a + p_mid_b + wet_mid_a + wet_mid_b
        mix_high = p_high_a + p_high_b + wet_high_a + wet_high_b

        # Coeficientes K-weighted ITU-R BS.1770-5 (Ward 2017: banda única K-weighted para macro faders)
        mix_loud = 0.72 * mix_low + 1.00 * mix_mid + 1.38 * mix_high
        ref_a_loud = 0.72 * ctx.low_a + 1.00 * ctx.mid_a + 1.38 * ctx.high_a
        ref_b_loud = 0.72 * ctx.low_b + 1.00 * ctx.mid_b + 1.38 * ctx.high_b

        return {
            "p_low_a": p_low_a, "p_mid_a": p_mid_a, "p_high_a": p_high_a,
            "p_low_b": p_low_b, "p_mid_b": p_mid_b, "p_high_b": p_high_b,
            "wet_mid_a": wet_mid_a, "wet_high_a": wet_high_a,
            "wet_mid_b": wet_mid_b, "wet_high_b": wet_high_b,
            "p_voc_a": p_voc_a, "p_voc_b": p_voc_b,
            "mix_low": mix_low, "mix_mid": mix_mid, "mix_high": mix_high,
            "mix_loud": mix_loud,
            "ref_a_loud": ref_a_loud,
            "ref_b_loud": ref_b_loud,
        }

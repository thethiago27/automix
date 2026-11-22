"""Auditor determinístico de qualidade de MixPlan (espectral, harmônico, estrutural e áudio DSP real).

Funciona 100% localmente sem chamar LLM — alimenta tanto o agente revisor quanto a CLI (`--audit-only`)
e o painel de diagnóstico instantâneo na GUI.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..analysis import load_audio
from ..domain import (
    AutomationCurves,
    BeatGrid,
    MixPlan,
    MusicalKey,
    TempoRamp,
    TrackAnalysis,
    TrackEntry,
    harmonic_compatibility,
)
from ..dsp import design_lr4_3band, measure_lufs, measure_true_peak_db, normalize_loudness, split_3band
from ..io import load_analysis
from ..ml import build_transition_context, evaluate_curves
from ..planner.sequencer import bpm_compatibility, effective_bpm_ratio, target_energy_curve
from ..render import (
    TimelinePart,
    analyze_or_load,
    assemble_timeline,
    prepare_deck,
    render_solo_part,
    render_transition,
)
from .models import AudioTransitionAudit, AuditIssue, MixAudit, TrackAudit, TransitionAudit


def _resolve_path(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p.resolve()
    return (base_dir / p).resolve()


def _lookup_analysis(
    entry: TrackEntry,
    analyses: dict[str, TrackAnalysis] | None,
    base_dir: Path | None = None,
) -> TrackAnalysis | None:
    if not analyses:
        return None
    if entry.id in analyses:
        return analyses[entry.id]
    if entry.file in analyses:
        return analyses[entry.file]
    resolved = str(_resolve_path(entry.file, base_dir))
    if resolved in analyses:
        return analyses[resolved]
    for val in analyses.values():
        if Path(val.file).resolve() == Path(resolved):
            return val
    return None


def load_plan_analyses(
    plan: MixPlan,
    base_dir: Path | None = None,
    *,
    prefer_neural_beats: bool = False,
    use_stems: bool = False,
) -> dict[str, TrackAnalysis]:
    """Carrega (ou calcula com cache `.analysis.json`) a `TrackAnalysis` de todas as faixas do plano."""
    out: dict[str, TrackAnalysis] = {}
    for entry in plan.tracks:
        ana: TrackAnalysis | None = None
        if entry.analysis:
            ap = _resolve_path(entry.analysis, base_dir)
            if ap.exists():
                ana = load_analysis(ap)
        if ana is None:
            audio_path = _resolve_path(entry.file, base_dir)
            sidecar = audio_path.with_suffix(".analysis.json")
            if sidecar.exists():
                ana = load_analysis(sidecar)
            elif audio_path.exists():
                ana, _ = analyze_or_load(
                    audio_path,
                    cache_json=True,
                    prefer_neural_beats=prefer_neural_beats,
                    use_stems=use_stems,
                )
        if ana is not None:
            out[entry.id] = ana
    return out


def _section_at_beat(ana: TrackAnalysis | None, beat: int) -> str:
    if ana is None or not ana.sections:
        return "unknown"
    b = max(0, beat)
    for s in ana.sections:
        if s.start_beat <= b < s.end_beat:
            return s.label
    if b >= ana.sections[-1].end_beat:
        return ana.sections[-1].label
    return ana.sections[0].label


def _sections_with_stats(ana: TrackAnalysis) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    n = len(ana.profile)
    for s in ana.sections:
        i0 = max(0, min(n - 1, s.start_beat))
        i1 = max(i0 + 1, min(n, s.end_beat))
        voc = float(np.mean(ana.profile.vocal_activity[i0:i1]))
        perc = float(np.mean(ana.profile.percussive_ratio[i0:i1]))
        items.append({
            "label": s.label,
            "start_beat": s.start_beat,
            "end_beat": s.end_beat,
            "beats": s.beats,
            "energy": round(float(s.energy), 3),
            "vocal_mean": round(voc, 3),
            "percussive_mean": round(perc, 3),
        })
    return items


def audit_mix_plan(
    plan: MixPlan,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
) -> MixAudit:
    """Executa auditoria determinística completa do MixPlan, retornando pontuação 0..100 e issues."""
    issues: list[AuditIssue] = []
    track_audits: list[TrackAudit] = []
    transition_audits: list[TransitionAudit] = []

    n_tracks = len(plan.tracks)
    resolved_analyses: list[TrackAnalysis | None] = [
        _lookup_analysis(entry, analyses, base_dir=base_dir) for entry in plan.tracks
    ]

    # 1. Auditoria por faixa
    energies: list[float] = []
    total_playable_sec = 0.0
    for idx, entry in enumerate(plan.tracks):
        ana = resolved_analyses[idx]
        tr_in_beats = plan.transitions[idx - 1].beats if idx > 0 else 0
        tr_out_beats = plan.transitions[idx].beats if idx < n_tracks - 1 else 0

        solo_start = entry.cue_in + tr_in_beats
        solo_end = entry.cue_out - tr_out_beats
        skipped_beats = sum(c.skipped_beats for c in entry.cuts)
        loop_extra_beats = sum(lp.extra_beats for lp in entry.loops)
        solo_beats = max(0, int(round((solo_end - solo_start) - skipped_beats + loop_extra_beats)))
        playable_beats = max(0, int(round(entry.effective_beats)))

        if ana is not None:
            grid = ana.grid
            total_beats = len(grid)
            bpb = grid.beats_per_bar
            phase = grid.downbeat_phase
            base_sec = max(0.0, grid.time(entry.cue_out) - grid.time(entry.cue_in))
            cut_sec = sum(max(0.0, grid.time(c.end_beat) - grid.time(c.start_beat)) for c in entry.cuts)
            loop_sec = sum(lp.extra_beats * grid.period for lp in entry.loops)
            playable_sec = max(0.0, base_sec - cut_sec + loop_sec)
            mean_e = float(ana.mean_energy)
            voc_d = float(ana.vocal_density)
            drop = ana.drop
            risers = [list(r) for r in ana.risers]
            sections = _sections_with_stats(ana)
            c_in_cands = list(ana.cue_in_candidates[:6])
            c_out_cands = list(ana.cue_out_candidates[:6])
            loop_cands = [lc.to_dict() for lc in ana.loop_candidates[:6]]
            highlights = [hl.to_dict() for hl in ana.highlights[:4]]
        else:
            total_beats = max(entry.cue_out + 4, 32)
            bpb = 4
            phase = 0
            playable_sec = playable_beats * (60.0 / max(1.0, entry.bpm))
            mean_e = 0.65
            voc_d = 0.0
            drop = None
            risers = []
            sections = []
            c_in_cands = []
            c_out_cands = []
            loop_cands = []
            highlights = []

        total_playable_sec += playable_sec
        energies.append(mean_e)

        key_obj = MusicalKey.parse(entry.key)
        eff_key = key_obj.transpose(entry.pitch_shift_semitones)

        cue_in_aligned = ((entry.cue_in - phase) % bpb) == 0
        cue_out_aligned = ((entry.cue_out - phase) % bpb) == 0 or (ana is not None and entry.cue_out >= total_beats - 2)
        cue_in_sec = _section_at_beat(ana, entry.cue_in)
        cue_out_sec = _section_at_beat(ana, max(0, entry.cue_out - 1))

        # Checa FX solo e loops solo dentro da zona solo
        fx_ok = True
        for fx in entry.fx:
            fx_end = fx.at_beat + fx.duration_beats
            if fx.at_beat < solo_start - 0.5 or fx_end > solo_end + 0.5:
                fx_ok = False
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="FX_OUT_OF_BOUNDS",
                    message=(
                        f"FX solo '{fx.kind}' em {entry.id} [{fx.at_beat:.1f}..{fx_end:.1f}] "
                        f"invade zona de transição (solo útil: [{solo_start}..{solo_end}])."
                    ),
                    suggestion="Reposicione ou remova o FX solo para ficar estritamente dentro da zona solo.",
                ))
        for lp in entry.loops:
            lp_end = lp.at_beat + lp.length_beats
            if lp.at_beat < solo_start - 0.5 or lp_end > solo_end + 0.5:
                fx_ok = False
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="LOOP_OUT_OF_BOUNDS",
                    message=(
                        f"Loop solo em {entry.id} [{lp.at_beat:.1f}..{lp_end:.1f}] "
                        f"invade zona de transição (solo útil: [{solo_start}..{solo_end}])."
                    ),
                    suggestion="Mova o loop para dentro da zona solo ou use loop_a/loop_b na transição.",
                ))

        if not cue_in_aligned and idx > 0:
            issues.append(AuditIssue(
                severity="warning",
                target=f"track:{entry.id}",
                code="CUE_IN_NOT_BAR_ALIGNED",
                message=(
                    f"cue_in={entry.cue_in} em {entry.id} não está alinhado ao tempo 1 do compasso "
                    f"(fase={phase}, {bpb}/4)."
                ),
                suggestion=f"Alinhe cue_in ao downbeat mais próximo (múltiplo de {bpb} + {phase}).",
            ))

        if not cue_out_aligned and idx < n_tracks - 1:
            issues.append(AuditIssue(
                severity="warning",
                target=f"track:{entry.id}",
                code="CUE_OUT_NOT_BAR_ALIGNED",
                message=(
                    f"cue_out={entry.cue_out} em {entry.id} não está alinhado ao compasso "
                    f"(fase={phase}, {bpb}/4)."
                ),
                suggestion="Alinhe cue_out ao fim de compasso/frase mais próximo.",
            ))

        if solo_beats < 12 and total_beats >= 36:
            issues.append(AuditIssue(
                severity="warning" if solo_beats >= 4 else "critical",
                target=f"track:{entry.id}",
                code="SOLO_TOO_SHORT",
                message=(
                    f"Faixa {entry.id} tem apenas {solo_beats} batidas de trecho solo "
                    f"(cue_in={entry.cue_in}, cue_out={entry.cue_out})."
                ),
                suggestion="Amplie o intervalo útil (cue_in/cue_out) ou encurte transições adjacentes.",
            ))

        if abs(entry.pitch_shift_semitones) > 1:
            issues.append(AuditIssue(
                severity="warning",
                target=f"track:{entry.id}",
                code="PITCH_SHIFT_EXCESSIVE",
                message=(
                    f"Pitch-shift de {entry.pitch_shift_semitones:+d} semitons em {entry.id} "
                    "pode introduzir artefatos audíveis de timbre/formantes."
                ),
                suggestion="Mantenha pitch_shift_semitones em -1, 0 ou +1.",
            ))

        track_audits.append(TrackAudit(
            index=idx,
            id=entry.id,
            name=Path(entry.file).stem,
            bpm=round(float(entry.bpm), 2),
            key=entry.key,
            effective_key=eff_key.camelot,
            pitch_shift_semitones=int(entry.pitch_shift_semitones),
            gain_db=round(float(entry.gain_db), 2),
            lufs=round(float(entry.lufs), 2),
            mean_energy=round(mean_e, 3),
            vocal_density=round(voc_d, 3),
            cue_in=int(entry.cue_in),
            cue_out=int(entry.cue_out),
            total_beats=int(total_beats),
            beats_per_bar=int(bpb),
            downbeat_phase=int(phase),
            cue_in_bar_aligned=cue_in_aligned,
            cue_out_bar_aligned=cue_out_aligned,
            cue_in_section=cue_in_sec,
            cue_out_section=cue_out_sec,
            solo_start_beat=int(solo_start),
            solo_end_beat=int(solo_end),
            solo_beats=int(solo_beats),
            playable_beats=int(playable_beats),
            playable_seconds=round(playable_sec, 2),
            drop=drop,
            risers=risers,
            sections=sections,
            cue_in_candidates=c_in_cands,
            cue_out_candidates=c_out_cands,
            loop_candidates=loop_cands,
            highlights=highlights,
            solo_fx=[fx.to_dict() for fx in entry.fx],
            solo_loops=[lp.to_dict() for lp in entry.loops],
            cuts=[c.to_dict() for c in entry.cuts],
            fx_in_solo_bounds=fx_ok,
        ))

    # 2. Auditoria por transição
    harm_scores: list[float] = []
    bpm_scores: list[float] = []
    tr_scores: list[float] = []
    total_tr_sec = 0.0

    for idx, tr in enumerate(plan.transitions):
        ea = plan.tracks[idx]
        eb = plan.tracks[idx + 1]
        ana_a = resolved_analyses[idx]
        ana_b = resolved_analyses[idx + 1]

        ka = MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones)
        kb = MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones)
        hm_cur = harmonic_compatibility(ka, kb, allow_pitch_shift=False)
        hm_opt = harmonic_compatibility(ka, MusicalKey.parse(eb.key), allow_pitch_shift=True)

        bpm_ratio = effective_bpm_ratio(ea.bpm, eb.bpm)
        bpm_diff_pct = (math.exp(bpm_ratio) - 1.0) * 100.0
        bpm_compat = bpm_compatibility(ea.bpm, eb.bpm)

        ramp = TempoRamp(bpm_start=ea.bpm, bpm_end=eb.bpm, beats=float(tr.beats), curve=tr.tempo_ramp)
        tr_dur = float(ramp.duration)
        total_tr_sec += tr_dur

        curves = tr.curves or AutomationCurves.equal_power(33)
        has_curves = tr.curves is not None

        # Calcula simultaneidade máxima de grave nas curvas (eq_a_low * gain_a * eq_b_low * gain_b)
        ga = np.asarray(curves.gain_a, dtype=np.float64)
        gb = np.asarray(curves.gain_b, dtype=np.float64)
        el_a = np.asarray(curves.eq_a_low, dtype=np.float64)
        el_b = np.asarray(curves.eq_b_low, dtype=np.float64)
        max_sim_bass = float(np.max((ga * el_a) * (gb * el_b)))

        # Avaliação DDSP real nos espectros das faixas se análises estiverem carregadas
        if ana_a is not None and ana_b is not None:
            ctx = build_transition_context(
                ana_a.profile,
                ana_b.profile,
                cue_out_a=ea.cue_out,
                cue_in_b=eb.cue_in,
                n_beats=tr.beats,
                bpm_a=ea.bpm,
                bpm_b=eb.bpm,
                camelot_score=hm_cur.score,
                n_points=len(curves.u),
            )
            terms = evaluate_curves(ctx, curves, style=tr.style)
            base_terms = evaluate_curves(ctx, AutomationCurves.equal_power(len(curves.u)), style=tr.style)
            base_tot = max(1e-6, float(base_terms["total"]))
            ddsp_loss = float(terms["total"])
            ddsp_imp = (base_tot - ddsp_loss) / base_tot * 100.0
            ddsp_loud = float(terms.get("loudness", 0.0))
            ddsp_bass = float(terms.get("bass_clash", 0.0))
            ddsp_voc = float(terms.get("vocal_clash", 0.0))
            ddsp_mask = float(terms.get("spectral_masking", 0.0))
            ddsp_bal = float(terms.get("band_balance", 0.0))
            ddsp_smooth = float(terms.get("smoothness", 0.0))

            voc_a_mean = float(torch.mean(ctx.vocal_a).item())
            voc_b_mean = float(torch.mean(ctx.vocal_b).item())
            voc_overlap = float(torch.mean(ctx.vocal_a * ctx.vocal_b).item())
            harm_clash = float(torch.mean(ctx.tonnetz_dist).item())

            ea_en = ana_a.profile.energy_normalized()
            eb_en = ana_b.profile.energy_normalized()
            w_a0 = max(0, ea.cue_out - tr.beats)
            w_b1 = min(len(eb_en), eb.cue_in + tr.beats)
            e_a = float(np.mean(ea_en[w_a0 : max(w_a0 + 1, ea.cue_out)]))
            e_b = float(np.mean(eb_en[eb.cue_in : max(eb.cue_in + 1, w_b1)]))
            energy_jump = e_b - e_a
        else:
            ddsp_loss = float(tr.metrics.get("ddsp_loss", 0.5))
            base_tot = ddsp_loss / max(0.05, 1.0 - float(tr.metrics.get("ddsp_improvement_pct", 0.0)) / 100.0)
            ddsp_imp = float(tr.metrics.get("ddsp_improvement_pct", 0.0))
            ddsp_loud = float(tr.metrics.get("ddsp_loudness", 0.05))
            ddsp_bass = float(tr.metrics.get("ddsp_bass_clash", 0.05))
            ddsp_voc = float(tr.metrics.get("ddsp_vocal_clash", 0.02))
            ddsp_mask = 0.08
            ddsp_bal = 0.08
            ddsp_smooth = 0.02
            voc_a_mean = 0.0
            voc_b_mean = 0.0
            voc_overlap = float(tr.metrics.get("vocal_overlap", 0.0))
            harm_clash = float(tr.metrics.get("harmonic_clash", 0.25))
            energy_jump = 0.0

        # Checagem de bounds de fx_out / fx_in
        fx_bounds_ok = True
        for label, fx in (("fx_out", tr.fx_out), ("fx_in", tr.fx_in)):
            if fx is not None:
                if fx.at_beat < -0.01 or fx.at_beat + fx.duration_beats > tr.beats + 0.01:
                    fx_bounds_ok = False
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"transition:{idx}",
                        code="FX_OUT_OF_BOUNDS",
                        message=(
                            f"{label} ('{fx.kind}') na transição #{idx} "
                            f"[{fx.at_beat:.1f}..{fx.at_beat + fx.duration_beats:.1f}] "
                            f"excede a duração de {tr.beats} batidas."
                        ),
                        suggestion="Ajuste at_beat e duration_beats para caber dentro de [0, beats].",
                    ))

        # Regras objetivas de engenharia DJ
        target_tag = f"transition:{idx}"

        if not has_curves:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="MISSING_DDSP_CURVES",
                message=(
                    f"Transição #{idx} ({ea.id}->{eb.id}) não possui curvas DDSP otimizadas "
                    "(usando equal-power bruto)."
                ),
                suggestion="Execute update_transition(..., reoptimize_ddsp=True) para otimizar as curvas.",
            ))

        if ddsp_bass > 0.14 or max_sim_bass > 0.36:
            issues.append(AuditIssue(
                severity="critical" if ddsp_bass > 0.18 else "warning",
                target=target_tag,
                code="BASS_CLASH_HIGH",
                message=(
                    f"Choque de grave elevado na transição #{idx} ({ea.id}->{eb.id}): "
                    f"ddsp_bass_clash={ddsp_bass:.4f}, pico simultâneo low={max_sim_bass:.2f}."
                ),
                suggestion="Use estilo 'bass_swap' ou re-otimize DDSP com mais passos para troca limpa de sub-grave.",
            ))
        elif ddsp_bass > 0.085:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="BASS_CLASH_MODERATE",
                message=f"Sobreposição de grave moderada na transição #{idx} (ddsp_bass_clash={ddsp_bass:.4f}).",
                suggestion="Refinar com estilo 'bass_swap' ou re-otimização DDSP.",
            ))

        has_vocal_stems = tr.use_stems and tr.stem_mode in ("vocal_duck_a", "vocal_bridge_a")
        # Um Loop-Out instrumental em Deck A evita choque vocal na saída de A!
        has_clean_loop_a = False
        if tr.loop_a is not None and ana_a is not None:
            la0 = max(0, int(round(tr.loop_a.at_beat)))
            la1 = min(len(ana_a.profile), max(la0 + 1, int(round(tr.loop_a.at_beat + tr.loop_a.length_beats))))
            if float(np.mean(ana_a.profile.vocal_activity[la0:la1])) < 0.25:
                has_clean_loop_a = True
        vocal_mitigation = 0.30 if has_vocal_stems else (0.42 if has_clean_loop_a else 1.0)
        effective_vocal_risk = voc_overlap * vocal_mitigation
        if (effective_vocal_risk > 0.18 or ddsp_voc > 0.10) and not has_vocal_stems and not has_clean_loop_a:
            issues.append(AuditIssue(
                severity="critical" if effective_vocal_risk > 0.30 else "warning",
                target=target_tag,
                code="VOCAL_CLASH_HIGH",
                message=(
                    f"Choque vocal na transição #{idx} ({ea.id}->{eb.id}): "
                    f"vocal_overlap={voc_overlap:.2f} (A={voc_a_mean:.2f}, B={voc_b_mean:.2f}) sem stems ou Loop-Out."
                ),
                suggestion=(
                    "Ative use_stems=True com stem_mode='vocal_duck_a'/'vocal_bridge_a', "
                    "use estilo 'loop_out_blend' com loop_a instrumental, ou mova cue_out/cue_in."
                ),
            ))

        if hm_cur.score < 0.60:
            blend_long = tr.style in ("eq_blend", "bass_swap") and tr.beats >= 16
            sev = "critical" if (hm_cur.score < 0.45 and blend_long) else "warning"
            pitch_hint = (
                f" Pitch-shift de {hm_opt.pitch_shift:+d}st em {eb.id} eleva compatibilidade para {hm_opt.score:.2f}."
                if hm_opt.pitch_shift != eb.pitch_shift_semitones and hm_opt.score > hm_cur.score + 0.08
                else ""
            )
            issues.append(AuditIssue(
                severity=sev,
                target=target_tag,
                code="HARMONIC_CLASH",
                message=(
                    f"Tensão harmônica na transição #{idx} ({ka.camelot}->{kb.camelot}, "
                    f"{hm_cur.relation}, compat={hm_cur.score:.2f}, tonnetz={harm_clash:.2f}) "
                    f"com estilo '{tr.style}' de {tr.beats} batidas."
                ),
                suggestion=(
                    "Encurte para 8 batidas e use 'echo_out', 'filter_sweep', 'drop_swap', "
                    "'vinyl_brake_cut', 'backspin_cut' ou 'riser_drop_swap', "
                    f"ou considere reordenar o setlist.{pitch_hint}"
                ),
            ))

        if bpm_diff_pct > 0.8 and tr.tempo_ramp == "constant":
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="TEMPO_RAMP_MISMATCH",
                message=(
                    f"Transição #{idx} usa tempo_ramp='constant' mas BPM varia {bpm_diff_pct:.1f}% "
                    f"({ea.bpm:.1f}->{eb.bpm:.1f} BPM)."
                ),
                suggestion="Troque tempo_ramp para 's_curve' (>=12 batidas) ou 'linear' (<12 batidas).",
            ))

        if bpm_diff_pct > 8.0 and tr.beats >= 16:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="BPM_JUMP_LARGE",
                message=(
                    f"Grande salto de BPM ({ea.bpm:.1f}->{eb.bpm:.1f}, {bpm_diff_pct:.1f}%) "
                    f"espalhado em transição longa ({tr.beats} batidas)."
                ),
                suggestion=(
                    "Reduza duração para 8 batidas com 'echo_out', 'vinyl_brake_cut', 'filter_sweep', "
                    "'backspin_cut', 'drop_swap' ou 'riser_drop_swap', ou reordene o set."
                ),
            ))

        if ddsp_imp < 5.0 and has_curves:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="DDSP_UNDERPERFORMING",
                message=(
                    f"Curvas DDSP na transição #{idx} entregam apenas {ddsp_imp:+.1f}% vs equal-power "
                    f"(loss={ddsp_loss:.3f}, loudness_err={ddsp_loud:.3f})."
                ),
                suggestion="Troque estilo ou re-otimize DDSP com mais passos (ex.: 160-200).",
            ))
        elif ddsp_loud > 0.16:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="LOUDNESS_CONTINUITY_DIP",
                message=(
                    f"Descontinuidade de volume/energia estimada na transição #{idx} "
                    f"(ddsp_loudness={ddsp_loud:.3f})."
                ),
                suggestion="Re-otimize DDSP ou ajuste estilo/cues para manter pressão sonora constante na pista.",
            ))

        style_fx_mismatch = False
        if tr.style == "echo_out" and (tr.fx_out is None or tr.fx_out.kind not in ("echo_out", "spiral_echo")):
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=f"Transição #{idx} tem estilo 'echo_out', mas não tem fx_out 'echo_out'/'spiral_echo'.",
                suggestion="Adicione fx_out='echo_out' ou 'spiral_echo' nos últimos compassos da transição.",
            ))
        elif tr.style == "vinyl_brake_cut" and (tr.fx_out is None or tr.fx_out.kind != "vinyl_brake"):
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=f"Transição #{idx} tem estilo 'vinyl_brake_cut', mas não tem fx_out 'vinyl_brake'.",
                suggestion="Adicione fx_out='vinyl_brake' ou mude o estilo da transição.",
            ))
        elif tr.style == "backspin_cut" and (tr.fx_out is None or tr.fx_out.kind != "backspin"):
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=f"Transição #{idx} tem estilo 'backspin_cut', mas não tem fx_out 'backspin'.",
                suggestion="Adicione fx_out='backspin' ou troque o estilo da transição.",
            ))
        elif tr.style == "riser_drop_swap" and (
            tr.fx_out is None or tr.fx_out.kind not in ("noise_riser", "beat_repeat", "slip_roll", "filter_sweep")
        ):
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=(
                    f"Transição #{idx} tem estilo 'riser_drop_swap', mas não tem fx_out de subida "
                    "(noise_riser/beat_repeat)."
                ),
                suggestion="Adicione fx_out='noise_riser' ou 'beat_repeat' antes do corte para o drop.",
            ))
        elif tr.style == "loop_out_blend" and tr.loop_a is None and tr.loop_b is None:
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=f"Transição #{idx} tem estilo 'loop_out_blend', mas não tem loop_a nem loop_b configurado.",
                suggestion="Configure loop_a (groove instrumental de 4 ou 8 batidas em A) ou mude para 'bass_swap'.",
            ))
        elif tr.style == "stem_vocal_bridge" and not tr.use_stems:
            style_fx_mismatch = True
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="STYLE_FX_MISMATCH",
                message=f"Transição #{idx} tem estilo 'stem_vocal_bridge' com use_stems=False.",
                suggestion="Ative use_stems=True e stem_mode='vocal_bridge_a' ou 'vocal_duck_a'.",
            ))

        # Pontuação objetiva da transição (0..100)
        # Combina harmonia (25), BPM/rampa (15), bass cleanliness (20), vocal cleanliness (15),
        # loudness/DDSP quality (20), FX/bounds hygiene (5)
        harm_part = 25.0 * float(np.clip(hm_cur.score, 0.0, 1.0))
        # Se a transição tem estilo defensivo/curto para choque harmônico, recupera parte do score
        defensive_styles = (
            "echo_out", "vinyl_brake_cut", "backspin_cut", "filter_sweep", "drop_swap", "riser_drop_swap",
        )
        if hm_cur.score < 0.65 and tr.beats <= 8 and tr.style in defensive_styles:
            harm_part = min(23.0, harm_part + 6.5)

        bpm_part = 15.0 * bpm_compat
        if bpm_diff_pct > 0.8 and tr.tempo_ramp == "constant":
            bpm_part *= 0.65
        elif bpm_diff_pct > 8.0 and tr.beats <= 8 and tr.style in (
            "echo_out", "vinyl_brake_cut", "backspin_cut", "drop_swap", "riser_drop_swap",
        ):
            bpm_part = min(14.0, bpm_part + 4.0)

        bass_part = 20.0 * float(np.clip(1.0 - ddsp_bass / 0.22, 0.0, 1.0))
        if max_sim_bass > 0.38:
            bass_part *= 0.75

        voc_pen = max(effective_vocal_risk * 1.4, ddsp_voc * (1.2 if has_clean_loop_a else 3.0))
        voc_part = 15.0 * float(np.clip(1.0 - voc_pen, 0.0, 1.0))

        imp_norm = float(np.clip((ddsp_imp + 5.0) / 35.0, 0.0, 1.0))
        loud_norm = float(np.clip(1.0 - ddsp_loud / 0.28, 0.0, 1.0))
        ddsp_part = 20.0 * (0.55 * imp_norm + 0.45 * loud_norm)

        hygiene_part = 5.0
        if not fx_bounds_ok or not has_curves:
            hygiene_part -= 2.5
        if style_fx_mismatch:
            hygiene_part -= 2.5

        raw_score = harm_part + bpm_part + bass_part + voc_part + ddsp_part + max(0.0, hygiene_part)
        t_score = float(np.clip(raw_score, 0.0, 100.0))

        harm_scores.append(hm_cur.score)
        bpm_scores.append(bpm_compat)
        tr_scores.append(t_score)

        transition_audits.append(TransitionAudit(
            index=idx,
            from_id=tr.from_id,
            to_id=tr.to_id,
            from_name=Path(ea.file).stem,
            to_name=Path(eb.file).stem,
            style=tr.style,
            beats=int(tr.beats),
            duration_seconds=round(tr_dur, 2),
            tempo_ramp=tr.tempo_ramp,
            use_stems=bool(tr.use_stems),
            stem_mode=tr.stem_mode,
            bpm_a=round(float(ea.bpm), 2),
            bpm_b=round(float(eb.bpm), 2),
            bpm_diff_pct=round(bpm_diff_pct, 2),
            key_a=ea.key,
            key_b=eb.key,
            effective_key_a=ka.camelot,
            effective_key_b=kb.camelot,
            camelot_score=round(float(hm_cur.score), 3),
            camelot_relation=hm_cur.relation,
            recommended_pitch_shift_b=int(hm_opt.pitch_shift),
            vocal_overlap=round(voc_overlap, 4),
            vocal_a_mean=round(voc_a_mean, 4),
            vocal_b_mean=round(voc_b_mean, 4),
            harmonic_clash=round(harm_clash, 4),
            energy_jump=round(energy_jump, 4),
            section_a_out=_section_at_beat(ana_a, max(0, ea.cue_out - tr.beats // 2)),
            section_b_in=_section_at_beat(ana_b, eb.cue_in + tr.beats // 2),
            has_curves=has_curves,
            ddsp_loss=round(ddsp_loss, 4),
            baseline_loss=round(base_tot, 4),
            ddsp_improvement_pct=round(ddsp_imp, 2),
            ddsp_loudness=round(ddsp_loud, 4),
            ddsp_bass_clash=round(ddsp_bass, 4),
            ddsp_vocal_clash=round(ddsp_voc, 4),
            ddsp_spectral_masking=round(ddsp_mask, 4),
            ddsp_band_balance=round(ddsp_bal, 4),
            ddsp_smoothness=round(ddsp_smooth, 4),
            max_simultaneous_bass=round(max_sim_bass, 3),
            fx_out=tr.fx_out.to_dict() if tr.fx_out else None,
            fx_in=tr.fx_in.to_dict() if tr.fx_in else None,
            loop_a=tr.loop_a.to_dict() if tr.loop_a else None,
            loop_b=tr.loop_b.to_dict() if tr.loop_b else None,
            fx_bounds_ok=fx_bounds_ok,
            score=round(t_score, 1),
        ))

    # 3. Auditoria de arco de energia e variedade do setlist
    arc = plan.master.energy_arc
    if n_tracks >= 3 and arc != "keep_order":
        e_arr = np.asarray(energies, dtype=np.float64)
        e_min, e_max = float(np.min(e_arr)), float(np.max(e_arr))
        if e_max - e_min > 0.03:
            e_rel = 0.25 + 0.70 * (e_arr - e_min) / (e_max - e_min)
            target = target_energy_curve(n_tracks, arc)
            mae = float(np.mean(np.abs(e_rel - target)))
            arc_adherence = float(np.clip(1.0 - mae / 0.45, 0.0, 1.0))
        else:
            arc_adherence = 0.90
        if arc_adherence < 0.52:
            issues.append(AuditIssue(
                severity="warning",
                target="setlist",
                code="ENERGY_ARC_MISMATCH",
                message=(
                    f"A progressão de energia do setlist ({[round(e, 2) for e in energies]}) "
                    f"diverge do arco solicitado '{arc}' (aderência={arc_adherence * 100:.0f}%)."
                ),
                suggestion="Considere reordenar o setlist para alinhar energia, BPM e Roda de Camelot.",
            ))
    else:
        arc_adherence = 1.0

    # Variedade estilística (apenas informativo se 3+ transições seguidas forem idênticas)
    if len(plan.transitions) >= 3:
        styles = [t.style for t in plan.transitions]
        if len(set(styles)) == 1:
            issues.append(AuditIssue(
                severity="info",
                target="setlist",
                code="REPETITIVE_STYLES",
                message=f"Todas as {len(styles)} transições usam o mesmo estilo ('{styles[0]}').",
                suggestion=(
                    "Se fizer sentido musical, varie estilos (ex.: filter_sweep, echo_out, eq_blend, "
                    "loop_out_blend, riser_drop_swap) para dar dinâmica de DJ ao vivo."
                ),
            ))

    avg_harm = float(np.mean(harm_scores)) if harm_scores else 1.0
    avg_bpm = float(np.mean(bpm_scores)) if bpm_scores else 1.0
    avg_tr = float(np.mean(tr_scores)) if tr_scores else 92.0

    # Score de alinhamento e higiene das faixas (0..100)
    track_hygiene = 100.0
    for ta in track_audits:
        if not ta.cue_in_bar_aligned and ta.index > 0:
            track_hygiene -= 5.0
        if not ta.cue_out_bar_aligned and ta.index < n_tracks - 1:
            track_hygiene -= 5.0
        if not ta.fx_in_solo_bounds:
            track_hygiene -= 6.0
        if ta.solo_beats < 12 and ta.total_beats >= 36:
            track_hygiene -= 8.0
        if abs(ta.pitch_shift_semitones) > 1:
            track_hygiene -= 6.0
    track_hygiene = max(0.0, track_hygiene)

    crit_n = sum(1 for i in issues if i.severity == "critical")
    warn_n = sum(1 for i in issues if i.severity == "warning")
    info_n = sum(1 for i in issues if i.severity == "info")

    overall = (
        0.65 * avg_tr
        + 0.20 * track_hygiene
        + 0.15 * (arc_adherence * 100.0)
        - 4.5 * crit_n
        - 1.0 * max(0, warn_n - 1)
    )
    overall = float(np.clip(overall, 0.0, 100.0))

    return MixAudit(
        overall_score=round(overall, 1),
        energy_arc=arc,
        arc_adherence_score=round(arc_adherence * 100.0, 1),
        average_harmonic_compat=round(avg_harm * 100.0, 1),
        average_bpm_compat=round(avg_bpm * 100.0, 1),
        average_transition_score=round(avg_tr, 1),
        estimated_duration_seconds=round(max(0.0, total_playable_sec - total_tr_sec), 2),
        critical_count=crit_n,
        warning_count=warn_n,
        info_count=info_n,
        tracks=track_audits,
        transitions=transition_audits,
        issues=issues,
    )


def _rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -80.0
    val = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return float(20.0 * math.log10(max(val, 1e-6)))


def audit_rendered_transition(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
) -> AudioTransitionAudit:
    """Renderiza fisicamente uma transição no motor DSP e mede estabilidade real de loudness, grave, kick e emendas."""
    if not (0 <= transition_index < len(plan.transitions)):
        raise IndexError(f"índice de transição inválido: {transition_index}")

    sr = plan.master.sample_rate
    target_lufs = plan.master.target_lufs
    tr = plan.transitions[transition_index]
    ea = plan.tracks[transition_index]
    eb = plan.tracks[transition_index + 1]

    path_a = _resolve_path(ea.file, base_dir)
    path_b = _resolve_path(eb.file, base_dir)
    audio_a, _ = load_audio(path_a, sr=sr)
    audio_b, _ = load_audio(path_b, sr=sr)
    audio_a, _ = normalize_loudness(audio_a, sr, target_lufs=target_lufs)
    audio_b, _ = normalize_loudness(audio_b, sr, target_lufs=target_lufs)
    if abs(ea.gain_db) > 1e-4:
        audio_a = (audio_a * np.float32(10.0 ** (ea.gain_db / 20.0))).astype(np.float32)
    if abs(eb.gain_db) > 1e-4:
        audio_b = (audio_b * np.float32(10.0 ** (eb.gain_db / 20.0))).astype(np.float32)

    ana_a = _lookup_analysis(ea, analyses, base_dir=base_dir)
    ana_b = _lookup_analysis(eb, analyses, base_dir=base_dir)
    grid_a = ana_a.grid if ana_a else BeatGrid.regular(ea.bpm, ea.cue_out + 16)
    grid_b = ana_b.grid if ana_b else BeatGrid.regular(eb.bpm, eb.cue_out + 16)

    margin_a = 4.0 + 10.0 * grid_a.period
    margin_b = 4.0 + 10.0 * grid_b.period
    region_a = (grid_a.time(ea.cue_out - tr.beats) - margin_a, grid_a.time(ea.cue_out) + margin_a)
    region_b = (grid_b.time(eb.cue_in) - margin_b, grid_b.time(eb.cue_in + tr.beats) + margin_b)
    deck_a, grid_a = prepare_deck(audio_a, sr, ea, grid_a, region=region_a)
    deck_b, grid_b = prepare_deck(audio_b, sr, eb, grid_b, region=region_b)

    rtr = render_transition(
        audio_a=deck_a,
        grid_a=grid_a,
        entry_a=ea,
        audio_b=deck_b,
        grid_b=grid_b,
        entry_b=eb,
        spec=tr,
        sr=sr,
        low_hz=plan.master.crossover_low_hz,
        high_hz=plan.master.crossover_high_hz,
        stem_cache_dir=stem_cache_dir,
    )

    # Monta contexto curto (2.5s antes + virada + 2.5s depois) para medir continuidade real
    lead_sec = 2.5
    xf = int(round(0.015 * sr))
    crossover = design_lr4_3band(sr, plan.master.crossover_low_hz, plan.master.crossover_high_hz)
    tr_start_a = rtr.a_handoff_seconds if rtr.a_handoff_seconds is not None else grid_a.time(ea.cue_out - tr.beats)
    tr_end_b = rtr.b_resume_seconds if rtr.b_resume_seconds is not None else grid_b.time(eb.cue_in + tr.beats)
    lead_in_t0 = max(grid_a.time(ea.cue_in), tr_start_a - lead_sec)
    lead_out_t1 = min(grid_b.time(eb.cue_out), tr_end_b + lead_sec)

    before_audio = (
        render_solo_part(deck_a, sr, grid_a, lead_in_t0, tr_start_a, crossover, tail=xf).audio
        if tr_start_a > lead_in_t0 + 0.2
        else rtr.audio[:, : min(rtr.audio.shape[1], int(1.0 * sr))]
    )
    tr_core = rtr.audio[:, : max(1, rtr.audio.shape[1] - rtr.tail_samples)]
    after_audio = (
        render_solo_part(deck_b, sr, grid_b, tr_end_b, lead_out_t1, crossover, lead=xf).audio
        if lead_out_t1 > tr_end_b + 0.2
        else tr_core[:, max(0, tr_core.shape[1] - int(1.0 * sr)) :]
    )

    tail_n = xf if before_audio.shape[1] > xf else 0
    lead_n = xf if after_audio.shape[1] > xf else 0
    timeline = [
        TimelinePart(audio=before_audio, tail=tail_n, tail_coherence=rtr.a_seam_coherence),
        TimelinePart(audio=rtr.audio),
        TimelinePart(audio=after_audio, lead=lead_n, lead_coherence=rtr.b_seam_coherence),
    ]
    full, _ = assemble_timeline(timeline, sr)

    lufs_before = measure_lufs(before_audio, sr)
    lufs_during = measure_lufs(tr_core, sr)
    lufs_after = measure_lufs(after_audio, sr)
    tp_db = measure_true_peak_db(full, sr)

    # Analisa 4 quartos da transição vs interpolação linear de RMS A->B
    rms_a = _rms_db(before_audio)
    rms_b = _rms_db(after_audio)
    q_len = max(1, tr_core.shape[1] // 4)
    diffs: list[float] = []
    for q in range(4):
        seg = tr_core[:, q * q_len : (q + 1) * q_len if q < 3 else tr_core.shape[1]]
        u = (q + 0.5) / 4.0
        ref_db = (1.0 - u) * rms_a + u * rms_b
        diffs.append(_rms_db(seg) - ref_db)
    loudness_dip_db = round(min(0.0, min(diffs)), 2)
    loudness_surge_db = round(max(0.0, max(diffs)), 2)

    # Mede pico de energia de sub-grave (<250 Hz) na virada vs máximo dos solos A/B
    lo_hz, hi_hz = plan.master.crossover_low_hz, plan.master.crossover_high_hz
    low_a, _, _ = split_3band(before_audio, sr, low_hz=lo_hz, high_hz=hi_hz)
    low_b, _, _ = split_3band(after_audio, sr, low_hz=lo_hz, high_hz=hi_hz)
    low_tr, _, _ = split_3band(tr_core, sr, low_hz=lo_hz, high_hz=hi_hz)
    ref_low_db = max(_rms_db(low_a), _rms_db(low_b))
    low_q_peaks = [
        _rms_db(low_tr[:, q * q_len : (q + 1) * q_len if q < 3 else low_tr.shape[1]])
        for q in range(4)
    ]
    low_band_surge_db = round(max(low_q_peaks) - ref_low_db, 2)

    warnings: list[str] = []
    if loudness_dip_db < -2.8:
        warnings.append(f"Queda audível de volume ({loudness_dip_db:.1f} dB) no meio da virada.")
    if loudness_surge_db > 2.5:
        warnings.append(f"Acúmulo excessivo de volume (+{loudness_surge_db:.1f} dB) durante o overlap.")
    if low_band_surge_db > 2.2:
        warnings.append(f"Reforço físico de graves (+{low_band_surge_db:.1f} dB <250Hz) indica choque de kick/sub.")
    if tp_db > -0.2:
        warnings.append(f"Pico próximo de clipping antes do limiter master ({tp_db:+.1f} dBTP).")
    if rtr.a_seam_coherence < 0.72 or rtr.b_seam_coherence < 0.72:
        warnings.append(
            f"Coerência de emenda reduzida (A={rtr.a_seam_coherence:.2f}, B={rtr.b_seam_coherence:.2f})."
        )

    return AudioTransitionAudit(
        transition_index=transition_index,
        from_id=tr.from_id,
        to_id=tr.to_id,
        style=tr.style,
        duration_seconds=round(tr_core.shape[1] / float(sr), 2),
        lufs_before=round(lufs_before, 2),
        lufs_during=round(lufs_during, 2),
        lufs_after=round(lufs_after, 2),
        loudness_dip_db=loudness_dip_db,
        loudness_surge_db=loudness_surge_db,
        low_band_surge_db=low_band_surge_db,
        true_peak_db=round(tp_db, 2),
        kick_shift_ms=round(rtr.kick_shift_samples / float(sr) * 1000.0, 2),
        kick_confidence=round(float(rtr.kick_confidence), 3),
        a_seam_coherence=round(float(rtr.a_seam_coherence), 3),
        b_seam_coherence=round(float(rtr.b_seam_coherence), 3),
        warnings=warnings,
    )

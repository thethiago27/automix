"""Auditor determinístico de qualidade de MixPlan (espectral, harmônico, estrutural e áudio DSP real).

Funciona 100% localmente sem chamar LLM — alimenta tanto o agente revisor quanto a CLI (`--audit-only`)
e o painel de diagnóstico instantâneo na GUI.
"""

from __future__ import annotations

import copy
import io
import math
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from ..analysis import load_audio, vocal_boundary_cleanliness
from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import (
    AutomationCurves,
    BeatGrid,
    EffectSpec,
    LoopSpec,
    MixPlan,
    MusicalKey,
    TempoRamp,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
    harmonic_compatibility,
    transition_bass_overlap,
)
from ..dsp import (
    design_lr4_3band,
    ensure_stereo,
    measure_lufs,
    measure_momentary_lufs_curve,
    measure_short_term_lufs_curve,
    measure_true_peak_db,
    normalize_loudness,
    split_3band,
    true_peak_limiter,
)
from ..io import load_analysis
from ..ml import build_transition_context, evaluate_curves, optimize_transition_ddsp
from ..ml.ddsp_mixer import _filter_band_response
from ..planner.cue_selector import _track_drops, find_best_loop_out
from ..planner.sequencer import bpm_compatibility, effective_bpm_distance, target_energy_curve, track_energy
from ..render import (
    TimelinePart,
    analyze_or_load,
    assemble_timeline,
    prepare_deck,
    render_solo_part,
    render_transition,
    resolve_tempo_scale,
)
from .models import AudioTransitionAudit, AuditIssue, MixAudit, TrackAudit, TransitionAudit

DROP_CUT_STYLES: tuple[str, ...] = (
    "drop_swap",
    "riser_drop_swap",
    "vinyl_brake_cut",
    "backspin_cut",
    "echo_out",
)

DEFENSIVE_STYLES: tuple[str, ...] = (
    "echo_out",
    "vinyl_brake_cut",
    "backspin_cut",
    "filter_sweep",
    "drop_swap",
    "riser_drop_swap",
    "loop_out_blend",
    "drum_swap",
    "crossfade",
)

# Efeitos de saída/parada que levam o sinal seco a zero e não devem ser usados no meio (solo) da faixa
SOLO_FORBIDDEN_FX_KINDS: frozenset[str] = frozenset({"vinyl_brake", "backspin", "echo_out", "spiral_echo"})
# Efeitos solo que podem coexistir em camada com outros FX/loops sem embolar
SOLO_LAYERABLE_FX_KINDS: frozenset[str] = frozenset({"noise_riser", "sub_drop"})


@dataclass(frozen=True)
class PostRenderFailure:
    """Falha acústica determinística detectada pós-render (`DJustify` 2026)."""

    code: str
    message: str
    severity: str = "warning"
    details: dict[str, Any] = field(default_factory=dict)


def _shannon_entropy_norm(labels: Sequence[str]) -> float:
    """Entropia de Shannon normalizada [0.0, 1.0] sobre uma sequência de rótulos."""
    n = len(labels)
    if n <= 1:
        return 1.0
    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    if len(counts) <= 1:
        return 0.0
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    h_max = math.log2(n)
    return float(np.clip(h / h_max, 0.0, 1.0))


def _resolve_path(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p.resolve()
    return (base_dir / p).resolve()


def _apple_track_fields(ana: TrackAnalysis | None) -> dict[str, Any]:
    """Campos Apple MusicUnderstanding de `TrackAudit` (vazio sem análise ou sem esses dados)."""
    if ana is None:
        return {}
    out: dict[str, Any] = {"analysis_backend": ana.analysis_backend}
    pace = ana.mean_pace_intensity
    if pace is not None:
        out["mean_pace_intensity"] = round(pace, 3)
    if ana.key_segments:
        out["key_segments"] = [ks.to_dict() for ks in ana.key_segments]
    if ana.has_instrument_activity:
        n = len(ana.profile)
        presence = {name: ana.instrument_mean(name, 0, n) for name in ("vocal", "drum", "bass", "other")}
        out["instrument_presence"] = {k: round(v, 3) for k, v in presence.items() if v is not None}
    return out


def _apple_transition_fields(
    ana_a: TrackAnalysis | None,
    ana_b: TrackAnalysis | None,
    cue_out_a: int,
    cue_in_b: int,
    beats: int,
) -> dict[str, Any]:
    """Presença de bateria/baixo e `pace` nas janelas da virada (só os campos com dados Apple)."""
    if ana_a is None or ana_b is None:
        return {}
    win_a = (cue_out_a - beats, cue_out_a)
    win_b = (cue_in_b, cue_in_b + beats)
    out: dict[str, Any] = {}
    for key, val in (
        ("drum_a_mean", ana_a.instrument_mean("drum", *win_a)),
        ("drum_b_mean", ana_b.instrument_mean("drum", *win_b)),
        ("bass_a_mean", ana_a.instrument_mean("bass", *win_a)),
        ("bass_b_mean", ana_b.instrument_mean("bass", *win_b)),
        ("pace_a", ana_a.pace_intensity_at_range(*win_a)),
        ("pace_b", ana_b.pace_intensity_at_range(*win_b)),
    ):
        if val is not None:
            out[key] = round(float(val), 3)
    bass_ov = transition_bass_overlap(ana_a, ana_b, cue_out_a, cue_in_b, beats)
    if bass_ov is not None:
        out["bass_overlap"] = round(bass_ov, 3)
    return out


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
            # `analyze_or_load` só reaproveita o cache ao lado do áudio se ele for mesmo deste áudio
            if audio_path.exists():
                ana, _ = analyze_or_load(
                    audio_path,
                    cache_json=True,
                    prefer_neural_beats=prefer_neural_beats,
                    use_stems=use_stems,
                )
        if ana is not None:
            out[entry.id] = ana
    return out


def _count_direction_reversals(arr: np.ndarray, eps: float = 0.01) -> int:
    """Conta quantas vezes a derivada de uma curva inverte de sinal acima da tolerância `eps`."""
    if len(arr) < 3:
        return 0
    d = np.diff(arr)
    last_sign = 0
    reversals = 0
    for v in d:
        if v > eps:
            s = 1
        elif v < -eps:
            s = -1
        else:
            continue
        if last_sign != 0 and s != last_sign:
            reversals += 1
        last_sign = s
    return reversals


def _analyze_curve_quality(curves: AutomationCurves) -> dict[str, float | int]:
    """Mede monotonicidade de faders, reversões de direção e variação total (TV) das curvas DDSP."""
    ga = np.asarray(curves.gain_a, dtype=np.float64)
    gb = np.asarray(curves.gain_b, dtype=np.float64)
    fa = np.asarray(curves.filter_a_knob, dtype=np.float64)
    fb = np.asarray(curves.filter_b_knob, dtype=np.float64)
    fxa = np.asarray(curves.fx_a_wet, dtype=np.float64)
    fxb = np.asarray(curves.fx_b_wet, dtype=np.float64)
    eqs = [
        np.asarray(getattr(curves, name), dtype=np.float64)
        for name in ("eq_a_low", "eq_a_mid", "eq_a_high", "eq_b_low", "eq_b_mid", "eq_b_high")
    ]

    ga_back = float(np.sum(np.maximum(0.0, np.diff(ga))))
    gb_back = float(np.sum(np.maximum(0.0, -np.diff(gb))))
    fader_backtrack = ga_back + gb_back
    fader_rev = _count_direction_reversals(ga, eps=0.008) + _count_direction_reversals(gb, eps=0.008)

    fa_rev = _count_direction_reversals(fa, eps=0.015)
    fb_rev = _count_direction_reversals(fb, eps=0.015)
    filter_rev = fa_rev + fb_rev
    filter_tv = float(np.sum(np.abs(np.diff(fa))) + np.sum(np.abs(np.diff(fb))))

    fxa_rev = _count_direction_reversals(fxa, eps=0.015)
    fxb_rev = _count_direction_reversals(fxb, eps=0.015)
    fx_rev = fxa_rev + fxb_rev
    fx_tv = float(np.sum(np.abs(np.diff(fxa))) + np.sum(np.abs(np.diff(fxb))))
    fx_max_jump = max(
        float(np.max(np.abs(np.diff(fxa)))) if len(fxa) > 1 else 0.0,
        float(np.max(np.abs(np.diff(fxb)))) if len(fxb) > 1 else 0.0,
    )

    eq_revs = [_count_direction_reversals(e, eps=0.02) for e in eqs]
    eq_tvs = [float(np.sum(np.abs(np.diff(e)))) for e in eqs]
    eq_max_rev = max(eq_revs) if eq_revs else 0
    eq_max_tv = max(eq_tvs) if eq_tvs else 0.0

    return {
        "fader_backtrack": fader_backtrack,
        "fader_reversals": fader_rev,
        "filter_reversals": filter_rev,
        "filter_tv": filter_tv,
        "fx_reversals": fx_rev,
        "fx_tv": fx_tv,
        "fx_max_jump": fx_max_jump,
        "eq_max_reversals": eq_max_rev,
        "eq_max_tv": eq_max_tv,
        "total_reversals": fader_rev + filter_rev + fx_rev + sum(eq_revs),
    }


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
            arc_e = float(track_energy(ana))  # = mean_energy sem `pace` da Apple (mesma conta do sequenciador)
            voc_d = float(ana.vocal_density)
            drop = ana.drop
            drops = _track_drops(ana)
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
            arc_e = mean_e
            voc_d = 0.0
            drop = None
            drops = []
            risers = []
            sections = []
            c_in_cands = []
            c_out_cands = []
            loop_cands = []
            highlights = []

        total_playable_sec += playable_sec
        energies.append(arc_e)

        key_obj = MusicalKey.parse(entry.key)
        eff_key = key_obj.transpose(entry.pitch_shift_semitones)

        cue_in_aligned = ((entry.cue_in - phase) % bpb) == 0
        cue_out_aligned = ((entry.cue_out - phase) % bpb) == 0 or (ana is not None and entry.cue_out >= total_beats - 2)
        cue_in_sec = _section_at_beat(ana, entry.cue_in)
        cue_out_sec = _section_at_beat(ana, max(0, entry.cue_out - 1))

        # Checa FX solo, loops solo e cortes internos dentro da zona solo
        fx_ok = True
        for fx_i, fx in enumerate(entry.fx):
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
            if fx.kind in SOLO_FORBIDDEN_FX_KINDS:
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="SOLO_STOP_FX",
                    message=(
                        f"FX solo '{fx.kind}' em {entry.id} (B{fx.at_beat:.0f}) silencia o sinal seco no fim "
                        "e causa retomada abrupta no meio da música."
                    ),
                    suggestion=(
                        "Substitua por um efeito contínuo de solo ('filter_sweep', 'noise_riser', 'reverb_wash', "
                        "'slip_roll', 'phaser') e reserve efeitos de saída/parada para 'fx_out' nas transições."
                    ),
                ))
            if any(not (fx_end <= c.start_beat + 0.05 or fx.at_beat >= c.end_beat - 0.05) for c in entry.cuts):
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="SOLO_FX_OVERLAP",
                    message=(
                        f"FX solo '{fx.kind}' em {entry.id} [{fx.at_beat:.1f}..{fx_end:.1f}] "
                        "cai sobre um corte interno pulado."
                    ),
                    suggestion="Mova o efeito para fora do intervalo cortado ou remova-o.",
                ))
            for prev_fx in entry.fx[:fx_i]:
                prev_end = prev_fx.at_beat + prev_fx.duration_beats
                overlaps_prev = not (fx.at_beat >= prev_end - 0.05 or fx_end <= prev_fx.at_beat + 0.05)
                layerable = fx.kind in SOLO_LAYERABLE_FX_KINDS or prev_fx.kind in SOLO_LAYERABLE_FX_KINDS
                if overlaps_prev and not layerable:
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"track:{entry.id}",
                        code="SOLO_FX_OVERLAP",
                        message=(
                            f"FX solo '{prev_fx.kind}' [{prev_fx.at_beat:.1f}..{prev_end:.1f}] e '{fx.kind}' "
                            f"[{fx.at_beat:.1f}..{fx_end:.1f}] colidem em {entry.id}."
                        ),
                        suggestion=(
                            "Separe os efeitos em compassos distintos ou combine apenas com 'noise_riser'/'sub_drop'."
                        ),
                    ))
                    break
            if ana is not None and len(ana.profile) > 0 and fx.kind in ("beat_repeat", "slip_roll"):
                s0 = max(0, min(len(ana.profile) - 1, int(round(fx.at_beat))))
                s1 = max(s0 + 1, min(len(ana.profile), int(round(fx_end))))
                voc_fx = float(np.mean(ana.profile.vocal_activity[s0:s1]))
                if voc_fx > 0.45:
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"track:{entry.id}",
                        code="SOLO_VOCAL_TRUNCATION",
                        message=(
                            f"FX '{fx.kind}' em {entry.id} [{fx.at_beat:.0f}..{fx_end:.0f}] atua sobre vocal ativo "
                            f"(vocal_mean={voc_fx:.2f}), podendo picotar sílabas."
                        ),
                        suggestion=(
                            "Use 'filter_sweep' ou 'noise_riser' sobre trechos cantados, ou mova o stutter/roll "
                            "para um compasso instrumental (veja inspect_track_window)."
                        ),
                    ))

        for lp_i, lp in enumerate(entry.loops):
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
            if any(not (lp_end <= c.start_beat + 0.05 or lp.at_beat >= c.end_beat - 0.05) for c in entry.cuts):
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="SOLO_FX_OVERLAP",
                    message=(
                        f"Loop solo em {entry.id} [{lp.at_beat:.1f}..{lp_end:.1f}] "
                        "cai sobre um corte interno pulado."
                    ),
                    suggestion="Mova o loop para fora do trecho cortado ou remova-o.",
                ))
            for prev_lp in entry.loops[:lp_i]:
                prev_lp_end = prev_lp.at_beat + prev_lp.length_beats
                if not (lp.at_beat >= prev_lp_end - 0.05 or lp_end <= prev_lp.at_beat + 0.05):
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"track:{entry.id}",
                        code="SOLO_FX_OVERLAP",
                        message=(
                            f"Loops solo sobrepostos em {entry.id} "
                            f"([{prev_lp.at_beat:.1f}..{prev_lp_end:.1f}] e [{lp.at_beat:.1f}..{lp_end:.1f}])."
                        ),
                        suggestion="Mantenha loops solo em intervalos separados.",
                    ))
                    break
            for fx in entry.fx:
                fx_end = fx.at_beat + fx.duration_beats
                overlaps_fx = not (fx.at_beat >= lp_end - 0.05 or fx_end <= lp.at_beat + 0.05)
                if overlaps_fx and fx.kind not in ("noise_riser", "filter_sweep", "sub_drop"):
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"track:{entry.id}",
                        code="SOLO_FX_OVERLAP",
                        message=(
                            f"Loop solo [{lp.at_beat:.1f}..{lp_end:.1f}] colide com FX '{fx.kind}' "
                            f"[{fx.at_beat:.1f}..{fx_end:.1f}] em {entry.id}."
                        ),
                        suggestion="Combine loops solo apenas com 'noise_riser'/'filter_sweep' ou separe-os.",
                    ))
                    break
            if ana is not None and len(ana.profile) > 0:
                s0 = max(0, min(len(ana.profile) - 1, int(round(lp.at_beat))))
                l_b = max(1, min(len(ana.profile) - s0, int(round(lp.length_beats))))
                vbc = vocal_boundary_cleanliness(ana.profile, s0, l_b)
                voc_lp = float(np.mean(ana.profile.vocal_activity[s0 : s0 + l_b]))
                if lp.role == "buildup_roll" and voc_lp > 0.45:
                    issues.append(AuditIssue(
                        severity="warning",
                        target=f"track:{entry.id}",
                        code="SOLO_VOCAL_TRUNCATION",
                        message=(
                            f"Loop 'buildup_roll' em {entry.id} [{lp.at_beat:.0f}..{lp_end:.0f}] "
                            f"atua sobre vocal denso (vocal_mean={voc_lp:.2f})."
                        ),
                        suggestion="Posicione o roll em um compasso percussivo/instrumental antes do drop.",
                    ))
                elif vbc < 0.45:
                    issues.append(AuditIssue(
                        severity="info",
                        target=f"track:{entry.id}",
                        code="SOLO_VOCAL_TRUNCATION",
                        message=(
                            f"Bordas do loop solo em {entry.id} [{lp.at_beat:.0f}..{lp_end:.0f}] "
                            f"cruzam frase vocal (cleanliness={vbc:.2f})."
                        ),
                        suggestion="Se soar truncado, alinhe o loop a uma fronteira sem sílaba ativa.",
                    ))

        for c in entry.cuts:
            if ((c.start_beat - phase) % bpb) != 0 or ((c.end_beat - phase) % bpb) != 0:
                issues.append(AuditIssue(
                    severity="warning",
                    target=f"track:{entry.id}",
                    code="CUT_NOT_BAR_ALIGNED",
                    message=(
                        f"Corte interno [{c.start_beat}..{c.end_beat}] em {entry.id} não está alinhado "
                        f"ao compasso (fase={phase}, {bpb}/4)."
                    ),
                    suggestion=f"Alinhe start_beat e end_beat a múltiplos de {bpb} + {phase}.",
                ))
            if ana is not None and len(ana.profile) > 0:
                vc0 = float(ana.profile.vocal_activity[min(len(ana.profile) - 1, max(0, c.start_beat))])
                vc1 = float(ana.profile.vocal_activity[min(len(ana.profile) - 1, max(0, c.end_beat))])
                if max(vc0, vc1) > 0.48:
                    issues.append(AuditIssue(
                        severity="info",
                        target=f"track:{entry.id}",
                        code="SOLO_VOCAL_TRUNCATION",
                        message=(
                            f"Corte interno [{c.start_beat}..{c.end_beat}] em {entry.id} atravessa voz ativa "
                            f"(bordas={vc0:.2f}/{vc1:.2f})."
                        ),
                        suggestion="Prefira cortar entre frases vocais limpas (veja inspect_track_window).",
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
            drops=drops,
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
            **_apple_track_fields(ana),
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
        kb_base = MusicalKey.parse(eb.key)
        # Faixa que modula (Apple `key_segments`): o que soa junto é o tom das janelas da virada
        local_key_a: str | None = None
        local_key_b: str | None = None
        modulating: list[str] = []
        if ana_a is not None and ana_a.has_modulation:
            k_loc = ana_a.key_at_range(ea.cue_out - tr.beats, ea.cue_out)
            local_key_a = k_loc.transpose(ea.pitch_shift_semitones).camelot
            if k_loc.camelot != MusicalKey.parse(ea.key).camelot:
                modulating.append(f"{ea.id} está em {k_loc.camelot} na saída (tom geral {ea.key})")
            ka = k_loc.transpose(ea.pitch_shift_semitones)
        if ana_b is not None and ana_b.has_modulation:
            k_loc = ana_b.key_at_range(eb.cue_in, eb.cue_in + tr.beats)
            local_key_b = k_loc.transpose(eb.pitch_shift_semitones).camelot
            if k_loc.camelot != kb_base.camelot:
                modulating.append(f"{eb.id} está em {k_loc.camelot} na entrada (tom geral {eb.key})")
            kb_base = k_loc
        kb = kb_base.transpose(eb.pitch_shift_semitones)
        hm_cur = harmonic_compatibility(ka, kb, allow_pitch_shift=False)
        hm_opt = harmonic_compatibility(ka, kb_base, allow_pitch_shift=True)
        if modulating:
            issues.append(AuditIssue(
                severity="info",
                target=f"transition:{idx}",
                code="KEY_CHANGE_IN_TRANSITION",
                message=(
                    f"Modulação na transição #{idx}: " + "; ".join(modulating)
                    + f". Compatibilidade medida no tom das janelas ({ka.camelot}->{kb.camelot})."
                ),
                suggestion=(
                    "Se a virada soar desafinada, mova cue_out/cue_in para um trecho no tom geral "
                    "(veja key_segments em inspect_track_structure) ou use pitch_shift ±1."
                ),
            ))

        bpm_dist = effective_bpm_distance(ea.bpm, eb.bpm)
        bpm_diff_pct = (math.exp(bpm_dist) - 1.0) * 100.0
        bpm_compat = bpm_compatibility(ea.bpm, eb.bpm)

        ramp = TempoRamp(bpm_start=ea.bpm, bpm_end=eb.bpm, beats=float(tr.beats), curve=tr.tempo_ramp)
        tr_dur = float(ramp.duration)
        total_tr_sec += tr_dur

        curves = tr.curves or AutomationCurves.equal_power(33)
        has_curves = tr.curves is not None

        # Calcula simultaneidade máxima de grave nas curvas (incluindo atenuação de grave do filtro DDSP).
        # No mashup (`vocal_mashup_a`) os stems fazem a troca seca do baixo e as curvas ficam abertas
        # de propósito; medir simultaneidade bruta nas curvas daria falso positivo de choque de grave.
        ga = np.asarray(curves.gain_a, dtype=np.float64)
        gb = np.asarray(curves.gain_b, dtype=np.float64)
        el_a = np.asarray(curves.eq_a_low, dtype=np.float64)
        el_b = np.asarray(curves.eq_b_low, dtype=np.float64)
        if tr.use_stems and tr.stem_mode == "vocal_mashup_a":
            max_sim_bass = 0.0
        else:
            with torch.no_grad():
                fl_a_t, _, _ = _filter_band_response(torch.tensor(curves.filter_a_knob, dtype=torch.float32))
                fl_b_t, _, _ = _filter_band_response(torch.tensor(curves.filter_b_knob, dtype=torch.float32))
            fl_a = fl_a_t.numpy().astype(np.float64)
            fl_b = fl_b_t.numpy().astype(np.float64)
            max_sim_bass = float(np.max((ga * el_a * fl_a) * (gb * el_b * fl_b)))

        curve_q = _analyze_curve_quality(curves)
        fader_backtrack = float(curve_q["fader_backtrack"])
        fader_reversals = int(curve_q["fader_reversals"])
        filter_reversals = int(curve_q["filter_reversals"])
        filter_tv = float(curve_q["filter_tv"])
        fx_reversals = int(curve_q["fx_reversals"])
        fx_tv = float(curve_q["fx_tv"])
        fx_max_jump = float(curve_q["fx_max_jump"])
        eq_max_reversals = int(curve_q["eq_max_reversals"])
        eq_max_tv = float(curve_q["eq_max_tv"])
        total_curve_reversals = int(curve_q["total_reversals"])

        # Avaliação DDSP real nos espectros das faixas se análises estiverem carregadas
        b_scale = resolve_tempo_scale(ea.bpm, eb.bpm)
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
                loop_a=tr.loop_a,
                loop_b=tr.loop_b,
                stem_mode=tr.stem_mode,
                b_scale=b_scale,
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
            low_presence = float(torch.sqrt(torch.mean(ctx.low_a) * torch.mean(ctx.low_b)).item())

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
            low_presence = 0.25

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
        else:
            if fader_backtrack > 0.03 or fader_reversals > 0:
                issues.append(AuditIssue(
                    severity="critical" if fader_backtrack > 0.20 else "warning",
                    target=target_tag,
                    code="CURVE_NON_MONOTONIC",
                    message=(
                        f"Faders da transição #{idx} ({ea.id}->{eb.id}) invertem direção "
                        f"(recuo acumulado={fader_backtrack:.2f}, reversões={fader_reversals}), "
                        "podendo soar como bombeamento/engasgo."
                    ),
                    suggestion="Re-otimize as curvas DDSP com faders estritamente monotônicos.",
                ))

            unsmooth_reasons: list[str] = []
            if filter_reversals >= 2 or filter_tv > 2.2:
                unsmooth_reasons.append(f"filtros (reversões={filter_reversals}, TV={filter_tv:.2f})")
            if fx_reversals >= 2 or fx_max_jump > 0.30 or fx_tv > 2.0:
                unsmooth_reasons.append(
                    f"envios FX (reversões={fx_reversals}, salto={fx_max_jump:.2f}, TV={fx_tv:.2f})"
                )
            if eq_max_reversals >= 4 or eq_max_tv > 2.4:
                unsmooth_reasons.append(f"EQ (reversões_max={eq_max_reversals}, TV_max={eq_max_tv:.2f})")
            if ddsp_smooth > 0.12:
                unsmooth_reasons.append(f"ddsp_smoothness={ddsp_smooth:.3f}")
            if unsmooth_reasons:
                severe_unsmooth = (
                    ddsp_smooth > 0.25
                    or fx_max_jump > 0.45
                    or filter_tv > 3.2
                    or filter_reversals >= 6
                    or fx_reversals >= 8
                )
                issues.append(AuditIssue(
                    severity="critical" if severe_unsmooth else "warning",
                    target=target_tag,
                    code="CURVE_UNSMOOTH",
                    message=(
                        f"Automação instável/oscilante na transição #{idx} ({ea.id}->{eb.id}): "
                        + "; ".join(unsmooth_reasons)
                        + "."
                    ),
                    suggestion="Re-otimize as curvas DDSP para eliminar reversões e variação total excessiva.",
                ))

        # Em `crossfade` o EQ é plano por definição e `ddsp_bass` é invariante à escala de volume do grave:
        # só acusa choque de grave quando há energia real de sub-grave nos dois decks ao mesmo tempo.
        eff_ddsp_bass = (
            ddsp_bass * float(np.clip(low_presence / 0.25, 0.0, 1.0))
            if tr.style == "crossfade"
            else ddsp_bass
        )
        if eff_ddsp_bass > 0.14 or (tr.style != "crossfade" and max_sim_bass > 0.36):
            issues.append(AuditIssue(
                severity="critical" if eff_ddsp_bass > 0.18 else "warning",
                target=target_tag,
                code="BASS_CLASH_HIGH",
                message=(
                    f"Choque de grave elevado na transição #{idx} ({ea.id}->{eb.id}): "
                    f"ddsp_bass_clash={ddsp_bass:.4f}, pico simultâneo low={max_sim_bass:.2f}."
                ),
                suggestion="Use estilo 'bass_swap' ou re-otimize DDSP com mais passos para troca limpa de sub-grave.",
            ))
        elif eff_ddsp_bass > 0.085:
            issues.append(AuditIssue(
                severity="warning",
                target=target_tag,
                code="BASS_CLASH_MODERATE",
                message=f"Sobreposição de grave moderada na transição #{idx} (ddsp_bass_clash={ddsp_bass:.4f}).",
                suggestion="Refinar com estilo 'bass_swap' ou re-otimização DDSP.",
            ))

        has_vocal_stems = tr.use_stems and tr.stem_mode in ("vocal_duck_a", "vocal_bridge_a", "vocal_mashup_a")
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
            blend_long = tr.style in ("eq_blend", "bass_swap", "crossfade") and tr.beats >= 16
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
                    "'vinyl_brake_cut', 'backspin_cut', 'riser_drop_swap', 'loop_out_blend' "
                    f"ou stem_mode='drum_swap', ou considere reordenar o setlist.{pitch_hint}"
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
                    "'backspin_cut', 'drop_swap', 'riser_drop_swap', 'loop_out_blend' ou 'drum_swap', "
                    "ou reordene o set."
                ),
            ))

        if tr.style != "crossfade" and ddsp_imp < 5.0 and has_curves:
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
        elif ddsp_loud > (0.28 if tr.style in DROP_CUT_STYLES else 0.16):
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
        # Estilo defensivo/curto (incluindo loop_out_blend/drum_swap) recupera parte do score em choque harmônico
        defensive_styles = DEFENSIVE_STYLES
        is_defensive = (tr.style in defensive_styles) or (tr.use_stems and tr.stem_mode == "drum_swap")
        if hm_cur.score < 0.65 and is_defensive and (
            tr.beats <= 8
            or tr.style == "loop_out_blend"
            or (tr.use_stems and tr.stem_mode == "drum_swap")
        ):
            harm_part = min(23.0, harm_part + 6.5)

        bpm_part = 15.0 * bpm_compat
        if bpm_diff_pct > 0.8 and tr.tempo_ramp == "constant":
            bpm_part *= 0.65
        elif bpm_diff_pct > 8.0 and tr.beats <= 8 and is_defensive:
            bpm_part = min(14.0, bpm_part + 4.0)

        bass_part = 20.0 * float(np.clip(1.0 - eff_ddsp_bass / 0.22, 0.0, 1.0))
        if tr.style != "crossfade" and max_sim_bass > 0.38:
            bass_part *= 0.75

        voc_pen = max(effective_vocal_risk * 1.4, ddsp_voc * (1.2 if has_clean_loop_a else 3.0))
        voc_part = 15.0 * float(np.clip(1.0 - voc_pen, 0.0, 1.0))

        imp_norm = float(np.clip((ddsp_imp + 5.0) / 35.0, 0.0, 1.0))
        loud_norm = float(np.clip(1.0 - ddsp_loud / 0.28, 0.0, 1.0))
        # Penaliza curvas com faders não-monotônicos, reversões ou variação total excessiva
        curve_pen = 0.0
        if has_curves:
            curve_pen += min(6.0, fader_backtrack * 14.0 + (1.5 if fader_reversals > 0 else 0.0))
            curve_pen += min(4.0, max(0.0, ddsp_smooth - 0.06) * 20.0)
            curve_pen += min(3.0, max(0, filter_reversals - 1) * 0.75 + max(0.0, filter_tv - 2.0) * 1.5)
            curve_pen += min(
                3.0,
                max(0, fx_reversals - 1) * 0.45
                + max(0.0, fx_max_jump - 0.25) * 5.0
                + max(0.0, fx_tv - 1.8) * 1.0,
            )
            curve_pen += min(2.0, max(0, eq_max_reversals - 3) * 0.5 + max(0.0, eq_max_tv - 2.2) * 1.2)
        if tr.style == "crossfade":
            ddsp_part = max(0.0, 20.0 * loud_norm - min(12.0, curve_pen))
        else:
            ddsp_part = max(0.0, 20.0 * (0.55 * imp_norm + 0.45 * loud_norm) - min(12.0, curve_pen))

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
            curve_reversals=total_curve_reversals,
            fader_backtrack=round(fader_backtrack, 4),
            fx_out=tr.fx_out.to_dict() if tr.fx_out else None,
            fx_in=tr.fx_in.to_dict() if tr.fx_in else None,
            loop_a=tr.loop_a.to_dict() if tr.loop_a else None,
            loop_b=tr.loop_b.to_dict() if tr.loop_b else None,
            fx_bounds_ok=fx_bounds_ok,
            score=round(t_score, 1),
            local_key_a=local_key_a,
            local_key_b=local_key_b,
            **_apple_transition_fields(ana_a, ana_b, ea.cue_out, eb.cue_in, int(tr.beats)),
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

    # Variedade estilística e estrutural via entropia de Shannon normalizada (estilos & arquétipos)
    if len(plan.transitions) >= 3:
        styles = [t.style for t in plan.transitions]
        archetypes = [f"{ta.section_a_out}->{ta.section_b_in}" for ta in transition_audits]
        h_styles = _shannon_entropy_norm(styles)
        h_arch = _shannon_entropy_norm(archetypes)
        h_combined = 0.70 * h_styles + 0.30 * h_arch
        low_diversity = (
            len(set(styles)) == 1
            or (len(styles) >= 4 and (h_styles < 0.45 or h_combined < 0.48))
            or (len(styles) == 3 and h_styles < 0.40)
        )
        if low_diversity:
            issues.append(AuditIssue(
                severity="info",
                target="setlist",
                code="REPETITIVE_STYLES",
                message=(
                    f"Baixa variedade estilística/estrutural nas {len(styles)} transições "
                    f"(entropia de estilos={h_styles:.2f}, combinada={h_combined:.2f}, únicos={len(set(styles))})."
                ),
                suggestion=(
                    "Se fizer sentido musical, varie estilos (ex.: filter_sweep, echo_out, eq_blend, "
                    "loop_out_blend, riser_drop_swap, drop_swap) e use stem_mode='drum_swap' para "
                    "dar dinâmica de DJ ao vivo."
                ),
            ))

    avg_harm = float(np.mean(harm_scores)) if harm_scores else 1.0
    avg_bpm = float(np.mean(bpm_scores)) if bpm_scores else 1.0
    avg_tr = float(np.mean(tr_scores)) if tr_scores else 92.0

    # Score de alinhamento e higiene das faixas (0..100)
    track_issue_codes_by_target: dict[str, set[str]] = {}
    for iss in issues:
        if iss.target.startswith("track:"):
            track_issue_codes_by_target.setdefault(iss.target, set()).add(iss.code)

    track_hygiene = 100.0
    for ta in track_audits:
        t_codes = track_issue_codes_by_target.get(f"track:{ta.id}", set())
        if not ta.cue_in_bar_aligned and ta.index > 0:
            track_hygiene -= 5.0
        if not ta.cue_out_bar_aligned and ta.index < n_tracks - 1:
            track_hygiene -= 5.0
        if not ta.fx_in_solo_bounds:
            track_hygiene -= 6.0
        if "SOLO_STOP_FX" in t_codes:
            track_hygiene -= 5.0
        if "SOLO_FX_OVERLAP" in t_codes:
            track_hygiene -= 4.0
        if "CUT_NOT_BAR_ALIGNED" in t_codes:
            track_hygiene -= 3.0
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


def detect_post_stop_leakage(audio_after_stop: np.ndarray, threshold_db: float = -60.0) -> tuple[bool, float]:
    """Verifica se há vazamento residual de áudio após o ponto de parada (`vinyl_brake`/`backspin`)."""
    db = _rms_db(audio_after_stop)
    return db > threshold_db, round(db, 2)


def _interpolated_lufs_diffs(
    curve_tr: np.ndarray,
    ref_a: float,
    ref_b: float,
) -> np.ndarray:
    if len(curve_tr) == 0:
        return np.zeros(1, dtype=np.float64)
    if len(curve_tr) == 1:
        ref = 0.5 * (ref_a + ref_b)
        return np.array([float(curve_tr[0]) - ref], dtype=np.float64)
    u = np.linspace(0.0, 1.0, len(curve_tr), dtype=np.float64)
    ref = (1.0 - u) * float(ref_a) + u * float(ref_b)
    return curve_tr.astype(np.float64) - ref


def check_post_render_failures(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    *,
    tr_core: np.ndarray | None = None,
    sr: int | None = None,
    low_band_surge_db: float = 0.0,
    isolated_a_post_stop: np.ndarray | None = None,
    deck_b_post_stop: np.ndarray | None = None,
    stop_sample: int | None = None,
) -> list[PostRenderFailure]:
    """Verificador determinístico pós-render (`DJustify` 2026) para falhas acústicas críticas:
    (a) vazamento pós-freio/backspin, (b) truncamento vocal na borda de loop,
    (c) choque vocal simultâneo sustentado (> 2.0 s), (d) acúmulo excessivo de sub-grave.
    """
    tr = plan.transitions[transition_index]
    ea = plan.tracks[transition_index]
    eb = plan.tracks[transition_index + 1]
    ana_a = _lookup_analysis(ea, analyses, base_dir=base_dir)
    ana_b = _lookup_analysis(eb, analyses, base_dir=base_dir)
    eff_sr = sr or plan.master.sample_rate
    failures: list[PostRenderFailure] = []

    # (a) Vazamento pós-stop em vinyl_brake_cut / backspin_cut
    if tr.style in ("vinyl_brake_cut", "backspin_cut"):
        expected_fx = "vinyl_brake" if tr.style == "vinyl_brake_cut" else "backspin"
        if tr.fx_out is None or tr.fx_out.kind != expected_fx:
            failures.append(PostRenderFailure(
                code="POST_STOP_LEAKAGE",
                severity="critical",
                message=(
                    f"Estilo '{tr.style}' na transição #{transition_index} sem fx_out='{expected_fx}': "
                    "áudio seco de A vaza após o corte."
                ),
                details={"expected_fx": expected_fx},
            ))
        elif isolated_a_post_stop is not None:
            leaked, leak_db = detect_post_stop_leakage(isolated_a_post_stop, threshold_db=-60.0)
            if leaked:
                failures.append(PostRenderFailure(
                    code="POST_STOP_LEAKAGE",
                    severity="critical",
                    message=(
                        f"Vazamento de Deck A pós-stop detectado ({leak_db:.1f} dBFS > -60 dBFS) "
                        f"em '{tr.style}'."
                    ),
                    details={"leak_db": leak_db},
                ))
        elif (
            tr_core is not None
            and stop_sample is not None
            and stop_sample < tr_core.shape[1]
            and deck_b_post_stop is not None
            and _rms_db(deck_b_post_stop) < -65.0
        ):
            leaked, leak_db = detect_post_stop_leakage(tr_core[:, stop_sample:], threshold_db=-60.0)
            if leaked:
                failures.append(PostRenderFailure(
                    code="POST_STOP_LEAKAGE",
                    severity="critical",
                    message=(
                        f"Vazamento pós-stop detectado no áudio renderizado ({leak_db:.1f} dBFS) "
                        f"após fim de '{tr.fx_out.kind}'."
                    ),
                    details={"leak_db": leak_db},
                ))

    # (b) Truncamento de frase/sílaba vocal nas bordas de loop_a / loop_b
    for role, lp, ana in (("loop_a", tr.loop_a, ana_a), ("loop_b", tr.loop_b, ana_b)):
        if lp is None or ana is None or len(ana.profile) == 0:
            continue
        s_b = max(0, min(len(ana.profile) - 1, int(round(lp.at_beat))))
        l_b = max(1, min(len(ana.profile) - s_b, int(round(lp.length_beats))))
        vbc = vocal_boundary_cleanliness(ana.profile, s_b, l_b)
        v_start = float(ana.profile.vocal_activity[s_b])
        v_end = float(ana.profile.vocal_activity[s_b + l_b - 1])
        if vbc < 0.50 or max(v_start, v_end) > 0.35:
            failures.append(PostRenderFailure(
                code="VOCAL_LOOP_TRUNCATION",
                severity="warning",
                message=(
                    f"Truncamento vocal na borda de {role} [{s_b}..{s_b + l_b}] "
                    f"(cleanliness={vbc:.2f}, bordas={v_start:.2f}/{v_end:.2f})."
                ),
                details={"role": role, "vbc": round(vbc, 3), "at_beat": s_b, "length_beats": l_b},
            ))

    # (c) Choque dual-vocal sustentado (> 2.0 s)
    if ana_a is not None and ana_b is not None:
        pa = ana_a.profile.slice_beats(ea.cue_out - tr.beats, ea.cue_out)
        pb = ana_b.profile.slice_beats(eb.cue_in, eb.cue_in + tr.beats)
        curves = tr.curves or AutomationCurves.equal_power(33)
        u_grid = np.asarray(curves.u, dtype=np.float64)
        u_beats = np.linspace(0.0, 1.0, tr.beats, dtype=np.float64)
        ga_eff = np.interp(u_beats, u_grid, np.asarray(curves.gain_a) * np.asarray(curves.eq_a_mid))
        gb_eff = np.interp(u_beats, u_grid, np.asarray(curves.gain_b) * np.asarray(curves.eq_b_mid))
        va = pa.vocal_activity.astype(np.float64) * ga_eff
        vb = pb.vocal_activity.astype(np.float64) * gb_eff
        if tr.use_stems and tr.stem_mode == "vocal_duck_a":
            va = va * 0.15
        elif tr.use_stems and tr.stem_mode == "vocal_bridge_a":
            vb = np.where(u_beats < 0.78, vb * 0.20, vb)
            va = np.where(u_beats >= 0.65, va * 0.15, va)
        elif tr.use_stems and tr.stem_mode == "vocal_mashup_a":
            # A voz de A passa por fora dos faders e sai no último compasso; se B também canta ali,
            # o render encerra A na 1ª metade do último compasso e sobe B na 2ª para evitar choque dual-vocal.
            bpb = float(max(1, ana_a.grid.beats_per_bar))
            beat_idx = np.arange(tr.beats, dtype=np.float64)
            exit_start = max(0.0, float(tr.beats) - bpb)
            b_sings_in_exit = bool(np.any(pb.vocal_activity[int(exit_start) :] > 0.30))
            if b_sings_in_exit:
                half = 0.5 * bpb
                va = pa.vocal_activity.astype(np.float64) * np.clip((exit_start + half - beat_idx) / half, 0.0, 1.0)
                vb = vb * np.clip((beat_idx - (exit_start + half)) / half, 0.0, 1.0)
            else:
                va = pa.vocal_activity.astype(np.float64) * np.clip((float(tr.beats) - beat_idx) / bpb, 0.0, 1.0)
                vb = vb * np.clip((beat_idx - exit_start) / bpb, 0.0, 1.0)
        avg_bpm = 0.5 * (ea.bpm + eb.bpm)
        beat_sec = (
            (tr_core.shape[1] / float(eff_sr)) / float(max(1, tr.beats))
            if tr_core is not None and tr_core.shape[1] > 0
            else (60.0 / max(40.0, avg_bpm))
        )
        clash_beats = int(np.sum((va > 0.30) & (vb > 0.30)))
        clash_sec = float(clash_beats) * beat_sec
        if clash_sec > 2.0:
            failures.append(PostRenderFailure(
                code="DUAL_VOCAL_CLASH",
                severity="critical" if clash_sec > 4.0 else "warning",
                message=(
                    f"Choque dual-vocal sustentado por {clash_sec:.2f}s (> 2.0s) "
                    f"na transição #{transition_index}."
                ),
                details={"clash_seconds": round(clash_sec, 2)},
            ))

    # (d) Acúmulo excessivo de sub-grave
    if low_band_surge_db > 2.2:
        failures.append(PostRenderFailure(
            code="EXCESSIVE_SUB_BASS_SURGE",
            severity="warning",
            message=f"Reforço físico excessivo de sub-graves (+{low_band_surge_db:.1f} dB <250Hz).",
            details={"low_band_surge_db": round(float(low_band_surge_db), 2)},
        ))

    return failures


def verify_post_render_transition(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
    *,
    render_audio: bool = True,
) -> tuple[AudioTransitionAudit | None, list[PostRenderFailure]]:
    """Executa auditoria pós-render completa e retorna `(audio_audit, post_render_failures)`."""
    if render_audio:
        aud = audit_rendered_transition(
            plan, transition_index, analyses=analyses, base_dir=base_dir, stem_cache_dir=stem_cache_dir,
        )
        failures = check_post_render_failures(
            plan,
            transition_index,
            analyses=analyses,
            base_dir=base_dir,
            low_band_surge_db=aud.low_band_surge_db,
        )
        return aud, failures
    failures = check_post_render_failures(
        plan, transition_index, analyses=analyses, base_dir=base_dir, low_band_surge_db=0.0,
    )
    return None, failures


def repair_transition_post_render(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    *,
    failures: Sequence[PostRenderFailure] | None = None,
    ddsp_steps: int = 80,
) -> tuple[MixPlan, list[str]]:
    """Aplica reparo determinístico para falhas detectadas pós-render (`DJustify` 2026)."""
    if failures is None:
        failures = check_post_render_failures(plan, transition_index, analyses=analyses, base_dir=base_dir)
    if not failures:
        return plan, []

    repaired = copy.deepcopy(plan)
    tr = repaired.transitions[transition_index]
    ea = repaired.tracks[transition_index]
    eb = repaired.tracks[transition_index + 1]
    ana_a = _lookup_analysis(ea, analyses, base_dir=base_dir)
    ana_b = _lookup_analysis(eb, analyses, base_dir=base_dir)

    new_style = tr.style
    new_use_stems = tr.use_stems
    new_stem_mode = tr.stem_mode
    new_fx_out = tr.fx_out
    new_loop_a = tr.loop_a
    new_loop_b = tr.loop_b
    new_curves = tr.curves
    actions: list[str] = []
    need_reopt = False
    codes = {f.code for f in failures}

    # (a) Reparo de vazamento pós-stop: força fx_out de parada e zera gain_a pós-stop
    if "POST_STOP_LEAKAGE" in codes and tr.style in ("vinyl_brake_cut", "backspin_cut"):
        stop_len = min(2.0, max(1.0, tr.beats * 0.25))
        kind = "vinyl_brake" if tr.style == "vinyl_brake_cut" else "backspin"
        params = {"curve_power": 2.2} if kind == "vinyl_brake" else {"speed_end": 5.5, "curve_power": 2.2}
        new_fx_out = EffectSpec(
            kind=kind,  # type: ignore[arg-type]
            at_beat=float(max(0.0, tr.beats * 0.5 - stop_len)),
            duration_beats=float(stop_len),
            params=params,
        )
        actions.append(f"Configurado fx_out='{kind}' com corte limpo")
        need_reopt = True

    # (b) Reparo de truncamento vocal nas bordas de loop: desloca loop/cue para compasso livre de vocal
    if "VOCAL_LOOP_TRUNCATION" in codes:
        if new_loop_a is not None and ana_a is not None:
            l_len = max(4, int(round(new_loop_a.length_beats)))
            bpb_a = max(1, ana_a.grid.beats_per_bar)
            best_b: int | None = None
            best_vbc = 0.0
            lo_b = max(ea.cue_in, ea.cue_out - tr.beats - bpb_a * 4)
            hi_b = max(ea.cue_in, ea.cue_out - l_len)
            for b in range(lo_b, hi_b + 1, bpb_a):
                if b < ea.cue_in or b + l_len > ea.cue_out:
                    continue
                vbc = vocal_boundary_cleanliness(ana_a.profile, b, l_len)
                v_mean = float(np.mean(ana_a.profile.vocal_activity[b : b + l_len]))
                if vbc >= 0.55 and v_mean < 0.30 and vbc > best_vbc:
                    best_vbc = vbc
                    best_b = b
            if best_b is not None:
                new_loop_a = LoopSpec(
                    at_beat=float(best_b),
                    length_beats=float(l_len),
                    repeats=new_loop_a.repeats,
                    mode=new_loop_a.mode,
                    role="loop_out",
                    params=dict(new_loop_a.params),
                )
                actions.append(f"Deslocado loop_a para batida {best_b} livre de vocal (vbc={best_vbc:.2f})")
            else:
                fallback_a = find_best_loop_out(ana_a, ea.cue_out, tr.beats, creativity=repaired.master.creativity)
                if fallback_a is not None and vocal_boundary_cleanliness(
                    ana_a.profile, int(round(fallback_a.at_beat)), int(round(fallback_a.length_beats)),
                ) >= 0.55:
                    new_loop_a = fallback_a
                    actions.append(f"Substituído loop_a por candidato limpo em {int(round(fallback_a.at_beat))}")
                else:
                    new_loop_a = None
                    if new_style == "loop_out_blend" and new_loop_b is None:
                        new_style = "bass_swap"
                    actions.append("Removido loop_a por corte vocal na borda")
            need_reopt = True

        if new_loop_b is not None and ana_b is not None:
            l_len_b = max(4, int(round(new_loop_b.length_beats)))
            bpb_b = max(1, ana_b.grid.beats_per_bar)
            best_b_in: int | None = None
            best_vbc_b = 0.0
            max_cue_in_shift = min(eb.cue_out - tr.beats - 4, eb.cue_in + bpb_b * 4)
            for b in range(eb.cue_in, max(eb.cue_in, max_cue_in_shift) + 1, bpb_b):
                if b + l_len_b > len(ana_b.profile):
                    continue
                vbc_b = vocal_boundary_cleanliness(ana_b.profile, b, l_len_b)
                if vbc_b >= 0.55 and vbc_b > best_vbc_b:
                    best_vbc_b = vbc_b
                    best_b_in = b
            if best_b_in is not None and best_b_in != int(round(new_loop_b.at_beat)):
                repaired.tracks[transition_index + 1] = TrackEntry(
                    id=eb.id, file=eb.file, bpm=eb.bpm, key=eb.key, lufs=eb.lufs,
                    cue_in=best_b_in, cue_out=eb.cue_out, analysis=eb.analysis,
                    pitch_shift_semitones=eb.pitch_shift_semitones, gain_db=eb.gain_db,
                    fx=eb.fx, loops=eb.loops, cuts=eb.cuts,
                )
                eb = repaired.tracks[transition_index + 1]
                new_loop_b = LoopSpec(
                    at_beat=float(best_b_in),
                    length_beats=float(l_len_b),
                    repeats=new_loop_b.repeats,
                    mode=new_loop_b.mode,
                    role="loop_in",
                    params=dict(new_loop_b.params),
                )
                actions.append(f"Deslocado cue_in/loop_b para batida {best_b_in} livre de vocal")
            else:
                new_loop_b = None
                if new_style == "loop_out_blend" and new_loop_a is None:
                    new_style = "bass_swap"
                actions.append("Removido loop_b para evitar truncamento vocal")
            need_reopt = True

    # (c) Reparo de choque dual-vocal (> 2.0 s): habilita stem vocal_duck_a
    if "DUAL_VOCAL_CLASH" in codes:
        new_use_stems = True
        new_stem_mode = "vocal_duck_a"
        actions.append("Ativado stem_mode='vocal_duck_a' para eliminar choque vocal > 2.0 s")
        need_reopt = True

    # (d) Reparo de excesso de sub-grave: muda eq_blend/crossfade -> bass_swap e re-otimiza DDSP
    if "EXCESSIVE_SUB_BASS_SURGE" in codes:
        if new_style in ("eq_blend", "crossfade"):
            new_style = "bass_swap"
        actions.append("Re-otimizado DDSP com troca limpa de sub-graves")
        need_reopt = True

    if need_reopt and ana_a is not None and ana_b is not None:
        ka = MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones)
        kb = MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones)
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)
        b_scale = resolve_tempo_scale(ea.bpm, eb.bpm)
        new_curves, _ = optimize_transition_ddsp(
            ana_a.profile,
            ana_b.profile,
            cue_out_a=ea.cue_out,
            cue_in_b=eb.cue_in,
            n_beats=tr.beats,
            style=new_style,
            bpm_a=ea.bpm,
            bpm_b=eb.bpm,
            camelot_score=hm.score,
            steps=max(40, ddsp_steps),
            loop_a=new_loop_a,
            loop_b=new_loop_b,
            stem_mode=new_stem_mode,
            b_scale=b_scale,
            fx_out=new_fx_out,
            fx_in=tr.fx_in,
        )
        if "POST_STOP_LEAKAGE" in codes and new_fx_out is not None and new_curves is not None:
            stop_u = (new_fx_out.at_beat + new_fx_out.duration_beats) / max(1.0, float(tr.beats))
            u_arr = np.asarray(new_curves.u)
            ga_arr = np.where(u_arr >= stop_u, 0.0, np.asarray(new_curves.gain_a))
            new_curves = AutomationCurves(
                u=new_curves.u,
                gain_a=tuple(float(x) for x in ga_arr),
                gain_b=new_curves.gain_b,
                eq_a_low=new_curves.eq_a_low,
                eq_a_mid=new_curves.eq_a_mid,
                eq_a_high=new_curves.eq_a_high,
                eq_b_low=new_curves.eq_b_low,
                eq_b_mid=new_curves.eq_b_mid,
                eq_b_high=new_curves.eq_b_high,
                filter_a_knob=new_curves.filter_a_knob,
                filter_b_knob=new_curves.filter_b_knob,
                fx_a_wet=new_curves.fx_a_wet,
                fx_b_wet=new_curves.fx_b_wet,
            )

    repaired.transitions[transition_index] = TransitionSpec(
        from_id=tr.from_id,
        to_id=tr.to_id,
        style=new_style,
        beats=tr.beats,
        tempo_ramp=tr.tempo_ramp,
        use_stems=new_use_stems,
        stem_mode=new_stem_mode,  # type: ignore[arg-type]
        fx_out=new_fx_out,
        fx_in=tr.fx_in,
        loop_a=new_loop_a,
        loop_b=new_loop_b,
        curves=new_curves,
        metrics=dict(tr.metrics),
    )
    repaired.validate()
    return repaired, actions


@dataclass(frozen=True)
class TrackAudioClip:
    """Trecho curto de uma faixa da biblioteca codificado para escuta multimodal na composição."""

    alias: str
    name: str
    start_seconds: float
    duration_seconds: float
    section: str
    data: bytes
    mime_type: str
    filename: str
    description: str


@dataclass(frozen=True)
class TransitionAudioClip:
    """Clipe de áudio renderizado de uma transição (solo A + virada + solo B) pronto para escuta multimodal."""

    transition_index: int
    from_id: str
    to_id: str
    from_name: str
    to_name: str
    style: str
    beats: int
    duration_seconds: float
    lead_in_seconds: float
    transition_seconds: float
    lead_out_seconds: float
    data: bytes
    mime_type: str
    filename: str
    description: str


def _render_transition_context(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
    *,
    lead_seconds: float = 2.5,
) -> dict[str, Any]:
    """Renderiza uma transição isolada com contexto curto antes/depois (sem renderizar o set inteiro)."""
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

    lead_sec = float(max(0.5, min(6.0, lead_seconds)))
    margin_a = max(4.0, lead_sec + 1.5) + 10.0 * grid_a.period
    margin_b = max(4.0, lead_sec + 1.5) + 10.0 * grid_b.period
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
    return {
        "sr": sr,
        "tr": tr,
        "ea": ea,
        "eb": eb,
        "deck_b": deck_b,
        "grid_b": grid_b,
        "rtr": rtr,
        "before_audio": before_audio,
        "tr_core": tr_core,
        "after_audio": after_audio,
        "full": full,
    }


def encode_audio_for_llm(
    audio: np.ndarray,
    sr: int,
    *,
    prefer_mp3: bool = True,
    bitrate: str = "128k",
) -> tuple[bytes, str, str]:
    """Codifica áudio estéreo para anexo `types.Audio` (MP3 128 kbps via ffmpeg ou WAV 22.05 kHz PCM16)."""
    stereo = ensure_stereo(audio).astype(np.float32, copy=True)
    if stereo.shape[1] == 0:
        stereo = np.zeros((2, max(1, int(0.1 * sr))), dtype=np.float32)

    # Limiter true-peak e micro-fade nas extremidades para audição limpa sem cliques
    limited = true_peak_limiter(stereo, sr, ceiling_db=-1.0)
    fade = min(max(32, int(round(0.12 * sr))), limited.shape[1] // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[None, :]
        limited[:, :fade] *= ramp
        limited[:, -fade:] *= ramp[:, ::-1]

    ffmpeg = shutil.which("ffmpeg") if prefer_mp3 else None
    if ffmpeg:
        try:
            with tempfile.TemporaryDirectory(prefix="automix_llm_audio_") as tmp:
                wav_path = Path(tmp) / "clip.wav"
                mp3_path = Path(tmp) / "clip.mp3"
                sf.write(str(wav_path), limited.T, sr, subtype="PCM_16")
                proc = subprocess.run(
                    [
                        ffmpeg, "-y", "-v", "error",
                        "-i", str(wav_path),
                        "-codec:a", "libmp3lame",
                        "-b:a", bitrate,
                        "-ar", str(sr),
                        str(mp3_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                if proc.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 0:
                    return mp3_path.read_bytes(), "audio/mp3", ".mp3"
        except Exception:
            pass

    # Fallback portátil offline sem ffmpeg: WAV 22.05 kHz estéreo 16-bit (metade do peso de 44.1 kHz)
    target_sr = sr
    out_audio = limited
    if sr > 22050:
        g = math.gcd(22050, sr)
        out_audio = signal.resample_poly(limited, 22050 // g, sr // g, axis=1).astype(np.float32)
        target_sr = 22050
    buf = io.BytesIO()
    sf.write(buf, np.clip(out_audio, -1.0, 1.0).T, target_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav", ".wav"


def render_transition_audio_clip(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
    *,
    lead_seconds: float = 2.5,
    prefer_mp3: bool = True,
) -> TransitionAudioClip:
    """Renderiza e codifica o áudio real de uma transição (solo A + virada + solo B) para o Gemini ouvir."""
    ctx = _render_transition_context(
        plan,
        transition_index,
        analyses=analyses,
        base_dir=base_dir,
        stem_cache_dir=stem_cache_dir,
        lead_seconds=lead_seconds,
    )
    sr = int(ctx["sr"])
    tr: TransitionSpec = ctx["tr"]
    ea: TrackEntry = ctx["ea"]
    eb: TrackEntry = ctx["eb"]
    full: np.ndarray = ctx["full"]
    before_audio: np.ndarray = ctx["before_audio"]
    tr_core: np.ndarray = ctx["tr_core"]
    after_audio: np.ndarray = ctx["after_audio"]

    data, mime_type, ext = encode_audio_for_llm(full, sr, prefer_mp3=prefer_mp3)
    lead_in_sec = round(before_audio.shape[1] / float(sr), 2)
    tr_sec = round(tr_core.shape[1] / float(sr), 2)
    lead_out_sec = round(after_audio.shape[1] / float(sr), 2)
    total_sec = round(full.shape[1] / float(sr), 2)

    from_name = Path(ea.file).stem
    to_name = Path(eb.file).stem
    filename = f"transition_{transition_index:02d}_{tr.from_id}_to_{tr.to_id}{ext}"
    tr_end_mark = round(min(total_sec, lead_in_sec + tr_sec), 1)
    description = (
        f"Transição #{transition_index} ({tr.from_id} '{from_name}' → {tr.to_id} '{to_name}' | "
        f"{tr.style}, {tr.beats} batidas): 0.0–{lead_in_sec:.1f}s solo A, "
        f"{lead_in_sec:.1f}–{tr_end_mark:.1f}s virada, {tr_end_mark:.1f}–{total_sec:.1f}s solo B."
    )
    return TransitionAudioClip(
        transition_index=transition_index,
        from_id=tr.from_id,
        to_id=tr.to_id,
        from_name=from_name,
        to_name=to_name,
        style=tr.style,
        beats=tr.beats,
        duration_seconds=total_sec,
        lead_in_seconds=lead_in_sec,
        transition_seconds=tr_sec,
        lead_out_seconds=lead_out_sec,
        data=data,
        mime_type=mime_type,
        filename=filename,
        description=description,
    )


def render_plan_transition_audios(
    plan: MixPlan,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
    *,
    lead_seconds: float = 2.5,
    max_clips: int = 8,
    max_total_bytes: int = 12 * 1024 * 1024,
    priority_indices: Sequence[int] | None = None,
    prefer_mp3: bool = True,
    should_cancel: CancelCheck | None = None,
) -> list[TransitionAudioClip]:
    """Renderiza clipes de áudio das transições do plano respeitando orçamento de clipes e tamanho total."""
    n_tr = len(plan.transitions)
    if n_tr == 0:
        return []

    if priority_indices is not None:
        ordered = [i for i in priority_indices if 0 <= i < n_tr]
        for i in range(n_tr):
            if i not in ordered:
                ordered.append(i)
    else:
        ordered = list(range(n_tr))

    selected_indices = ordered[: max(1, int(max_clips))]
    clips: list[TransitionAudioClip] = []
    total_bytes = 0
    for idx in selected_indices:
        raise_if_cancelled(should_cancel)
        try:
            clip = render_transition_audio_clip(
                plan,
                idx,
                analyses=analyses,
                base_dir=base_dir,
                stem_cache_dir=stem_cache_dir,
                lead_seconds=lead_seconds,
                prefer_mp3=prefer_mp3,
            )
        except Exception:
            continue
        if clips and total_bytes + len(clip.data) > max_total_bytes:
            break
        clips.append(clip)
        total_bytes += len(clip.data)

    clips.sort(key=lambda c: c.transition_index)
    return clips


def render_track_preview_clip(
    analysis: TrackAnalysis,
    alias: str,
    *,
    base_dir: Path | None = None,
    at_beat: int | None = None,
    duration_seconds: float = 8.0,
    target_lufs: float = -14.0,
    prefer_mp3: bool = True,
) -> TrackAudioClip:
    """Recorta e codifica um trecho representativo de uma faixa (drop/highlight) para o compositor ouvir."""
    src_path = _resolve_path(analysis.file, base_dir)
    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"arquivo de áudio não encontrado para prévia: {src_path}")

    sr = 44100
    audio, _ = load_audio(src_path, sr=sr)
    total_sec = audio.shape[1] / float(sr)
    clip_dur = float(max(2.0, min(15.0, duration_seconds, total_sec)))

    if at_beat is not None:
        start_beat = max(0, min(len(analysis.grid) - 1, int(at_beat)))
    elif analysis.highlights:
        start_beat = int(analysis.highlights[0].start_beat)
    elif analysis.drop is not None:
        start_beat = max(0, int(analysis.drop) - 4)
    else:
        start_beat = max(0, len(analysis.grid) // 3)

    start_sec = float(analysis.grid.time(start_beat)) if len(analysis.grid) > 0 else 0.0
    start_sec = max(0.0, min(start_sec, max(0.0, total_sec - clip_dur)))
    i0 = int(round(start_sec * sr))
    i1 = min(audio.shape[1], max(i0 + int(0.5 * sr), int(round((start_sec + clip_dur) * sr))))
    seg = audio[:, i0:i1].copy()
    seg, _ = normalize_loudness(seg, sr, target_lufs=target_lufs)
    data, mime_type, ext = encode_audio_for_llm(seg, sr, prefer_mp3=prefer_mp3, bitrate="96k")

    actual_dur = round(seg.shape[1] / float(sr), 2)
    end_sec = round(start_sec + actual_dur, 1)
    section = _section_at_beat(analysis, start_beat)
    name = Path(analysis.file).stem
    safe_alias = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(alias))
    filename = f"track_{safe_alias}{ext}"
    description = (
        f"Faixa {alias} ('{name}' | {analysis.bpm:.1f} BPM, {analysis.key.camelot}): "
        f"trecho {start_sec:.1f}–{end_sec:.1f}s ({section})."
    )
    return TrackAudioClip(
        alias=alias,
        name=name,
        start_seconds=round(start_sec, 2),
        duration_seconds=actual_dur,
        section=section,
        data=data,
        mime_type=mime_type,
        filename=filename,
        description=description,
    )


def render_library_track_previews(
    aliases: dict[str, TrackAnalysis],
    *,
    base_dir: Path | None = None,
    max_clips: int = 8,
    duration_seconds: float = 8.0,
    max_total_bytes: int = 8 * 1024 * 1024,
    prefer_mp3: bool = True,
    should_cancel: CancelCheck | None = None,
) -> list[TrackAudioClip]:
    """Renderiza prévias curtas das músicas da biblioteca respeitando orçamento de clipes e tamanho."""
    clips: list[TrackAudioClip] = []
    total_bytes = 0
    for alias, ana in list(aliases.items())[: max(1, int(max_clips))]:
        raise_if_cancelled(should_cancel)
        try:
            clip = render_track_preview_clip(
                ana,
                alias,
                base_dir=base_dir,
                duration_seconds=duration_seconds,
                prefer_mp3=prefer_mp3,
            )
        except Exception:
            continue
        if clips and total_bytes + len(clip.data) > max_total_bytes:
            break
        clips.append(clip)
        total_bytes += len(clip.data)
    return clips


def audit_rendered_transition(
    plan: MixPlan,
    transition_index: int,
    analyses: dict[str, TrackAnalysis] | None = None,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = None,
) -> AudioTransitionAudit:
    """Renderiza a transição no motor DSP e mede LUFS Momentary/Short-Term, grave, kick e falhas."""
    ctx = _render_transition_context(
        plan,
        transition_index,
        analyses=analyses,
        base_dir=base_dir,
        stem_cache_dir=stem_cache_dir,
        lead_seconds=2.5,
    )
    sr = int(ctx["sr"])
    tr: TransitionSpec = ctx["tr"]
    eb: TrackEntry = ctx["eb"]
    deck_b: np.ndarray = ctx["deck_b"]
    grid_b: BeatGrid = ctx["grid_b"]
    rtr = ctx["rtr"]
    before_audio: np.ndarray = ctx["before_audio"]
    tr_core: np.ndarray = ctx["tr_core"]
    after_audio: np.ndarray = ctx["after_audio"]
    full: np.ndarray = ctx["full"]

    lufs_before = measure_lufs(before_audio, sr)
    lufs_during = measure_lufs(tr_core, sr)
    lufs_after = measure_lufs(after_audio, sr)
    tp_db = measure_true_peak_db(full, sr)

    # Curvas EBU Tech 3341 Momentary (400 ms) e Short-Term (3.0 s)
    mom_before = measure_momentary_lufs_curve(before_audio, sr, hop_s=0.05)
    mom_tr = measure_momentary_lufs_curve(tr_core, sr, hop_s=0.05)
    mom_after = measure_momentary_lufs_curve(after_audio, sr, hop_s=0.05)
    st_before = measure_short_term_lufs_curve(before_audio, sr, hop_s=0.1)
    st_tr = measure_short_term_lufs_curve(tr_core, sr, hop_s=0.1)
    st_after = measure_short_term_lufs_curve(after_audio, sr, hop_s=0.1)

    mom_ref_a = float(np.median(mom_before)) if len(mom_before) else lufs_before
    mom_ref_b = float(np.median(mom_after)) if len(mom_after) else lufs_after
    st_ref_a = float(np.median(st_before)) if len(st_before) else lufs_before
    st_ref_b = float(np.median(st_after)) if len(st_after) else lufs_after

    mom_diffs = _interpolated_lufs_diffs(mom_tr, mom_ref_a, mom_ref_b)
    st_diffs = _interpolated_lufs_diffs(st_tr, st_ref_a, st_ref_b)

    # Quarter RMS fallback / surge measurement
    rms_a = _rms_db(before_audio)
    rms_b = _rms_db(after_audio)
    q_len = max(1, tr_core.shape[1] // 4)
    diffs: list[float] = []
    for q in range(4):
        seg = tr_core[:, q * q_len : (q + 1) * q_len if q < 3 else tr_core.shape[1]]
        u = (q + 0.5) / 4.0
        ref_db = (1.0 - u) * rms_a + u * rms_b
        diffs.append(_rms_db(seg) - ref_db)

    mom_dip = min(0.0, float(np.min(mom_diffs)))
    st_dip = min(0.0, float(np.min(st_diffs))) if tr_core.shape[1] >= int(2.8 * sr) else min(0.0, min(diffs))
    is_drop_cut = tr.style in DROP_CUT_STYLES

    loudness_dip_db = round(mom_dip if is_drop_cut else st_dip, 2)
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
    if is_drop_cut:
        # Tolera respiro pré-drop (Momentary até -9.0 dB) sem falso alarme; só alerta em buraco extremo
        if mom_dip < -9.0:
            warnings.append(f"Queda Momentary extrema ({mom_dip:.1f} dB < -9.0 dB) em transição de corte/drop.")
        elif st_dip < -6.0:
            warnings.append(f"Queda Short-Term sustentada excessiva ({st_dip:.1f} dB) na virada.")
    else:
        if st_dip < -3.5:
            warnings.append(f"Queda audível sustentada de volume (Short-Term {st_dip:.1f} dB) no meio da virada.")

    if loudness_surge_db > 2.5:
        warnings.append(f"Acúmulo excessivo de volume (+{loudness_surge_db:.1f} dB) durante o overlap.")
    if tp_db > -0.2:
        warnings.append(f"Pico próximo de clipping antes do limiter master ({tp_db:+.1f} dBTP).")
    if rtr.a_seam_coherence < 0.72 or rtr.b_seam_coherence < 0.72:
        warnings.append(
            f"Coerência de emenda reduzida (A={rtr.a_seam_coherence:.2f}, B={rtr.b_seam_coherence:.2f})."
        )

    stop_sample = None
    deck_b_post = None
    if tr.fx_out is not None and tr.fx_out.kind in ("vinyl_brake", "backspin"):
        stop_sample = min(
            tr_core.shape[1],
            int(round(rtr.ramp.time(tr.fx_out.at_beat + tr.fx_out.duration_beats) * sr)) + int(round(0.015 * sr)),
        )
        b_i0 = max(0, int(round(grid_b.time(eb.cue_in) * sr)))
        b_i1 = min(deck_b.shape[1], b_i0 + max(0, tr_core.shape[1] - stop_sample))
        if b_i1 > b_i0:
            deck_b_post = deck_b[:, b_i0:b_i1]

    post_failures = check_post_render_failures(
        plan,
        transition_index,
        analyses=analyses,
        base_dir=base_dir,
        tr_core=tr_core,
        sr=sr,
        low_band_surge_db=low_band_surge_db,
        deck_b_post_stop=deck_b_post,
        stop_sample=stop_sample,
    )
    for pf in post_failures:
        warnings.append(pf.message)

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

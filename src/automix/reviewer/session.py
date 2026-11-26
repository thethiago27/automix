"""Sessão de edição segura do MixPlan controlada pelas ferramentas do agente revisor LLM.

Garante:
- Toda edição passa por `MixPlan.validate()` antes de ser confirmada;
- Toda alteração de transição/cue/ordem re-otimiza as curvas DDSP sobre os espectros reais;
- Histórico completo de snapshots (`revert_last_change`) e trilha auditável de métricas antes/depois.
"""

from __future__ import annotations

import copy
import importlib.util
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis import strong_weak_beat_alignment_score, vocal_boundary_cleanliness
from ..cancellation import CancelCheck, OperationCancelled, raise_if_cancelled
from ..domain import (
    EFFECT_KINDS,
    TRANSITION_STYLES,
    AutomationCurves,
    BeatCut,
    EffectSpec,
    LoopSpec,
    MixPlan,
    MusicalKey,
    RampCurve,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
    TransitionStyle,
    harmonic_compatibility,
    tiv_beatwise_similarity,
    tonnetz_distance,
)
from ..ml import evaluate_transition_curves, infer_acoustic_style_target, optimize_transition_ddsp
from ..planner.cue_selector import _track_drops, find_best_loop_in, find_best_loop_out, select_cue_pair
from ..planner.sequencer import effective_bpm_distance
from ..render import resolve_tempo_scale
from .audit import (
    SOLO_FORBIDDEN_FX_KINDS,
    SOLO_LAYERABLE_FX_KINDS,
    _lookup_analysis,
    _section_at_beat,
    audit_mix_plan,
    audit_rendered_transition,
    check_post_render_failures,
    repair_transition_post_render,
)
from .models import MixAudit, ReviewChange

VALID_RAMPS: tuple[str, ...] = ("constant", "linear", "s_curve")
VALID_STEM_MODES: tuple[str, ...] = ("none", "vocal_duck_a", "vocal_bridge_a", "drum_swap", "vocal_mashup_a")


def _demucs_available() -> bool:
    return (
        importlib.util.find_spec("demucs_mlx") is not None
        or importlib.util.find_spec("demucs") is not None
    )


def _clone_plan(plan: MixPlan) -> MixPlan:
    return copy.deepcopy(plan)


def default_fx_for_style(style: TransitionStyle, beats: int, camelot_score: float = 1.0) -> EffectSpec | None:
    tail_beats = 4.0 if beats >= 16 else 2.0
    if style == "echo_out":
        dur = float(min(8, max(2, beats // 2)))
        return EffectSpec(
            kind="echo_out",
            at_beat=float(max(0.0, beats - dur)),
            duration_beats=dur,
            params={
                "subdivision": 0.75,
                "feedback": 0.52,
                "wet_mix": 0.75,
                "dry_fade_start": 0.25,
                "tail_beats": tail_beats,
            },
        )
    if style == "filter_sweep":
        # A varredura de filtro é controlada pelas curvas DDSP (`filter_a_knob` / `filter_b_knob`),
        # sem empilhar um insert `fx_out="filter_sweep"` duplicado.
        return None
    if style == "vinyl_brake_cut":
        brake_len = float(min(2.0, max(1.0, beats * 0.25)))
        return EffectSpec(
            kind="vinyl_brake",
            at_beat=float(max(0.0, beats * 0.5 - brake_len)),
            duration_beats=brake_len,
            params={"curve_power": 2.2},
        )
    if style == "backspin_cut":
        spin_len = float(min(2.0, max(1.0, beats * 0.25)))
        return EffectSpec(
            kind="backspin",
            at_beat=float(max(0.0, beats * 0.5 - spin_len)),
            duration_beats=spin_len,
            params={"speed_end": 5.5, "curve_power": 2.2},
        )
    if style == "riser_drop_swap":
        riser_len = float(min(8, max(2, beats // 2)))
        return EffectSpec(
            kind="noise_riser",
            at_beat=float(max(0.0, beats * 0.5 - riser_len)),
            duration_beats=riser_len,
            params={"mode": "up", "start_hz": 260.0, "end_hz": 8400.0, "q": 2.6, "level": 0.28},
        )
    return None


def _parse_effect(raw: dict[str, Any], *, max_end: float | None = None, min_start: float = 0.0) -> EffectSpec:
    kind = str(raw.get("kind", ""))
    if kind not in EFFECT_KINDS:
        raise ValueError(f"efeito inválido: {kind!r} (opções: {', '.join(EFFECT_KINDS)})")
    at_beat = float(raw["at_beat"])
    dur = float(raw["duration_beats"])
    if dur <= 0:
        raise ValueError("duration_beats precisa ser > 0")
    if at_beat < min_start - 0.01:
        raise ValueError(f"at_beat ({at_beat}) menor que o mínimo permitido ({min_start})")
    if max_end is not None and at_beat + dur > max_end + 0.01:
        raise ValueError(f"efeito [{at_beat}..{at_beat + dur}] ultrapassa o limite ({max_end})")
    params = dict(raw.get("params") or {})
    return EffectSpec(kind=kind, at_beat=at_beat, duration_beats=dur, params=params)  # type: ignore[arg-type]


class ReviewSession:
    """Mantém o estado mutável do MixPlan durante a revisão agêntica e executa operações seguras."""

    def __init__(
        self,
        plan: MixPlan,
        analyses: dict[str, TrackAnalysis],
        *,
        base_dir: Path | None = None,
        ddsp_steps: int = 120,
        allow_reorder: bool = True,
        allow_audio_audit: bool = True,
        stem_cache_dir: Path | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> None:
        self.should_cancel = should_cancel
        self.initial_plan = _clone_plan(plan)
        self.plan = _clone_plan(plan)
        self.analyses = dict(analyses)
        self.base_dir = base_dir
        self.ddsp_steps = max(30, int(ddsp_steps))
        self.allow_reorder = allow_reorder
        self.allow_audio_audit = allow_audio_audit
        self.stem_cache_dir = stem_cache_dir

        self.initial_audit: MixAudit = audit_mix_plan(self.plan, self.analyses, base_dir=self.base_dir)
        self.current_audit: MixAudit = self.initial_audit
        self._history: list[tuple[MixPlan, MixAudit]] = []
        self.changes: list[ReviewChange] = []

    def _analysis_for(self, entry: TrackEntry) -> TrackAnalysis | None:
        return _lookup_analysis(entry, self.analyses, base_dir=self.base_dir)

    def _find_track_index(self, track_id: str) -> int:
        for i, t in enumerate(self.plan.tracks):
            if t.id == track_id:
                return i
        valid_ids = [t.id for t in self.plan.tracks]
        raise ValueError(f"faixa '{track_id}' não encontrada no roteiro (IDs válidos: {valid_ids})")

    def _reoptimize_transition_in_plan(
        self,
        plan: MixPlan,
        idx: int,
        *,
        steps: int | None = None,
    ) -> None:
        tr = plan.transitions[idx]
        ea = plan.tracks[idx]
        eb = plan.tracks[idx + 1]
        ana_a = self._analysis_for(ea)
        ana_b = self._analysis_for(eb)

        ka = MusicalKey.parse(ea.key).transpose(ea.pitch_shift_semitones)
        kb = MusicalKey.parse(eb.key).transpose(eb.pitch_shift_semitones)
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=False)

        if ana_a is not None and ana_b is not None:
            b_scale = resolve_tempo_scale(ea.bpm, eb.bpm)
            if b_scale == 0.5 and (len(ana_b.profile) < 4 or eb.cue_in + 2 * tr.beats > len(ana_b.profile)):
                b_scale = 1.0
            if tr.style != "crossfade" and tr.use_stems and tr.stem_mode == "vocal_mashup_a":
                # Mashup: os stems fazem a virada; as curvas abertas só são avaliadas, como no planner
                curves = AutomationCurves.stem_mashup_template(33)
                ddsp_m = evaluate_transition_curves(
                    ana_a.profile,
                    ana_b.profile,
                    cue_out_a=ea.cue_out,
                    cue_in_b=eb.cue_in,
                    n_beats=tr.beats,
                    curves=curves,
                    style=tr.style,
                    bpm_a=ea.bpm,
                    bpm_b=eb.bpm,
                    camelot_score=hm.score,
                    loop_a=tr.loop_a,
                    loop_b=tr.loop_b,
                    stem_mode=tr.stem_mode,
                    b_scale=b_scale,
                )
            else:
                curves, ddsp_m = optimize_transition_ddsp(
                    ana_a.profile,
                    ana_b.profile,
                    cue_out_a=ea.cue_out,
                    cue_in_b=eb.cue_in,
                    n_beats=tr.beats,
                    style=tr.style,
                    bpm_a=ea.bpm,
                    bpm_b=eb.bpm,
                    camelot_score=hm.score,
                    steps=steps or self.ddsp_steps,
                    should_cancel=self.should_cancel,
                    loop_a=tr.loop_a,
                    loop_b=tr.loop_b,
                    stem_mode=tr.stem_mode,
                    b_scale=b_scale,
                    fx_out=tr.fx_out,
                    fx_in=tr.fx_in,
                )
            pa = ana_a.profile.slice_beats(ea.cue_out - tr.beats, ea.cue_out)
            pb = ana_b.profile.slice_beats(eb.cue_in, eb.cue_in + tr.beats)
            voc_ov = float(np.mean(pa.vocal_activity * pb.vocal_activity))
            harm_clash = float(np.mean(tonnetz_distance(pa.chroma, pb.chroma)))
            metrics = {
                "camelot_compat": round(hm.score, 4),
                "vocal_overlap": round(voc_ov, 4),
                "harmonic_clash": round(harm_clash, 4),
                "ddsp_loss": round(float(ddsp_m["total"]), 4),
                "ddsp_bass_clash": round(float(ddsp_m["bass_clash"]), 4),
                "ddsp_loudness": round(float(ddsp_m.get("loudness", 0.0)), 4),
                "ddsp_vocal_clash": round(float(ddsp_m.get("vocal_clash", 0.0)), 4),
                "ddsp_improvement_pct": round(float(ddsp_m["improvement_pct"]), 2),
            }
        else:
            curves = (
                AutomationCurves.equal_power(33)
                if tr.style == "crossfade"
                else (
                    AutomationCurves.bass_swap_template(33)
                    if tr.style == "bass_swap"
                    else (tr.curves or AutomationCurves.equal_power(33))
                )
            )
            metrics = dict(tr.metrics)
            metrics["camelot_compat"] = round(hm.score, 4)

        plan.transitions[idx] = TransitionSpec(
            from_id=tr.from_id,
            to_id=tr.to_id,
            style=tr.style,
            beats=tr.beats,
            tempo_ramp=tr.tempo_ramp,
            use_stems=tr.use_stems,
            stem_mode=tr.stem_mode,
            fx_out=tr.fx_out,
            fx_in=tr.fx_in,
            loop_a=tr.loop_a,
            loop_b=tr.loop_b,
            curves=curves,
            metrics=metrics,
        )

    def _commit(
        self,
        candidate: MixPlan,
        *,
        tool: str,
        target: str,
        summary: str,
        reason: str,
        metrics_before: dict[str, Any],
        metrics_after: dict[str, Any],
        pair: tuple[str, str] | None = None,
        style_before: str | None = None,
        style_after: str | None = None,
        issue_codes: list[str] | None = None,
    ) -> dict[str, Any]:
        candidate.validate()
        new_audit = audit_mix_plan(candidate, self.analyses, base_dir=self.base_dir)
        prev_score = self.current_audit.overall_score
        self._history.append((self.plan, self.current_audit))
        self.plan = candidate
        self.current_audit = new_audit

        change = ReviewChange(
            step=len(self.changes) + 1,
            tool=tool,
            target=target,
            summary=summary,
            reason=reason,
            score_before=prev_score,
            score_after=new_audit.overall_score,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            pair=list(pair) if pair is not None else None,
            style_before=style_before,
            style_after=style_after,
            issue_codes=list(issue_codes or []),
        )
        self.changes.append(change)
        return {
            "ok": True,
            "summary": summary,
            "overall_score_before": prev_score,
            "overall_score_after": new_audit.overall_score,
            "score_delta": round(new_audit.overall_score - prev_score, 2),
            "remaining_critical": new_audit.critical_count,
            "remaining_warnings": new_audit.warning_count,
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
        }

    # --- Operações de Leitura / Inspeção ---

    def get_mix_audit(self) -> dict[str, Any]:
        return self.current_audit.model_dump()

    def inspect_track_structure(self, track_id: str) -> dict[str, Any]:
        idx = self._find_track_index(track_id)
        ta = self.current_audit.tracks[idx]
        entry = self.plan.tracks[idx]
        ana = self._analysis_for(entry)
        result = ta.model_dump()
        if ana is not None:
            result["drops"] = _track_drops(ana)
            result["hits"] = list(ana.hits[:24])
            result["phrase_boundaries_8bar"] = list(ana.grid.phrase_boundaries(8))
            result["key_name"] = ana.key.name
            result["key_confidence"] = round(float(ana.key_confidence), 3)
            if ana.phrase_boundaries:
                # Frases musicais reais detectadas pela Apple (batidas), melhores âncoras para cues
                result["phrase_boundaries_apple"] = list(ana.phrase_boundaries)
        return result

    def inspect_track_window(
        self,
        track_id: str,
        *,
        start_beat: int | None = None,
        end_beat: int | None = None,
    ) -> dict[str, Any]:
        """Analisa compasso a compasso um trecho da faixa (padrão: zona solo), incluindo voz, grave, bateria e drops."""
        try:
            idx = self._find_track_index(track_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        ta = self.current_audit.tracks[idx]
        entry = self.plan.tracks[idx]
        ana = self._analysis_for(entry)
        if ana is None or len(ana.profile) == 0:
            return {
                "ok": True,
                "track_id": entry.id,
                "solo_bounds": [ta.solo_start_beat, ta.solo_end_beat],
                "track": ta.model_dump(),
                "note": "Análise espectral detalhada indisponível para esta faixa.",
            }

        n_total = len(ana.profile)
        b_start = ta.solo_start_beat if start_beat is None else int(start_beat)
        b_end = ta.solo_end_beat if end_beat is None else int(end_beat)
        if start_beat is None and end_beat is None and b_end <= b_start:
            b_start = max(0, min(entry.cue_in, n_total - 1))
            b_end = max(b_start + 1, min(entry.cue_out, n_total))

        if b_start < 0 or b_end > n_total or b_end <= b_start:
            return {
                "ok": False,
                "error": (
                    f"janela [{b_start}..{b_end}] fora dos limites de {entry.id} "
                    f"(0..{n_total}, solo=[{ta.solo_start_beat}..{ta.solo_end_beat}])"
                ),
            }

        truncated = False
        if end_beat is None and b_end - b_start > 128:
            b_end = b_start + 128
            truncated = True
        elif b_end - b_start > 160:
            return {
                "ok": False,
                "error": f"janela solicitada ({b_end - b_start} batidas) excede o máximo de 160 batidas por consulta.",
            }

        prof = ana.profile.slice_beats(b_start, b_end)
        e_norm = ana.profile.energy_normalized()[b_start:b_end]
        bpb = max(1, ana.grid.beats_per_bar)
        has_lufs_st = len(ana.loudness_short_term) == n_total
        span = b_end - b_start

        bars: list[dict[str, Any]] = []
        for rel0 in range(0, span, bpb):
            rel1 = min(span, rel0 + bpb)
            abs0 = b_start + rel0
            abs1 = b_start + rel1
            bar_item: dict[str, Any] = {
                "bar": rel0 // bpb + 1,
                "beats": f"{abs0}-{abs1}",
                "section": _section_at_beat(ana, abs0),
                "energy": round(float(np.mean(e_norm[rel0:rel1])), 2),
                "low_db": round(float(np.mean(prof.low_db[rel0:rel1])), 1),
                "vocal": round(float(np.mean(prof.vocal_activity[rel0:rel1])), 2),
                "vocal_clean_bounds": round(
                    float(vocal_boundary_cleanliness(ana.profile, abs0, max(1, abs1 - abs0))), 2,
                ),
                "perc": round(float(np.mean(prof.percussive_ratio[rel0:rel1])), 2),
            }
            if has_lufs_st:
                bar_item["lufs_st"] = round(float(ana.local_lufs_at_range(abs0, abs1)), 1)
            if ana.has_instrument_activity:
                d_m = ana.instrument_mean("drum", abs0, abs1)
                bs_m = ana.instrument_mean("bass", abs0, abs1)
                if d_m is not None:
                    bar_item["drum"] = round(float(d_m), 2)
                if bs_m is not None:
                    bar_item["bass"] = round(float(bs_m), 2)
            p_m = ana.pace_intensity_at_range(abs0, abs1)
            if p_m is not None:
                bar_item["pace"] = round(float(p_m), 2)
            bars.append(bar_item)

        all_drops = _track_drops(ana)
        phrases_src = ana.phrase_boundaries if ana.phrase_boundaries else ana.grid.phrase_boundaries(8)
        return {
            "ok": True,
            "track_id": entry.id,
            "solo_bounds": [ta.solo_start_beat, ta.solo_end_beat],
            "window": {
                "start_beat": b_start,
                "end_beat": b_end,
                "beats": span,
                "truncated": truncated,
            },
            "events_in_window": {
                "drops": [d for d in all_drops if b_start <= d <= b_end],
                "risers": [[r0, r1] for r0, r1 in ana.risers if not (r1 <= b_start or r0 >= b_end)],
                "hits": [h for h in ana.hits if b_start <= h <= b_end][:16],
                "phrase_boundaries": [pb for pb in phrases_src if b_start <= pb <= b_end],
                "active_solo_fx": [
                    f.to_dict() for f in entry.fx
                    if not (f.at_beat + f.duration_beats <= b_start or f.at_beat >= b_end)
                ],
                "active_solo_loops": [
                    lp.to_dict() for lp in entry.loops
                    if not (lp.at_beat + lp.length_beats <= b_start or lp.at_beat >= b_end)
                ],
                "active_cuts": [
                    c.to_dict() for c in entry.cuts
                    if not (c.end_beat <= b_start or c.start_beat >= b_end)
                ],
            },
            "bars": bars,
        }

    def inspect_transition_window(
        self,
        transition_index: int,
        *,
        cue_out_a: int | None = None,
        cue_in_b: int | None = None,
        beats: int | None = None,
    ) -> dict[str, Any]:
        if not (0 <= transition_index < len(self.plan.transitions)):
            return {"ok": False, "error": f"índice de transição inválido: {transition_index}"}

        tr = self.plan.transitions[transition_index]
        ea = self.plan.tracks[transition_index]
        eb = self.plan.tracks[transition_index + 1]
        ana_a = self._analysis_for(ea)
        ana_b = self._analysis_for(eb)

        c_out = int(cue_out_a) if cue_out_a is not None else ea.cue_out
        c_in = int(cue_in_b) if cue_in_b is not None else eb.cue_in
        n_beats = int(beats) if beats is not None else tr.beats

        if ana_a is None or ana_b is None:
            return {
                "ok": True,
                "transition": self.current_audit.transitions[transition_index].model_dump(),
                "note": "Análise espectral detalhada indisponível para uma das faixas.",
            }

        if c_out - n_beats < 0 or c_out > len(ana_a.profile):
            return {
                "ok": False,
                "error": f"cue_out_a={c_out} com beats={n_beats} fora dos limites de {ea.id} (0..{len(ana_a.profile)})",
            }
        if c_in < 0 or c_in + n_beats > len(ana_b.profile):
            return {
                "ok": False,
                "error": f"cue_in_b={c_in} com beats={n_beats} fora dos limites de {eb.id} (0..{len(ana_b.profile)})",
            }

        pa = ana_a.profile.slice_beats(c_out - n_beats, c_out)
        pb = ana_b.profile.slice_beats(c_in, c_in + n_beats)
        td = tonnetz_distance(pa.chroma, pb.chroma)
        voc_ov = pa.vocal_activity * pb.vocal_activity

        # Presença real de bateria/baixo (Apple), alinhada às janelas; None sem esses dados
        inst: dict[str, np.ndarray] = {}
        if ana_a.has_instrument_activity and ana_b.has_instrument_activity:
            inst = {
                "drum_a": np.asarray(ana_a.drum_activity[c_out - n_beats : c_out], dtype=np.float64),
                "drum_b": np.asarray(ana_b.drum_activity[c_in : c_in + n_beats], dtype=np.float64),
                "bass_a": np.asarray(ana_a.bass_activity[c_out - n_beats : c_out], dtype=np.float64),
                "bass_b": np.asarray(ana_b.bass_activity[c_in : c_in + n_beats], dtype=np.float64),
            }

        # Agrupa por compassos de 4 batidas para leitura clara pelo LLM
        bpb = max(1, ana_a.grid.beats_per_bar)
        bars: list[dict[str, Any]] = []
        for start in range(0, n_beats, bpb):
            end = min(n_beats, start + bpb)
            extra = {k: round(float(np.mean(v[start:end])), 2) for k, v in inst.items() if len(v[start:end])}
            bars.append({
                **extra,
                "bar": start // bpb + 1,
                "beats": f"{start}-{end}",
                "low_a_db": round(float(np.mean(pa.low_db[start:end])), 1),
                "low_b_db": round(float(np.mean(pb.low_db[start:end])), 1),
                "vocal_a": round(float(np.mean(pa.vocal_activity[start:end])), 2),
                "vocal_b": round(float(np.mean(pb.vocal_activity[start:end])), 2),
                "vocal_overlap": round(float(np.mean(voc_ov[start:end])), 2),
                "tonnetz_clash": round(float(np.mean(td[start:end])), 2),
                "perc_a": round(float(np.mean(pa.percussive_ratio[start:end])), 2),
                "perc_b": round(float(np.mean(pb.percussive_ratio[start:end])), 2),
            })

        return {
            "ok": True,
            "transition_index": transition_index,
            "from_id": ea.id,
            "to_id": eb.id,
            "window": {"cue_out_a": c_out, "cue_in_b": c_in, "beats": n_beats},
            "summary": {
                "mean_vocal_a": round(float(np.mean(pa.vocal_activity)), 3),
                "mean_vocal_b": round(float(np.mean(pb.vocal_activity)), 3),
                "mean_vocal_overlap": round(float(np.mean(voc_ov)), 3),
                "mean_tonnetz_clash": round(float(np.mean(td)), 3),
                "cue_out_a_candidates": list(ana_a.cue_out_candidates[:6]),
                "cue_in_b_candidates": list(ana_b.cue_in_candidates[:6]),
            },
            "bars": bars,
            "current_audit": self.current_audit.transitions[transition_index].model_dump(),
        }

    # --- Operações de Correção / Mutação ---

    def update_transition(
        self,
        transition_index: int,
        *,
        reason: str,
        style: str | None = None,
        beats: int | None = None,
        tempo_ramp: str | None = None,
        use_stems: bool | None = None,
        stem_mode: str | None = None,
        fx_out: dict[str, Any] | None = None,
        fx_in: dict[str, Any] | None = None,
        loop_a: dict[str, Any] | None = None,
        loop_b: dict[str, Any] | None = None,
        clear_fx_out: bool = False,
        clear_fx_in: bool = False,
        clear_loop_a: bool = False,
        clear_loop_b: bool = False,
        reoptimize_ddsp: bool = True,
        ddsp_steps: int | None = None,
    ) -> dict[str, Any]:
        if not (0 <= transition_index < len(self.plan.transitions)):
            return {"ok": False, "error": f"índice de transição inválido: {transition_index}"}

        old_audit = self.current_audit.transitions[transition_index]
        candidate = _clone_plan(self.plan)
        old = candidate.transitions[transition_index]
        ea = candidate.tracks[transition_index]
        eb = candidate.tracks[transition_index + 1]

        new_style: TransitionStyle = old.style
        if style is not None:
            if style not in TRANSITION_STYLES:
                return {"ok": False, "error": f"estilo inválido: {style!r} (opções: {', '.join(TRANSITION_STYLES)})"}
            new_style = style  # type: ignore[assignment]

        new_beats = old.beats
        if beats is not None:
            max_b = min(ea.cue_out - ea.cue_in, eb.cue_out - eb.cue_in)
            if beats < 2 or beats > max_b:
                return {
                    "ok": False,
                    "error": f"beats={beats} fora do intervalo válido [2, {max_b}] para ({ea.id}->{eb.id}).",
                }
            new_beats = int(beats)

        new_ramp: RampCurve = old.tempo_ramp
        if tempo_ramp is not None:
            if tempo_ramp not in VALID_RAMPS:
                return {"ok": False, "error": f"tempo_ramp inválido: {tempo_ramp!r} (opções: {', '.join(VALID_RAMPS)})"}
            new_ramp = tempo_ramp  # type: ignore[assignment]

        new_use_stems = old.use_stems if use_stems is None else bool(use_stems)
        new_stem_mode = old.stem_mode
        if stem_mode is not None:
            if stem_mode not in VALID_STEM_MODES:
                opts_str = ", ".join(VALID_STEM_MODES)
                return {"ok": False, "error": f"stem_mode inválido: {stem_mode!r} (opções: {opts_str})"}
            new_stem_mode = stem_mode  # type: ignore[assignment]
            if new_stem_mode != "none" and use_stems is None:
                new_use_stems = True
        if not new_use_stems:
            new_stem_mode = "none"

        # Auto-coerência quando muda para stem_vocal_bridge, crossfade ou habilita use_stems com drum_swap
        if (
            style is not None
            and style != old.style
            and new_style == "crossfade"
            and use_stems is None
            and stem_mode is None
        ):
            new_use_stems = False
            new_stem_mode = "none"
        elif new_style == "stem_vocal_bridge" and not new_use_stems and use_stems is None:
            new_use_stems = True
            new_stem_mode = "vocal_bridge_a" if old_audit.vocal_b_mean < 0.20 else "vocal_duck_a"
        elif new_use_stems and new_stem_mode == "none" and stem_mode is None:
            ana_a_s = self._analysis_for(ea)
            ana_b_s = self._analysis_for(eb)
            if old_audit.vocal_overlap > 0.20:
                new_stem_mode = "vocal_duck_a" if old_audit.vocal_b_mean >= 0.20 else "vocal_bridge_a"
            elif ana_a_s is not None and ana_b_s is not None:
                pa_s = ana_a_s.profile.slice_beats(ea.cue_out - new_beats, ea.cue_out)
                pb_s = ana_b_s.profile.slice_beats(eb.cue_in, eb.cue_in + new_beats)
                tiv_s = float(np.mean(tiv_beatwise_similarity(pa_s.chroma, pb_s.chroma)))
                rhy_s = strong_weak_beat_alignment_score(
                    ana_a_s.profile, ana_b_s.profile, ea.cue_out, eb.cue_in, new_beats,
                )
                if tiv_s < 0.68 or old_audit.camelot_score < 0.72 or rhy_s < 0.62:
                    new_stem_mode = "drum_swap"

        # Gestão de fx_out / fx_in com auto-coerência quando o estilo muda
        new_fx_out = old.fx_out
        if clear_fx_out:
            new_fx_out = None
        elif fx_out is not None:
            try:
                new_fx_out = _parse_effect(fx_out, max_end=float(new_beats), min_start=0.0)
            except (ValueError, KeyError) as exc:
                return {"ok": False, "error": f"fx_out inválido: {exc}"}
        elif style is not None and style != old.style:
            if new_style == "crossfade":
                new_fx_out = None
            elif new_style in ("echo_out", "vinyl_brake_cut", "backspin_cut", "riser_drop_swap"):
                new_fx_out = default_fx_for_style(new_style, new_beats, old_audit.camelot_score)
            elif new_style in (
                "bass_swap", "eq_blend", "filter_sweep", "drop_swap", "stem_vocal_bridge", "loop_out_blend",
            ):
                if new_fx_out is not None and new_fx_out.kind in (
                    "vinyl_brake", "backspin", "echo_out", "spiral_echo", "reverb_wash", "noise_riser", "filter_sweep",
                ):
                    new_fx_out = None
        elif new_fx_out is not None and new_fx_out.at_beat + new_fx_out.duration_beats > new_beats:
            dur = min(new_fx_out.duration_beats, float(max(2, new_beats // 2)))
            at_b = max(0.0, float(new_beats) - dur)
            new_fx_out = EffectSpec(
                kind=new_fx_out.kind, at_beat=at_b, duration_beats=dur, params=dict(new_fx_out.params),
            )

        new_fx_in = old.fx_in
        if clear_fx_in:
            new_fx_in = None
        elif fx_in is not None:
            try:
                new_fx_in = _parse_effect(fx_in, max_end=float(new_beats), min_start=0.0)
            except (ValueError, KeyError) as exc:
                return {"ok": False, "error": f"fx_in inválido: {exc}"}
        elif style is not None and style != old.style and new_style == "crossfade":
            new_fx_in = None
        elif new_fx_in is not None and new_fx_in.at_beat + new_fx_in.duration_beats > new_beats:
            dur = min(new_fx_in.duration_beats, float(max(2, new_beats // 2)))
            new_fx_in = EffectSpec(kind=new_fx_in.kind, at_beat=0.0, duration_beats=dur, params=dict(new_fx_in.params))

        # Gestão de loop_a / loop_b (Loop-Out Deck A / Loop-In Tease Deck B / Dual-Loop)
        new_loop_a = old.loop_a
        if clear_loop_a:
            new_loop_a = None
        elif loop_a is not None:
            try:
                new_loop_a = LoopSpec.from_dict({**loop_a, "role": loop_a.get("role", "loop_out")})
            except (ValueError, KeyError) as exc:
                return {"ok": False, "error": f"loop_a inválido: {exc}"}
        elif style is not None and style != old.style and new_style == "crossfade":
            new_loop_a = None
        elif style == "loop_out_blend" and new_loop_a is None:
            ana_a = self._analysis_for(ea)
            if ana_a is not None:
                new_loop_a = find_best_loop_out(ana_a, ea.cue_out, new_beats, creativity=candidate.master.creativity)
            if new_loop_a is None:
                new_loop_a = LoopSpec(
                    at_beat=float(max(ea.cue_in, ea.cue_out - new_beats)),
                    length_beats=float(min(4, new_beats)),
                    repeats=max(2, new_beats // min(4, new_beats)),
                    mode="repeat",
                    role="loop_out",
                )

        new_loop_b = old.loop_b
        if clear_loop_b:
            new_loop_b = None
        elif loop_b is not None:
            try:
                new_loop_b = LoopSpec.from_dict({**loop_b, "role": loop_b.get("role", "loop_in")})
            except (ValueError, KeyError) as exc:
                return {"ok": False, "error": f"loop_b inválido: {exc}"}
        elif style is not None and style != old.style and new_style == "crossfade":
            new_loop_b = None
        elif (
            style is not None
            and new_loop_b is None
            and candidate.master.creativity != "subtle"
            and new_beats >= 12
            and (
                new_style == "loop_out_blend"
                or (
                    new_style in ("bass_swap", "eq_blend", "filter_sweep", "stem_vocal_bridge")
                    and (new_beats >= 32 or (candidate.master.creativity == "festival" and new_beats >= 16))
                )
            )
        ):
            ana_b = self._analysis_for(eb)
            if ana_b is not None:
                new_loop_b = find_best_loop_in(
                    ana_b, eb.cue_in, new_beats, creativity=candidate.master.creativity,
                )
                if new_loop_b is not None and new_loop_a is None and new_beats >= 32:
                    ana_a = self._analysis_for(ea)
                    if ana_a is not None:
                        new_loop_a = find_best_loop_out(
                            ana_a, ea.cue_out, new_beats, creativity=candidate.master.creativity,
                        )

        # Se `beats` cresceu, remove eventuais cortes internos nas faixas adjacentes que ficaram fora da zona solo
        for t_idx in (transition_index, transition_index + 1):
            tk = candidate.tracks[t_idx]
            if not tk.cuts:
                continue
            b_in = new_beats if t_idx == transition_index + 1 else (
                candidate.transitions[t_idx - 1].beats if t_idx > 0 else 0
            )
            b_out = new_beats if t_idx == transition_index else (
                candidate.transitions[t_idx].beats if t_idx < len(candidate.tracks) - 1 else 0
            )
            s_lo, s_hi = tk.cue_in + b_in, tk.cue_out - b_out
            kept_cuts = tuple(c for c in tk.cuts if c.start_beat >= s_lo and c.end_beat <= s_hi)
            if kept_cuts != tk.cuts:
                candidate.tracks[t_idx] = TrackEntry(
                    id=tk.id, file=tk.file, bpm=tk.bpm, key=tk.key, lufs=tk.lufs,
                    cue_in=tk.cue_in, cue_out=tk.cue_out, analysis=tk.analysis,
                    pitch_shift_semitones=tk.pitch_shift_semitones, gain_db=tk.gain_db,
                    fx=tk.fx, loops=tk.loops, cuts=kept_cuts,
                )

        initial_curves = (
            AutomationCurves.equal_power(33)
            if (style is not None and style != old.style and new_style == "crossfade")
            else old.curves
        )
        candidate.transitions[transition_index] = TransitionSpec(
            from_id=old.from_id,
            to_id=old.to_id,
            style=new_style,
            beats=new_beats,
            tempo_ramp=new_ramp,
            use_stems=new_use_stems,
            stem_mode=new_stem_mode,
            fx_out=new_fx_out,
            fx_in=new_fx_in,
            loop_a=new_loop_a,
            loop_b=new_loop_b,
            curves=initial_curves,
            metrics=dict(old.metrics),
        )

        if reoptimize_ddsp:
            opt_steps = int(np.clip(ddsp_steps, 40, 300)) if ddsp_steps is not None else self.ddsp_steps
            self._reoptimize_transition_in_plan(candidate, transition_index, steps=opt_steps)

        try:
            candidate.validate()
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        new_audit_tmp = audit_mix_plan(candidate, self.analyses, base_dir=self.base_dir)
        new_tr_audit = new_audit_tmp.transitions[transition_index]

        changes_desc: list[str] = []
        if new_style != old.style:
            changes_desc.append(f"estilo {old.style}→{new_style}")
        if new_beats != old.beats:
            changes_desc.append(f"duração {old.beats}→{new_beats}B")
        if new_ramp != old.tempo_ramp:
            changes_desc.append(f"rampa {old.tempo_ramp}→{new_ramp}")
        if (new_use_stems, new_stem_mode) != (old.use_stems, old.stem_mode):
            changes_desc.append(f"stems={new_stem_mode if new_use_stems else 'off'}")
        if new_fx_out != old.fx_out:
            changes_desc.append(f"fx_out={new_fx_out.kind if new_fx_out else 'none'}")
        if new_fx_in != old.fx_in:
            changes_desc.append(f"fx_in={new_fx_in.kind if new_fx_in else 'none'}")
        if new_loop_a != old.loop_a:
            changes_desc.append(f"loop_a={f'{new_loop_a.length_beats:g}b' if new_loop_a else 'none'}")
        if new_loop_b != old.loop_b:
            changes_desc.append(f"loop_b={f'{new_loop_b.length_beats:g}b' if new_loop_b else 'none'}")
        if not changes_desc and reoptimize_ddsp:
            changes_desc.append(f"re-otimização DDSP ({ddsp_steps or self.ddsp_steps} passos)")

        summary = f"Transição #{transition_index} ({ea.id}→{eb.id}): " + ", ".join(changes_desc)
        # Problemas abertos nesta transição (e os do setlist inteiro) ANTES da mudança: o que pode tê-la motivado
        open_codes = list(dict.fromkeys(
            i.code for i in self.current_audit.issues if i.target in (f"transition:{transition_index}", "setlist")
        ))
        return self._commit(
            candidate,
            tool="update_transition",
            target=f"transition:{transition_index}",
            summary=summary,
            reason=reason,
            pair=(old.from_id, old.to_id),
            style_before=old.style,
            style_after=new_style,
            issue_codes=open_codes,
            metrics_before={
                "transition_score": old_audit.score,
                "ddsp_loss": old_audit.ddsp_loss,
                "ddsp_bass_clash": old_audit.ddsp_bass_clash,
                "ddsp_vocal_clash": old_audit.ddsp_vocal_clash,
                "ddsp_improvement_pct": old_audit.ddsp_improvement_pct,
                "camelot_score": old_audit.camelot_score,
            },
            metrics_after={
                "transition_score": new_tr_audit.score,
                "ddsp_loss": new_tr_audit.ddsp_loss,
                "ddsp_bass_clash": new_tr_audit.ddsp_bass_clash,
                "ddsp_vocal_clash": new_tr_audit.ddsp_vocal_clash,
                "ddsp_improvement_pct": new_tr_audit.ddsp_improvement_pct,
                "camelot_score": new_tr_audit.camelot_score,
            },
        )

    def update_track_settings(
        self,
        track_id: str,
        *,
        reason: str,
        cue_in: int | None = None,
        cue_out: int | None = None,
        pitch_shift_semitones: int | None = None,
        gain_db: float | None = None,
        solo_fx: list[dict[str, Any]] | None = None,
        add_solo_fx: list[dict[str, Any]] | None = None,
        clear_solo_fx: bool = False,
        solo_loops: list[dict[str, Any]] | None = None,
        add_solo_loops: list[dict[str, Any]] | None = None,
        clear_loops: bool = False,
        cuts: list[dict[str, Any]] | None = None,
        add_cuts: list[dict[str, Any]] | None = None,
        clear_cuts: bool = False,
        reoptimize_adjacent: bool = True,
    ) -> dict[str, Any]:
        try:
            idx = self._find_track_index(track_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        old_audit = self.current_audit.tracks[idx]
        candidate = _clone_plan(self.plan)
        old = candidate.tracks[idx]
        ana = self._analysis_for(old)
        max_beat = len(ana.grid) if ana is not None else max(old.cue_out + 16, 64)

        new_cue_in = old.cue_in if cue_in is None else int(cue_in)
        new_cue_out = old.cue_out if cue_out is None else int(cue_out)
        if new_cue_in < 0 or new_cue_out > max_beat or new_cue_out <= new_cue_in + 3:
            return {
                "ok": False,
                "error": (
                    f"cues inválidos para {track_id}: cue_in={new_cue_in}, cue_out={new_cue_out} "
                    f"(limites: 0..{max_beat}, cue_out >= cue_in + 4)."
                ),
            }

        new_pitch = (
            old.pitch_shift_semitones
            if pitch_shift_semitones is None
            else int(np.clip(pitch_shift_semitones, -2, 2))
        )
        new_gain = old.gain_db if gain_db is None else round(float(np.clip(gain_db, -3.0, 3.0)), 2)

        # Ajusta transições adjacentes se espaço útil diminuiu
        usable = new_cue_out - new_cue_in
        adj_indices = [t_i for t_i in (idx - 1, idx) if 0 <= t_i < len(candidate.transitions)]
        for t_i in adj_indices:
            tr = candidate.transitions[t_i]
            if tr.beats > usable:
                clamped = max(4, (usable // 4) * 4) if usable >= 4 else max(2, usable)
                candidate.transitions[t_i] = TransitionSpec(
                    from_id=tr.from_id, to_id=tr.to_id, style=tr.style, beats=clamped,
                    tempo_ramp=tr.tempo_ramp, use_stems=tr.use_stems, stem_mode=tr.stem_mode,
                    fx_out=tr.fx_out, fx_in=tr.fx_in, loop_a=tr.loop_a, loop_b=tr.loop_b,
                    curves=tr.curves, metrics=dict(tr.metrics),
                )

        tr_in_b = candidate.transitions[idx - 1].beats if idx > 0 else 0
        tr_out_b = candidate.transitions[idx].beats if idx < len(candidate.tracks) - 1 else 0
        solo_start = new_cue_in + tr_in_b
        solo_end = new_cue_out - tr_out_b

        # 1. Cortes internos (resolvidos primeiro para validar não-sobreposição de loops e FX com trechos cortados)
        if clear_cuts:
            new_cuts: tuple[BeatCut, ...] = ()
        elif cuts is not None or add_cuts is not None:
            merged_cuts: list[BeatCut] = (
                []
                if cuts is not None
                else [c for c in old.cuts if c.start_beat >= solo_start and c.end_beat <= solo_end]
            )
            for raw_c in [*(cuts or []), *(add_cuts or [])]:
                try:
                    bc = BeatCut.from_dict(raw_c)
                    if bc.start_beat < solo_start or bc.end_beat > solo_end:
                        raise ValueError(f"corte fora da zona solo [{solo_start}..{solo_end}]")
                except (ValueError, KeyError) as exc:
                    return {"ok": False, "error": f"cuts inválido para {track_id}: {exc}"}
                if add_cuts is not None and cuts is None:
                    merged_cuts = [
                        prev for prev in merged_cuts
                        if prev.end_beat <= bc.start_beat or prev.start_beat >= bc.end_beat
                    ]
                merged_cuts.append(bc)
            new_cuts = tuple(sorted(merged_cuts, key=lambda c: c.start_beat))
        else:
            new_cuts = tuple(c for c in old.cuts if c.start_beat >= solo_start and c.end_beat <= solo_end)

        def _overlaps_cut(b0: float, b1: float) -> BeatCut | None:
            for c in new_cuts:
                if not (b1 <= c.start_beat + 0.05 or b0 >= c.end_beat - 0.05):
                    return c
            return None

        # 2. Loops solo
        if clear_loops:
            new_loops: tuple[LoopSpec, ...] = ()
        elif solo_loops is not None or add_solo_loops is not None:
            merged_lp: list[LoopSpec] = (
                []
                if solo_loops is not None
                else [
                    lp for lp in old.loops
                    if lp.at_beat >= solo_start - 0.5
                    and lp.at_beat + lp.length_beats <= solo_end + 0.5
                    and _overlaps_cut(lp.at_beat, lp.at_beat + lp.length_beats) is None
                ]
            )
            for raw_lp in [*(solo_loops or []), *(add_solo_loops or [])]:
                try:
                    lp = LoopSpec.from_dict(raw_lp)
                    if lp.at_beat < solo_start - 0.5 or lp.at_beat + lp.length_beats > solo_end + 0.5:
                        raise ValueError(f"loop fora da zona solo [{solo_start}..{solo_end}]")
                    hit_cut = _overlaps_cut(lp.at_beat, lp.at_beat + lp.length_beats)
                    if hit_cut is not None:
                        raise ValueError(
                            f"loop [{lp.at_beat:g}..{lp.at_beat + lp.length_beats:g}] cai sobre o corte "
                            f"[{hit_cut.start_beat}..{hit_cut.end_beat}]"
                        )
                except (ValueError, KeyError) as exc:
                    return {"ok": False, "error": f"solo_loops inválido para {track_id}: {exc}"}
                if add_solo_loops is not None and solo_loops is None:
                    merged_lp = [prev for prev in merged_lp if abs(prev.at_beat - lp.at_beat) >= 0.5]
                lp_end = lp.at_beat + lp.length_beats
                for prev in merged_lp:
                    prev_end = prev.at_beat + prev.length_beats
                    if not (lp.at_beat >= prev_end - 0.05 or lp_end <= prev.at_beat + 0.05):
                        return {
                            "ok": False,
                            "error": (
                                f"solo_loops inválido para {track_id}: loop [{lp.at_beat:g}..{lp_end:g}] "
                                f"sobrepõe loop existente [{prev.at_beat:g}..{prev_end:g}]"
                            ),
                        }
                merged_lp.append(lp)
            new_loops = tuple(sorted(merged_lp, key=lambda lp: lp.at_beat))
        else:
            new_loops = tuple(
                lp for lp in old.loops
                if lp.at_beat >= solo_start - 0.5
                and lp.at_beat + lp.length_beats <= solo_end + 0.5
                and _overlaps_cut(lp.at_beat, lp.at_beat + lp.length_beats) is None
            )

        # 3. Efeitos solo (bloqueia FX de saída/parada que matam o seco e colisões com cortes)
        if clear_solo_fx:
            new_fx: tuple[EffectSpec, ...] = ()
        elif solo_fx is not None or add_solo_fx is not None:
            merged_fx: list[EffectSpec] = (
                []
                if solo_fx is not None
                else [
                    f for f in old.fx
                    if f.at_beat >= solo_start - 0.5
                    and f.at_beat + f.duration_beats <= solo_end + 0.5
                    and _overlaps_cut(f.at_beat, f.at_beat + f.duration_beats) is None
                ]
            )
            allowed_solo_str = ", ".join(k for k in EFFECT_KINDS if k not in SOLO_FORBIDDEN_FX_KINDS)
            for raw_fx in [*(solo_fx or []), *(add_solo_fx or [])]:
                try:
                    spec = _parse_effect(raw_fx, max_end=float(solo_end), min_start=float(solo_start))
                    if spec.kind in SOLO_FORBIDDEN_FX_KINDS:
                        raise ValueError(
                            f"efeito '{spec.kind}' silencia o sinal seco e só deve ser usado em fx_out de transições "
                            f"(efeitos válidos em solo_fx: {allowed_solo_str})"
                        )
                    hit_cut = _overlaps_cut(spec.at_beat, spec.at_beat + spec.duration_beats)
                    if hit_cut is not None:
                        raise ValueError(
                            f"efeito '{spec.kind}' [{spec.at_beat:g}..{spec.at_beat + spec.duration_beats:g}] "
                            f"cai sobre o corte interno [{hit_cut.start_beat}..{hit_cut.end_beat}]"
                        )
                except (ValueError, KeyError) as exc:
                    return {
                        "ok": False,
                        "error": f"solo_fx inválido para {track_id} (zona solo [{solo_start}..{solo_end}]): {exc}",
                    }
                if add_solo_fx is not None and solo_fx is None:
                    merged_fx = [
                        prev for prev in merged_fx
                        if not (
                            abs(prev.at_beat - spec.at_beat) < 0.5
                            and (
                                prev.kind == spec.kind
                                or (
                                    prev.kind not in SOLO_LAYERABLE_FX_KINDS
                                    and spec.kind not in SOLO_LAYERABLE_FX_KINDS
                                )
                            )
                        )
                    ]
                spec_end = spec.at_beat + spec.duration_beats
                for prev in merged_fx:
                    prev_end = prev.at_beat + prev.duration_beats
                    overlaps = not (spec.at_beat >= prev_end - 0.05 or spec_end <= prev.at_beat + 0.05)
                    layerable = spec.kind in SOLO_LAYERABLE_FX_KINDS or prev.kind in SOLO_LAYERABLE_FX_KINDS
                    if overlaps and not layerable:
                        return {
                            "ok": False,
                            "error": (
                                f"solo_fx inválido para {track_id}: '{spec.kind}' [{spec.at_beat:g}..{spec_end:g}] "
                                f"colide com '{prev.kind}' [{prev.at_beat:g}..{prev_end:g}]"
                            ),
                        }
                merged_fx.append(spec)
            new_fx = tuple(sorted(merged_fx, key=lambda f: f.at_beat))
        else:
            new_fx = tuple(
                f for f in old.fx
                if f.at_beat >= solo_start - 0.5
                and f.at_beat + f.duration_beats <= solo_end + 0.5
                and _overlaps_cut(f.at_beat, f.at_beat + f.duration_beats) is None
            )

        try:
            candidate.tracks[idx] = TrackEntry(
                id=old.id,
                file=old.file,
                bpm=old.bpm,
                key=old.key,
                lufs=old.lufs,
                cue_in=new_cue_in,
                cue_out=new_cue_out,
                analysis=old.analysis,
                pitch_shift_semitones=new_pitch,
                gain_db=new_gain,
                fx=new_fx,
                loops=new_loops,
                cuts=new_cuts,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        if reoptimize_adjacent:
            for t_i in adj_indices:
                self._reoptimize_transition_in_plan(candidate, t_i)

        try:
            candidate.validate()
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        new_audit_tmp = audit_mix_plan(candidate, self.analyses, base_dir=self.base_dir)
        new_trk_audit = new_audit_tmp.tracks[idx]

        parts: list[str] = []
        if new_cue_in != old.cue_in:
            parts.append(f"cue_in {old.cue_in}→{new_cue_in}")
        if new_cue_out != old.cue_out:
            parts.append(f"cue_out {old.cue_out}→{new_cue_out}")
        if new_pitch != old.pitch_shift_semitones:
            parts.append(f"pitch {old.pitch_shift_semitones:+d}→{new_pitch:+d}st")
        if abs(new_gain - old.gain_db) > 1e-3:
            parts.append(f"gain {old.gain_db:+.1f}→{new_gain:+.1f}dB")
        if new_fx != old.fx:
            parts.append(f"solo_fx={len(new_fx)}")
        if new_loops != old.loops:
            parts.append(f"loops={len(new_loops)}")
        if new_cuts != old.cuts:
            parts.append(f"cuts={len(new_cuts)}")
        summary = f"Faixa {track_id}: " + (", ".join(parts) if parts else "ajustes validados")

        return self._commit(
            candidate,
            tool="update_track_settings",
            target=f"track:{track_id}",
            summary=summary,
            reason=reason,
            metrics_before={
                "cue_in": old_audit.cue_in,
                "cue_out": old_audit.cue_out,
                "effective_key": old_audit.effective_key,
                "solo_beats": old_audit.solo_beats,
                "cue_in_bar_aligned": old_audit.cue_in_bar_aligned,
                "cue_out_bar_aligned": old_audit.cue_out_bar_aligned,
            },
            metrics_after={
                "cue_in": new_trk_audit.cue_in,
                "cue_out": new_trk_audit.cue_out,
                "effective_key": new_trk_audit.effective_key,
                "solo_beats": new_trk_audit.solo_beats,
                "cue_in_bar_aligned": new_trk_audit.cue_in_bar_aligned,
                "cue_out_bar_aligned": new_trk_audit.cue_out_bar_aligned,
            },
        )

    def reorder_setlist(
        self,
        track_ids: list[str],
        *,
        reason: str,
        reoptimize_transitions: bool = True,
    ) -> dict[str, Any]:
        if not self.allow_reorder:
            return {
                "ok": False,
                "error": "Reordenação de setlist está desabilitada nesta revisão (allow_reorder=False).",
            }

        current_ids = [t.id for t in self.plan.tracks]
        if set(track_ids) != set(current_ids) or len(track_ids) != len(current_ids):
            return {
                "ok": False,
                "error": f"Lista de IDs inválida: recebido {track_ids}, esperado uma permutação de {current_ids}.",
            }
        if track_ids == current_ids:
            return {
                "ok": True,
                "summary": "Ordem já é a atual (nenhuma alteração).",
                "overall_score_after": self.current_audit.overall_score,
            }

        candidate = _clone_plan(self.plan)
        by_id = {t.id: t for t in candidate.tracks}
        old_pairs = {(tr.from_id, tr.to_id): tr for tr in candidate.transitions}
        reordered = [by_id[tid] for tid in track_ids]

        new_transitions: list[TransitionSpec] = []
        changed_indices: list[int] = []
        for i in range(len(reordered) - 1):
            a, b = reordered[i], reordered[i + 1]
            if (a.id, b.id) in old_pairs:
                tr = old_pairs[(a.id, b.id)]
                beats = max(4, min(tr.beats, a.cue_out - a.cue_in, b.cue_out - b.cue_in))
                new_transitions.append(TransitionSpec(
                    from_id=a.id, to_id=b.id, style=tr.style, beats=beats,
                    tempo_ramp=tr.tempo_ramp, use_stems=tr.use_stems, stem_mode=tr.stem_mode,
                    fx_out=tr.fx_out, fx_in=tr.fx_in, loop_a=tr.loop_a, loop_b=tr.loop_b,
                    curves=tr.curves, metrics=dict(tr.metrics),
                ))
            else:
                changed_indices.append(i)
                ana_a = self._analysis_for(a)
                ana_b = self._analysis_for(b)
                ka = MusicalKey.parse(a.key).transpose(a.pitch_shift_semitones)
                hm = harmonic_compatibility(ka, MusicalKey.parse(b.key), allow_pitch_shift=True)
                # Atualiza pitch shift sugerido em B se melhorar harmonia
                if hm.pitch_shift != b.pitch_shift_semitones:
                    reordered[i + 1] = TrackEntry(
                        id=b.id, file=b.file, bpm=b.bpm, key=b.key, lufs=b.lufs,
                        cue_in=b.cue_in, cue_out=b.cue_out, analysis=b.analysis,
                        pitch_shift_semitones=hm.pitch_shift, gain_db=b.gain_db,
                        fx=b.fx, loops=b.loops, cuts=b.cuts,
                    )
                    b = reordered[i + 1]

                stems_ready = candidate.master.creativity != "subtle" and _demucs_available()
                new_loop_a: LoopSpec | None = None
                new_loop_b: LoopSpec | None = None
                if ana_a is not None and ana_b is not None:
                    cue_dec = select_cue_pair(
                        ana_a, ana_b,
                        camelot_score=hm.score,
                        min_cue_in_a=a.cue_in,
                        mix_mode=candidate.master.mix_mode,
                        creativity=candidate.master.creativity,
                    )
                    n_beats = min(cue_dec.transition_beats, a.cue_out - a.cue_in, b.cue_out - b.cue_in)
                    n_beats = max(4, n_beats)
                    pa_r = ana_a.profile.slice_beats(a.cue_out - n_beats, a.cue_out)
                    pb_r = ana_b.profile.slice_beats(b.cue_in, b.cue_in + n_beats)
                    perc_avg = 0.5 * (float(np.mean(pa_r.percussive_ratio)) + float(np.mean(pb_r.percussive_ratio)))
                    tiv_sim = float(np.mean(tiv_beatwise_similarity(pa_r.chroma, pb_r.chroma)))
                    rhythm_align = strong_weak_beat_alignment_score(
                        ana_a.profile, ana_b.profile, a.cue_out, b.cue_in, n_beats,
                    )
                    loop_out_c = find_best_loop_out(
                        ana_a, a.cue_out, n_beats, creativity=candidate.master.creativity,
                    )
                    loop_in_c = find_best_loop_in(
                        ana_b, b.cue_in, n_beats, creativity=candidate.master.creativity,
                    )
                    style = infer_acoustic_style_target(
                        a.bpm,
                        b.bpm,
                        cue_dec.vocal_overlap,
                        perc_avg,
                        cue_dec.energy_jump,
                        has_loop_out=loop_out_c is not None,
                        creativity=candidate.master.creativity,
                        archetype=cue_dec.archetype,
                        has_loop_in=loop_in_c is not None,
                        has_stems=stems_ready,
                        tiv_similarity=tiv_sim,
                    )
                    if style == "loop_out_blend":
                        new_loop_a = loop_out_c
                        if candidate.master.creativity != "subtle" and n_beats >= 12:
                            new_loop_b = loop_in_c
                    elif (
                        style in ("bass_swap", "eq_blend", "filter_sweep", "stem_vocal_bridge")
                        and candidate.master.creativity != "subtle"
                        and n_beats >= 12
                        and (n_beats >= 32 or (candidate.master.creativity == "festival" and n_beats >= 16))
                    ):
                        new_loop_b = loop_in_c
                        if new_loop_b is not None:
                            new_loop_a = loop_out_c
                else:
                    n_beats = max(4, min(16, a.cue_out - a.cue_in, b.cue_out - b.cue_in))
                    style = "bass_swap"
                    tiv_sim = 0.7
                    rhythm_align = 0.7

                bpm_diff = effective_bpm_distance(a.bpm, b.bpm)
                ramp_curve: RampCurve = "constant" if bpm_diff < 0.005 else ("s_curve" if n_beats >= 12 else "linear")
                fx_out = default_fx_for_style(style, n_beats, hm.score)
                use_stems = style == "stem_vocal_bridge"
                stem_mode = "vocal_duck_a" if use_stems else "none"
                if (
                    not use_stems
                    and stems_ready
                    and style in ("bass_swap", "eq_blend", "filter_sweep", "loop_out_blend", "drop_swap")
                    and (tiv_sim < 0.68 or hm.score < 0.72 or rhythm_align < 0.62)
                ):
                    use_stems = True
                    stem_mode = "drum_swap"
                new_transitions.append(TransitionSpec(
                    from_id=a.id, to_id=b.id, style=style, beats=n_beats,
                    tempo_ramp=ramp_curve, use_stems=use_stems, stem_mode=stem_mode,  # type: ignore[arg-type]
                    fx_out=fx_out, loop_a=new_loop_a, loop_b=new_loop_b,
                    curves=AutomationCurves.bass_swap_template(33),
                ))

        candidate.tracks = reordered
        candidate.transitions = new_transitions

        if reoptimize_transitions:
            for idx in changed_indices:
                self._reoptimize_transition_in_plan(candidate, idx)

        try:
            candidate.validate()
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        new_audit_tmp = audit_mix_plan(candidate, self.analyses, base_dir=self.base_dir)
        return self._commit(
            candidate,
            tool="reorder_setlist",
            target="setlist",
            summary=f"Setlist reordenado: {' → '.join(current_ids)} para {' → '.join(track_ids)}",
            reason=reason,
            metrics_before={
                "order": current_ids,
                "average_harmonic_compat": self.current_audit.average_harmonic_compat,
                "average_bpm_compat": self.current_audit.average_bpm_compat,
                "arc_adherence_score": self.current_audit.arc_adherence_score,
            },
            metrics_after={
                "order": track_ids,
                "average_harmonic_compat": new_audit_tmp.average_harmonic_compat,
                "average_bpm_compat": new_audit_tmp.average_bpm_compat,
                "arc_adherence_score": new_audit_tmp.arc_adherence_score,
            },
        )

    def audit_transition_audio(self, transition_index: int) -> dict[str, Any]:
        raise_if_cancelled(self.should_cancel)
        if not self.allow_audio_audit:
            return {"ok": False, "error": "Auditoria de áudio físico está desabilitada (allow_audio_audit=False)."}
        if not (0 <= transition_index < len(self.plan.transitions)):
            return {"ok": False, "error": f"índice de transição inválido: {transition_index}"}
        try:
            aud = audit_rendered_transition(
                self.plan,
                transition_index,
                analyses=self.analyses,
                base_dir=self.base_dir,
                stem_cache_dir=self.stem_cache_dir,
            )
            failures = check_post_render_failures(
                self.plan,
                transition_index,
                analyses=self.analyses,
                base_dir=self.base_dir,
                low_band_surge_db=aud.low_band_surge_db,
            )
            raise_if_cancelled(self.should_cancel)
            return {
                "ok": True,
                **aud.model_dump(),
                "post_render_failures": [asdict(f) for f in failures],
            }
        except OperationCancelled:
            raise
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Falha ao renderizar auditoria física da transição #{transition_index}: {exc}",
            }

    def verify_and_repair_transition(
        self,
        transition_index: int,
        *,
        render_audio: bool = True,
        auto_repair: bool = True,
        reason: str = "Reparo acústico determinístico pós-render",
    ) -> dict[str, Any]:
        """Executa verificador pós-render (`DJustify` 2026) e aplica reparo determinístico se houver falhas."""
        raise_if_cancelled(self.should_cancel)
        if not (0 <= transition_index < len(self.plan.transitions)):
            return {"ok": False, "error": f"índice de transição inválido: {transition_index}"}

        low_surge = 0.0
        aud = None
        if render_audio and self.allow_audio_audit:
            aud = audit_rendered_transition(
                self.plan,
                transition_index,
                analyses=self.analyses,
                base_dir=self.base_dir,
                stem_cache_dir=self.stem_cache_dir,
            )
            low_surge = aud.low_band_surge_db

        failures = check_post_render_failures(
            self.plan,
            transition_index,
            analyses=self.analyses,
            base_dir=self.base_dir,
            low_band_surge_db=low_surge,
        )
        if not failures or not auto_repair:
            return {
                "ok": True,
                "repaired": False,
                "failures": [asdict(f) for f in failures],
                "actions": [],
                "overall_score": self.current_audit.overall_score,
            }

        old_tr = self.plan.transitions[transition_index]
        old_aud = self.current_audit.transitions[transition_index]
        repaired_plan, actions = repair_transition_post_render(
            self.plan,
            transition_index,
            analyses=self.analyses,
            base_dir=self.base_dir,
            failures=failures,
            ddsp_steps=self.ddsp_steps,
        )
        if not actions:
            return {
                "ok": True,
                "repaired": False,
                "failures": [asdict(f) for f in failures],
                "actions": [],
                "overall_score": self.current_audit.overall_score,
            }

        new_audit_tmp = audit_mix_plan(repaired_plan, self.analyses, base_dir=self.base_dir)
        new_tr_aud = new_audit_tmp.transitions[transition_index]
        res = self._commit(
            repaired_plan,
            tool="verify_and_repair_transition",
            target=f"transition:{transition_index}",
            summary=f"Reparo pós-render #{transition_index}: {'; '.join(actions)}",
            reason=reason,
            pair=(old_tr.from_id, old_tr.to_id),
            style_before=old_tr.style,
            style_after=repaired_plan.transitions[transition_index].style,
            metrics_before={
                "transition_score": old_aud.score,
                "ddsp_bass_clash": old_aud.ddsp_bass_clash,
                "ddsp_vocal_clash": old_aud.ddsp_vocal_clash,
            },
            metrics_after={
                "transition_score": new_tr_aud.score,
                "ddsp_bass_clash": new_tr_aud.ddsp_bass_clash,
                "ddsp_vocal_clash": new_tr_aud.ddsp_vocal_clash,
            },
        )
        res["repaired"] = True
        res["failures"] = [asdict(f) for f in failures]
        res["actions"] = actions
        return res

    def revert_last_change(self) -> dict[str, Any]:
        if not self._history:
            return {"ok": False, "error": "Nenhuma alteração anterior para reverter."}
        prev_plan, prev_audit = self._history.pop()
        undone = self.changes.pop() if self.changes else None
        self.plan = prev_plan
        self.current_audit = prev_audit
        return {
            "ok": True,
            "reverted": undone.summary if undone else "última alteração",
            "overall_score": prev_audit.overall_score,
            "remaining_critical": prev_audit.critical_count,
            "remaining_warnings": prev_audit.warning_count,
        }

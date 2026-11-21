"""AutoMixPlanner: constrói o `MixPlan` completo integrando grafo de setlist, cue points, ML e DDSP."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..domain import (
    EffectSpec,
    EnergyArc,
    MasterConfig,
    MixPlan,
    RampCurve,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
    harmonic_compatibility,
)
from ..ml import (
    TransitionPolicyNet,
    build_transition_context,
    infer_acoustic_style_target,
    optimize_transition_ddsp,
)
from .cue_selector import select_cue_pair
from .sequencer import effective_bpm_ratio, sequence_tracks


@dataclass
class PlanOptions:
    energy_arc: EnergyArc = "warmup_peak_cooldown"
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    sample_rate: int = 44100
    transition_beats: int | None = None
    allow_pitch_shift: bool = True
    use_stems: bool = False
    add_track_fx: bool = True
    ddsp_steps: int = 120
    model_path: str | Path | None = None
    base_dir: Path | None = None


def _rel_path(path: str, base_dir: Path | None) -> str:
    if base_dir is None:
        return Path(path).as_posix()
    try:
        return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(base_dir))).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _schedule_solo_fx(
    track: TrackAnalysis,
    solo_start: int,
    solo_end: int,
) -> tuple[EffectSpec, ...]:
    """Agenda efeitos DJ musicais de bom gosto na parte solo da faixa (ex.: build-up antes do drop).

    Inspirado diretamente no `AutoPlanner` do `reelbeat`, que usa os `risers` da análise espectral
    para acelerar e explodir exatamente no impacto!
    """
    fx: list[EffectSpec] = []
    if solo_end - solo_start < 16:
        return ()

    # Prioriza o riser que antecede o drop principal ou um grande impacto
    chosen_riser: tuple[int, int] | None = None
    for r0, h in track.risers:
        if r0 >= solo_start + 8 and h <= solo_end - 8:
            if track.drop is not None and abs(h - track.drop) <= 4:
                chosen_riser = (r0, h)
                break
            if chosen_riser is None:
                chosen_riser = (r0, h)

    if chosen_riser is not None:
        r0, h = chosen_riser
        dur = max(2, min(4, h - r0))
        start_b = h - dur
        # Build-up estilo DJ: beat_repeat progressivo ou filter_sweep HPF antes do impacto
        perc = float(np.mean(track.profile.percussive_ratio[start_b:h]))
        if perc >= 0.38:
            fx.append(EffectSpec(
                kind="beat_repeat",
                at_beat=float(start_b),
                duration_beats=float(dur),
                params={
                    "divisions": [0.5, 0.25, 0.125],
                    "hpf_start_hz": 160.0,
                    "hpf_end_hz": 2400.0,
                },
            ))
        else:
            fx.append(EffectSpec(
                kind="filter_sweep",
                at_beat=float(start_b),
                duration_beats=float(dur),
                params={"mode": "hp", "start_hz": 60.0, "end_hz": 1800.0, "q": 1.35},
            ))

    return tuple(fx)


class AutoMixPlanner:
    """Planejador automático de sets DJ com sequenciamento em grafo + ML/DDSP."""

    def __init__(self, options: PlanOptions | None = None):
        self.opt = options or PlanOptions()
        self._policy_net: TransitionPolicyNet | None = None
        if self.opt.model_path is not None and Path(self.opt.model_path).exists():
            self._policy_net = TransitionPolicyNet.load_checkpoint(self.opt.model_path, device="cpu")

    def plan(
        self,
        analyses: list[TrackAnalysis],
        analysis_paths: dict[str, str] | None = None,
    ) -> MixPlan:
        if not analyses:
            raise ValueError("nenhuma faixa analisada fornecida para planejar o set")

        ordered = sequence_tracks(
            analyses,
            arc=self.opt.energy_arc,
            allow_pitch_shift=self.opt.allow_pitch_shift,
        )
        notes: list[str] = [
            f"Setlist otimizado ({len(ordered)} faixas, arco={self.opt.energy_arc}).",
        ]
        if self._policy_net is not None:
            notes.append(f"Estilo e inicialização guiados por TransitionPolicyNet ({self.opt.model_path}).")

        n = len(ordered)
        cue_ins = [int(a.cue_in_candidates[0] if a.cue_in_candidates else a.grid.downbeat_phase) for a in ordered]
        cue_outs = [
            int(a.cue_out_candidates[0] if a.cue_out_candidates else max(cue_ins[i] + 8, len(a.profile) - 4))
            for i, a in enumerate(ordered)
        ]
        pitch_shifts = [0] * n
        transitions: list[TransitionSpec] = []

        # Garante que a última faixa vá até o final natural
        cue_outs[-1] = max(cue_ins[-1] + 8, len(ordered[-1].profile) - 1)

        for i in range(n - 1):
            a = ordered[i]
            b = ordered[i + 1]
            t_id_a = f"t{i + 1}"
            t_id_b = f"t{i + 2}"

            # Compatibilidade harmônica (considerando pitch-shift já aplicado em A)
            eff_key_a = a.key.transpose(pitch_shifts[i])
            hm = harmonic_compatibility(eff_key_a, b.key, allow_pitch_shift=self.opt.allow_pitch_shift)
            pitch_shifts[i + 1] = hm.pitch_shift if self.opt.allow_pitch_shift else 0

            cue_dec = select_cue_pair(
                a, b,
                camelot_score=hm.score,
                min_cue_in_a=cue_ins[i],
                requested_beats=self.opt.transition_beats,
            )
            cue_outs[i] = cue_dec.cue_out_a
            cue_ins[i + 1] = cue_dec.cue_in_b
            n_beats = cue_dec.transition_beats

            # Predição do estilo de transição (Rede Neural se disponível, senão modelo acústico)
            init_curves = None
            perc_avg = 0.5 * (
                float(np.mean(a.profile.slice_beats(cue_outs[i] - n_beats, cue_outs[i]).percussive_ratio))
                + float(np.mean(b.profile.slice_beats(cue_ins[i + 1], cue_ins[i + 1] + n_beats).percussive_ratio))
            )

            if self._policy_net is not None:
                ctx = build_transition_context(
                    a.profile, b.profile, cue_outs[i], cue_ins[i + 1], n_beats,
                    bpm_a=a.bpm, bpm_b=b.bpm, camelot_score=hm.score,
                )
                style, _, init_curves = self._policy_net.predict(ctx)
            else:
                style = infer_acoustic_style_target(
                    a.bpm, b.bpm, hm.score, cue_dec.vocal_overlap, perc_avg, cue_dec.energy_jump,
                )

            # Otimização DDSP por gradiente sobre os espectros reais da janela de transição
            curves, ddsp_metrics = optimize_transition_ddsp(
                a.profile, b.profile,
                cue_out_a=cue_outs[i],
                cue_in_b=cue_ins[i + 1],
                n_beats=n_beats,
                style=style,
                bpm_a=a.bpm,
                bpm_b=b.bpm,
                camelot_score=hm.score,
                steps=self.opt.ddsp_steps,
                init_curves=init_curves,
            )

            # Escolha da rampa de andamento
            bpm_diff = effective_bpm_ratio(a.bpm, b.bpm)
            ramp_curve: RampCurve = "constant" if bpm_diff < 0.005 else ("s_curve" if n_beats >= 12 else "linear")

            # Efeitos de saída/entrada coerentes com o estilo escolhido
            fx_out: EffectSpec | None = None
            fx_in: EffectSpec | None = None
            use_stems = self.opt.use_stems or (style == "stem_vocal_bridge" and cue_dec.vocal_overlap > 0.25)
            stem_mode: str = "none"

            if style == "echo_out":
                fx_out = EffectSpec(
                    kind="echo_out",
                    at_beat=float(max(0, n_beats - min(8, n_beats // 2))),
                    duration_beats=float(min(8, n_beats // 2)),
                    params={"subdivision": 0.75, "feedback": 0.52, "wet_mix": 0.75, "dry_fade_start": 0.25},
                )
            elif style == "vinyl_brake_cut":
                brake_len = min(2.0, n_beats * 0.25)
                fx_out = EffectSpec(
                    kind="vinyl_brake",
                    at_beat=float(max(0.0, n_beats * 0.5 - brake_len)),
                    duration_beats=float(brake_len),
                    params={"curve_power": 2.2},
                )
            elif style == "filter_sweep" and hm.score < 0.75:
                fx_out = EffectSpec(
                    kind="reverb_wash",
                    at_beat=float(max(0, n_beats - min(8, n_beats // 2))),
                    duration_beats=float(min(8, n_beats // 2)),
                    params={"room_size": 0.82, "wet_start": 0.05, "wet_end": 0.60, "dry_end": 0.25},
                )
            elif style == "stem_vocal_bridge":
                vb_mean = float(np.mean(b.profile.slice_beats(cue_ins[i + 1], cue_ins[i + 1] + n_beats).vocal_activity))
                stem_mode = "vocal_bridge_a" if vb_mean < 0.20 else "vocal_duck_a"

            # Garante que a faixa B ainda tem espaço até seu cue_out
            if cue_outs[i + 1] <= cue_ins[i + 1] + n_beats:
                cue_outs[i + 1] = min(len(b.profile) - 1, cue_ins[i + 1] + max(n_beats + 8, 16))

            transitions.append(TransitionSpec(
                from_id=t_id_a,
                to_id=t_id_b,
                style=style,
                beats=n_beats,
                tempo_ramp=ramp_curve,
                use_stems=use_stems,
                stem_mode=stem_mode,  # type: ignore[arg-type]
                fx_out=fx_out,
                fx_in=fx_in,
                curves=curves,
                metrics={
                    "camelot_compat": hm.score,
                    "vocal_overlap": cue_dec.vocal_overlap,
                    "harmonic_clash": cue_dec.harmonic_clash,
                    "ddsp_loss": ddsp_metrics["total"],
                    "ddsp_bass_clash": ddsp_metrics["bass_clash"],
                    "ddsp_improvement_pct": ddsp_metrics["improvement_pct"],
                    # 1.0 = estilo escolhido pela TransitionPolicyNet; 0.0 = regra fixa. A revisão por IA usa
                    # isso para não devolver à rede, como exemplo de treino, uma escolha da própria rede.
                    "style_from_model": 1.0 if self._policy_net is not None else 0.0,
                },
            ))

            notes.append(
                f"{t_id_a}->{t_id_b}: {style} ({n_beats} batidas, {a.bpm:.1f}->{b.bpm:.1f} BPM, "
                f"{eff_key_a.camelot}->{b.key.transpose(pitch_shifts[i + 1]).camelot} [{hm.relation}], "
                f"DDSP {ddsp_metrics['improvement_pct']:+.1f}% vs equal-power)."
            )

        # Constrói TrackEntry com efeitos solo (risers/build-ups)
        entries: list[TrackEntry] = []
        for i, trk in enumerate(ordered):
            t_id = f"t{i + 1}"
            solo_start = cue_ins[i] + (transitions[i - 1].beats if i > 0 else 0)
            solo_end = cue_outs[i] - (transitions[i].beats if i < n - 1 else 0)
            solo_fx = _schedule_solo_fx(trk, solo_start, solo_end) if self.opt.add_track_fx else ()

            ana_ref = None
            if analysis_paths and trk.file in analysis_paths:
                ana_ref = _rel_path(analysis_paths[trk.file], self.opt.base_dir)

            entries.append(TrackEntry(
                id=t_id,
                file=_rel_path(trk.file, self.opt.base_dir),
                bpm=trk.bpm,
                key=trk.key.camelot,
                lufs=trk.lufs,
                cue_in=cue_ins[i],
                cue_out=cue_outs[i],
                analysis=ana_ref,
                pitch_shift_semitones=pitch_shifts[i],
                fx=solo_fx,
            ))

        master = MasterConfig(
            sample_rate=self.opt.sample_rate,
            target_lufs=self.opt.target_lufs,
            true_peak_db=self.opt.true_peak_db,
            energy_arc=self.opt.energy_arc,
        )
        plan = MixPlan(tracks=entries, transitions=transitions, master=master, notes=notes)
        plan.validate()
        return plan

"""AutoMixPlanner: constrói o `MixPlan` inteligente com seleção de trechos, loops, FX criativos, ML e DDSP."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analysis import strong_weak_beat_alignment_score, vocal_boundary_cleanliness
from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import (
    TRANSITION_STYLES,
    AutomationCurves,
    BeatCut,
    BeatSpectralProfile,
    CreativityLevel,
    EffectSpec,
    EnergyArc,
    LoopSpec,
    MasterConfig,
    MixMode,
    MixPlan,
    RampCurve,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
    TransitionStyle,
    harmonic_compatibility,
    tiv_beatwise_similarity,
    transition_bass_overlap,
)
from ..ml import (
    TransitionPolicyNet,
    build_transition_context,
    evaluate_transition_curves,
    infer_acoustic_style_target,
    optimize_transition_ddsp,
)
from ..ml.style_learner import StylePreferenceModel, transition_features
from ..render import resolve_tempo_scale
from .cue_selector import (
    DROP_ARCHETYPES,
    CuePairDecision,
    _track_drops,
    drop_delivery_beat,
    evaluate_cue_pair,
    find_best_loop_in,
    find_best_loop_out,
    select_cue_pair,
    select_internal_cuts,
)
from .directives import PlanDirectiveError, PlanDirectives, TransitionChoice
from .mashup import MASHUP_STYLES, MashupCheck, find_mashup_cue_pair, resolve_mashup_pitch
from .sequencer import effective_bpm_distance, sequence_tracks

_STYLE_ROTATION_POOL: tuple[TransitionStyle, ...] = (
    "loop_out_blend",
    "riser_drop_swap",
    "filter_sweep",
    "echo_out",
    "drop_swap",
    "stem_vocal_bridge",
    "eq_blend",
    "bass_swap",
)


def _demucs_available() -> bool:
    return (
        importlib.util.find_spec("demucs_mlx") is not None
        or importlib.util.find_spec("demucs") is not None
    )


@dataclass
class PlanOptions:
    energy_arc: EnergyArc = "warmup_peak_cooldown"
    mix_mode: MixMode = "club"
    creativity: CreativityLevel = "club"
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    sample_rate: int = 44100
    transition_beats: int | None = None
    allow_pitch_shift: bool = True
    use_stems: bool = False
    add_track_fx: bool = True
    allow_loops: bool = True
    allow_cuts: bool = True
    allow_mashups: bool = True
    ddsp_steps: int = 120
    model_path: str | Path | None = None  # rede treinada pela CLI (`automix train`); o app usa `style_model`
    base_dir: Path | None = None
    # Modelo embutido (`ml.style_learner`): parte do estilo da regra e só troca onde o usuário já mostrou
    # preferir outro. Vazio ou None = regra fixa, exatamente como sem modelo.
    style_model: StylePreferenceModel | None = None
    # Rascunho: pula o otimizador DDSP (curvas equal-power, medidas DDSP zeradas). Serve para conferir em
    # segundos se as decisões da IA cabem, pelo mesmo código da montagem final. Nunca vira o mix do usuário.
    dry_run: bool = False


def _rel_path(path: str, base_dir: Path | None) -> str:
    if base_dir is None:
        return Path(path).as_posix()
    try:
        return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(base_dir))).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _apple_window_metrics(
    a: TrackAnalysis,
    b: TrackAnalysis,
    win_a: tuple[int, int],
    win_b: tuple[int, int],
) -> dict[str, float]:
    """Presença de bateria/baixo e intensidade rítmica nas janelas da virada (só com dados Apple).

    Devolve `{}` sem esses dados, para o plano de análises antigas sair idêntico ao de antes.
    """
    out: dict[str, float] = {}
    if a.has_instrument_activity and b.has_instrument_activity:
        for name, val in (
            ("drum_a", a.instrument_mean("drum", *win_a)),
            ("drum_b", b.instrument_mean("drum", *win_b)),
            ("bass_a", a.instrument_mean("bass", *win_a)),
            ("bass_b", b.instrument_mean("bass", *win_b)),
            # Baixo dos dois decks ao mesmo tempo, batida a batida (0 = nunca, 1 = sempre cheio)
            ("bass_overlap", transition_bass_overlap(a, b, win_a[1], win_b[0], win_a[1] - win_a[0])),
        ):
            if val is not None:
                out[name] = float(val)
    pace_a = a.pace_intensity_at_range(*win_a)
    pace_b = b.pace_intensity_at_range(*win_b)
    if pace_a is not None and pace_b is not None:
        out["pace_a"] = float(pace_a)
        out["pace_b"] = float(pace_b)
    return out


def _in_cut(at_beat: float, end_beat: float, cuts: tuple[BeatCut, ...]) -> bool:
    return any(not (end_beat <= c.start_beat or at_beat >= c.end_beat) for c in cuts)


def _schedule_solo_fx_and_loops(
    track: TrackAnalysis,
    solo_start: int,
    solo_end: int,
    *,
    track_index: int,
    creativity: CreativityLevel,
    add_fx: bool,
    allow_loops: bool,
    cuts: tuple[BeatCut, ...] = (),
) -> tuple[tuple[EffectSpec, ...], tuple[LoopSpec, ...]]:
    """Agenda efeitos DJ e repetições musicais na zona solo guiados pela estrutura e presença acústica.

    - Considera todos os drops da faixa (`_track_drops`) que caem dentro da zona solo;
    - Evita picotar vocais ativos (`beat_repeat`, `slip_roll`, `trans_gate`, `roll_halving`) quando há voz
      cantando na janela, preferindo varreduras contínuas (`noise_riser`, `filter_sweep`, `phaser`);
    - Usa presença real de bateria/baixo da Apple (`drum_activity`/`bass_activity`) quando disponível.
    """
    fx: list[EffectSpec] = []
    loops: list[LoopSpec] = []
    n_prof = len(track.profile)
    if solo_end - solo_start < 16 or n_prof == 0:
        return (), ()

    solo_drops = [
        d for d in _track_drops(track)
        if solo_start + 4 <= d <= solo_end - 4 and not _in_cut(d, d + 2, cuts)
    ]
    primary_solo_drop: int | None = None
    if solo_drops:
        if track.drop in solo_drops:
            primary_solo_drop = track.drop
        else:
            primary_solo_drop = max(
                solo_drops,
                key=lambda d: float(np.mean(track.profile.rms[d : min(n_prof, d + 8)])),
            )

    # 1. Build-up antes de um drop na zona solo ou riser forte
    chosen_riser: tuple[int, int] | None = None
    matched_drop: int | None = primary_solo_drop
    for r0, h in track.risers:
        if r0 >= solo_start + 4 and h <= solo_end - 4 and not _in_cut(r0, h, cuts):
            near_drops = [d for d in solo_drops if abs(h - d) <= 4]
            if near_drops:
                chosen_riser = (r0, h)
                matched_drop = min(near_drops, key=lambda d: abs(h - d))
                break
            if chosen_riser is None:
                chosen_riser = (r0, h)

    if chosen_riser is not None and add_fx:
        r0, h = chosen_riser
        dur = max(2, min(4, h - r0))
        start_b = max(0, min(n_prof - 1, h - dur))
        end_b = max(start_b + 1, min(n_prof, h))
        perc = float(np.mean(track.profile.percussive_ratio[start_b:end_b]))
        voc = float(np.mean(track.profile.vocal_activity[start_b:end_b]))
        drum_mean = track.instrument_mean("drum", start_b, end_b)
        drums_ok = (drum_mean is None and perc >= 0.34) or (drum_mean is not None and drum_mean >= 0.25)
        stutter_safe = voc < 0.38 and drums_ok

        if creativity == "subtle":
            fx.append(EffectSpec(
                kind="filter_sweep",
                at_beat=float(start_b),
                duration_beats=float(dur),
                params={"mode": "hp", "start_hz": 70.0, "end_hz": 1800.0, "q": 1.3},
            ))
        else:
            # Escolhe entre os efeitos acusticamente compatíveis com a janela, variando entre faixas
            choice = track_index % 4
            if choice == 0 and stutter_safe and perc >= 0.36:
                fx.append(EffectSpec(
                    kind="beat_repeat",
                    at_beat=float(start_b),
                    duration_beats=float(dur),
                    params={"divisions": [0.5, 0.25, 0.125], "hpf_start_hz": 160.0, "hpf_end_hz": 2400.0},
                ))
            elif choice == 2 and stutter_safe:
                fx.append(EffectSpec(
                    kind="slip_roll",
                    at_beat=float(start_b),
                    duration_beats=float(dur),
                    params={"loop_beats": 0.5, "hpf_start_hz": 140.0, "hpf_end_hz": 2000.0},
                ))
            elif choice in (0, 1):
                riser_dur = float(min(8, max(4, h - solo_start - 2)))
                fx.append(EffectSpec(
                    kind="noise_riser",
                    at_beat=float(max(solo_start + 2, h - int(riser_dur))),
                    duration_beats=riser_dur,
                    params={"mode": "up", "start_hz": 260.0, "end_hz": 7800.0, "q": 2.4, "level": 0.24},
                ))
            else:
                fx.append(EffectSpec(
                    kind="filter_sweep",
                    at_beat=float(start_b),
                    duration_beats=float(dur),
                    params={"mode": "hp", "start_hz": 65.0, "end_hz": 2100.0, "q": 1.45},
                ))

        # Impacto 808 Sub Drop no downbeat do drop (em festival ou faixas ímpares do club, quando há grave real)
        if (
            matched_drop is not None
            and solo_start + 4 <= matched_drop <= solo_end - 4
            and not _in_cut(matched_drop, matched_drop + 2, cuts)
            and (creativity == "festival" or (creativity == "club" and track_index % 2 == 1))
        ):
            bass_after = track.instrument_mean("bass", matched_drop, matched_drop + 4)
            if bass_after is None or bass_after >= 0.22:
                fx.append(EffectSpec(
                    kind="sub_drop",
                    at_beat=float(matched_drop),
                    duration_beats=2.0,
                    params={"start_hz": 90.0, "end_hz": 36.0, "level": 0.32, "decay_beats": 2.0},
                ))

    # 2. Textura criativa em breakdown (Phaser ou Trance Gate, evitando picotar vocal denso com gate)
    if add_fx and creativity != "subtle":
        for sec in track.sections:
            if sec.label != "breakdown" or sec.beats < 8:
                continue
            b0 = max(solo_start + 4, sec.start_beat)
            b1 = min(solo_end - 4, sec.end_beat)
            if b1 - b0 < 8 or _in_cut(b0, b0 + 8, cuts):
                continue
            if any(not (b0 + 8 <= f.at_beat or b0 >= f.at_beat + f.duration_beats) for f in fx):
                continue
            if creativity == "festival" or track_index % 2 == 0:
                voc_bd = float(np.mean(track.profile.vocal_activity[b0 : min(n_prof, b0 + 8)]))
                use_gate = creativity == "festival" and voc_bd < 0.42
                fx.append(EffectSpec(
                    kind="trans_gate" if use_gate else "phaser",
                    at_beat=float(b0),
                    duration_beats=8.0,
                    params=(
                        {"subdivision": 0.25, "duty": 0.45, "depth": 0.72, "pattern": [1, 0, 1, 1, 0, 1, 0, 1]}
                        if use_gate
                        else {"period_beats": 8.0, "feedback": 0.42, "mix": 0.48}
                    ),
                ))
            break

    # 3. Loop criativo solo (ex.: gancho pré-drop ou repetição de frase) com proteção de borda vocal
    if allow_loops and creativity != "subtle" and (solo_end - solo_start) >= 32:
        for lc in track.loop_candidates:
            if lc.kind not in ("buildup_groove", "vocal_hook"):
                continue
            if lc.start_beat < solo_start + 4 or lc.start_beat + lc.length_beats > solo_end - 8:
                continue
            if _in_cut(lc.start_beat, lc.start_beat + lc.length_beats, cuts):
                continue
            is_odd_track = (track_index % 2) == 1
            if creativity != "festival" and is_odd_track and lc.score < 0.55 and lc.kind != "buildup_groove":
                continue
            lp_len_i = int(min(4, lc.length_beats))
            vbc = vocal_boundary_cleanliness(track.profile, lc.start_beat, lp_len_i)
            voc_lp = float(np.mean(track.profile.vocal_activity[lc.start_beat : min(n_prof, lc.start_beat + lp_len_i)]))
            if lc.kind == "buildup_groove" and voc_lp >= 0.42:
                continue
            if vbc < 0.45:
                continue
            lp_end = lc.start_beat + lc.length_beats
            # `buildup_roll` pode coexistir com `noise_riser`, mas evita conflito com outros Insert FX
            blocking_fx = [
                f for f in fx
                if not (lc.kind == "buildup_groove" and f.kind == "noise_riser")
            ]
            if any(not (lp_end <= f.at_beat or lc.start_beat >= f.at_beat + f.duration_beats) for f in blocking_fx):
                continue
            loops.append(LoopSpec(
                at_beat=float(lc.start_beat),
                length_beats=float(lp_len_i),
                repeats=2,
                mode="roll_halving" if lc.kind == "buildup_groove" else "repeat",
                role="buildup_roll" if lc.kind == "buildup_groove" else "solo_hook",
            ))
            break

    return tuple(fx), tuple(loops)


@dataclass(frozen=True)
class WindowContext:
    """Medidas da janela de uma transição que o estilo, os loops e os stems usam."""

    win_a: tuple[int, int]
    win_b: tuple[int, int]
    drums_in_both: bool
    delivered_drops_b: list[int]
    delivers_drop_b: bool
    b_scale: float
    loop_out_cand: LoopSpec | None
    loop_in_cand: LoopSpec | None
    pa: BeatSpectralProfile
    pb: BeatSpectralProfile
    perc_avg: float
    tiv_sim: float
    rhythm_align: float


def window_context(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    archetype: str,
    opt: PlanOptions,
) -> WindowContext:
    win_a = (cue_out_a - n_beats, cue_out_a)
    win_b = (cue_in_b, cue_in_b + n_beats)

    # Presença de bateria nas janelas (Apple `instrumentActivity`); None sem esses dados.
    # Troca de bateria só faz sentido com bateria tocando nos dois decks
    drum_a = a.instrument_mean("drum", *win_a)
    drum_b = b.instrument_mean("drum", *win_b)
    drums_in_both = drum_a is None or drum_b is None or (drum_a >= 0.25 and drum_b >= 0.25)

    drops_b = _track_drops(b)
    delivered_drops_b = [d for d in drops_b if cue_in_b - 2 <= d <= cue_in_b + n_beats + 4]
    delivers_drop_b = archetype in DROP_ARCHETYPES and bool(delivered_drops_b)

    # Escala half/double-time para contexto DDSP e seleção de loops
    b_scale = resolve_tempo_scale(a.bpm, b.bpm)
    if b_scale == 0.5 and (len(b.profile) < 4 or cue_in_b + 2 * n_beats > len(b.profile)):
        b_scale = 1.0

    # Verifica candidatos limpos de Loop-Out (A) e Loop-In Tease (B). Sem teaser quando a virada entrega
    # um drop de B: o loop-in atrasa B em 4 a 16 batidas e o drop sairia do ponto de troca.
    loop_out_cand = (
        find_best_loop_out(a, cue_out_a, n_beats, creativity=opt.creativity)
        if opt.allow_loops
        else None
    )
    loop_in_cand = (
        find_best_loop_in(b, cue_in_b, n_beats, creativity=opt.creativity)
        if opt.allow_loops and not delivers_drop_b
        else None
    )

    # Medidas acústicas da janela exata (percussão, TIV, alinhamento forte/fraco)
    pa = a.profile.slice_beats(cue_out_a - n_beats, cue_out_a)
    pb = b.profile.slice_beats(cue_in_b, cue_in_b + n_beats)
    perc_avg = 0.5 * (float(np.mean(pa.percussive_ratio)) + float(np.mean(pb.percussive_ratio)))
    tiv_sim = float(np.mean(tiv_beatwise_similarity(pa.chroma, pb.chroma)))
    rhythm_align = strong_weak_beat_alignment_score(a.profile, b.profile, cue_out_a, cue_in_b, n_beats)
    return WindowContext(
        win_a=win_a,
        win_b=win_b,
        drums_in_both=drums_in_both,
        delivered_drops_b=delivered_drops_b,
        delivers_drop_b=delivers_drop_b,
        b_scale=b_scale,
        loop_out_cand=loop_out_cand,
        loop_in_cand=loop_in_cand,
        pa=pa,
        pb=pb,
        perc_avg=perc_avg,
        tiv_sim=tiv_sim,
        rhythm_align=rhythm_align,
    )


def _rule_style(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_dec: CuePairDecision,
    ctx: WindowContext,
    opt: PlanOptions,
    *,
    stems_available: bool,
) -> TransitionStyle:
    """Estilo da regra fixa (modelo acústico) para a janela."""
    return infer_acoustic_style_target(
        a.bpm,
        b.bpm,
        cue_dec.vocal_overlap,
        ctx.perc_avg,
        cue_dec.energy_jump,
        has_loop_out=ctx.loop_out_cand is not None,
        creativity=opt.creativity,
        archetype=cue_dec.archetype,
        has_loop_in=ctx.loop_in_cand is not None,
        has_stems=stems_available,
        tiv_similarity=ctx.tiv_sim,
    )


def _learned_style(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    rule: TransitionStyle,
    opt: PlanOptions,
    *,
    shift_a: int,
    shift_b: int,
) -> tuple[TransitionStyle, bool]:
    """Modelo embutido: a decisão da regra vem primeiro; só muda onde o usuário já preferiu outro."""
    style_model = opt.style_model
    if style_model is None or style_model.is_empty:
        return rule, False
    z, _ = transition_features(
        a, b, cue_out_a, cue_in_b, n_beats, bpm_a=a.bpm, bpm_b=b.bpm, shift_a=shift_a, shift_b=shift_b,
    )
    learned = style_model.decide(z, rule)
    return learned, learned != rule


def engine_style_for_window(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    beats: int,
    *,
    options: PlanOptions,
    shift_a: int = 0,
    shift_b: int = 0,
) -> tuple[TransitionStyle, bool]:
    """O estilo que o motor escolheria NESTA janela: a regra completa do planner + o modelo embutido.

    É a mesma decisão do laço de `AutoMixPlanner.plan` (sem a rotação de variedade, que olha o setlist
    inteiro, e sem a `TransitionPolicyNet` da CLI). Devolve `(estilo, veio_do_modelo_embutido)`.
    """
    cue_dec = evaluate_cue_pair(
        a, b, cue_out_a, cue_in_b, beats, mix_mode=options.mix_mode, creativity=options.creativity,
    )
    ctx = window_context(a, b, int(cue_out_a), int(cue_in_b), int(beats), cue_dec.archetype, options)
    stems_available = options.use_stems or _demucs_available()
    rule = _rule_style(a, b, cue_dec, ctx, options, stems_available=stems_available)
    return _learned_style(
        a, b, int(cue_out_a), int(cue_in_b), int(beats), rule, options, shift_a=shift_a, shift_b=shift_b,
    )


def choice_problem(a: TrackAnalysis, b: TrackAnalysis, choice: TransitionChoice, min_cue_in_a: int) -> str | None:
    """Por que a escolha não cabe na cadeia (texto curto), ou None se cabe.

    `min_cue_in_a` é a batida em que A fica livre: a entrada de A mais a transição anterior. São as mesmas
    regras que `select_cue_pair` aplica aos candidatos dele (o resto é conferido por `MixPlan.validate`).
    """
    na, nb = len(a.profile), len(b.profile)
    beats = int(choice.beats)
    if choice.style not in TRANSITION_STYLES:
        return f"estilo desconhecido: {choice.style!r}"
    if beats < 4:
        return f"{beats} batidas é curto demais (mínimo 4)"
    min_solo_pad = 12 if na >= min_cue_in_a + beats + 12 else 4
    min_out_a = min(na, max(min_cue_in_a + beats + min_solo_pad, beats))
    if choice.cue_out_a > na:
        return f"a saída de A (batida {choice.cue_out_a}) passa do fim da faixa ({na} batidas)"
    if choice.cue_out_a < min_out_a:
        return (
            f"a saída de A (batida {choice.cue_out_a}) vem cedo demais: A só fica livre na batida {min_cue_in_a} "
            f"(entrada + transição anterior) e precisa de {min_solo_pad} batidas solo + {beats} de transição, "
            f"então a saída mínima é a batida {min_out_a}"
        )
    max_in_b = max(0, nb - beats - 4)
    if not 0 <= choice.cue_in_b <= max_in_b:
        return (
            f"a entrada de B (batida {choice.cue_in_b}) não deixa {beats} + 4 batidas até o fim de B "
            f"({nb} batidas; entrada máxima {max_in_b})"
        )
    return None


def _ordered_by_files(analyses: list[TrackAnalysis], order: list[str]) -> list[TrackAnalysis]:
    by_file = {a.file: a for a in analyses}
    if len(order) != len(analyses) or len(set(order)) != len(order) or any(f not in by_file for f in order):
        raise ValueError("a ordem precisa conter cada faixa do set exatamente uma vez")
    return [by_file[f] for f in order]


_NO_MASHUP = MashupCheck(False, "mashup não pedido")


class AutoMixPlanner:
    """Planejador automático inteligente de sets DJ com trechos, loops, FX, grafo e ML/DDSP."""

    def __init__(self, options: PlanOptions | None = None):
        self.opt = options or PlanOptions()
        self._policy_net: TransitionPolicyNet | None = None
        if self.opt.model_path is not None and Path(self.opt.model_path).exists():
            self._policy_net = TransitionPolicyNet.load_checkpoint(self.opt.model_path, device="cpu")

    def plan(
        self,
        analyses: list[TrackAnalysis],
        analysis_paths: dict[str, str] | None = None,
        *,
        should_cancel: CancelCheck | None = None,
        directives: PlanDirectives | None = None,
        strict: bool = True,
    ) -> MixPlan:
        """Monta o `MixPlan`. `should_cancel` é conferido a cada transição e a cada passo de DDSP.

        `directives` traz decisões tomadas fora do motor (ex.: pela IA): a ordem, a entrada da primeira faixa
        e, por transição, a janela e o estilo. O resto (pitch, loops, stems, FX, DDSP, rampa, cortes, FX solo)
        segue igual. Uma escolha que não cabe levanta `PlanDirectiveError` (`strict`) ou fica com a decisão
        do motor (`strict=False`); os índices trocados ficam em `self.fallbacks` (índice, motivo).
        """
        if not analyses:
            raise ValueError("nenhuma faixa analisada fornecida para planejar o set")

        self.fallbacks: list[tuple[int, str]] = []
        # Batida em que a faixa que sai fica livre em cada transição (entrada + transição anterior)
        self.a_free_beats: dict[int, int] = {}
        from_llm = directives is not None and directives.origin == "llm"
        if directives is not None and directives.order is not None:
            ordered = _ordered_by_files(analyses, directives.order)
        else:
            ordered = sequence_tracks(
                analyses,
                arc=self.opt.energy_arc,
                allow_pitch_shift=self.opt.allow_pitch_shift,
            )
        head = "Setlist escolhido pela IA" if (from_llm and directives is not None and directives.order) else (
            "Setlist otimizado"
        )
        notes: list[str] = [
            (
                f"{head} ({len(ordered)} faixas, arco={self.opt.energy_arc}, "
                f"modo={self.opt.mix_mode}, criatividade={self.opt.creativity})."
            ),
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

        # Na primeira faixa em quick_mix/festival, já entra no melhor trecho
        if self.opt.mix_mode in ("quick_mix", "festival") and len(ordered[0].profile) >= 80 and ordered[0].highlights:
            cue_ins[0] = ordered[0].grid.snap_to_bar(max(0, ordered[0].highlights[0].start_beat))
        if directives is not None and directives.first_cue_in is not None:
            first = int(directives.first_cue_in)
            if 0 <= first <= len(ordered[0].profile) - 16:
                cue_ins[0] = first
            elif strict:
                raise PlanDirectiveError(0, f"a primeira faixa não pode entrar na batida {first}")
            else:
                self.fallbacks.append((0, f"a primeira faixa não pode entrar na batida {first}"))

        # Garante que a última faixa vá até o final natural (ou fim do highlight em quick_mix/festival)
        cue_outs[-1] = max(cue_ins[-1] + 8, len(ordered[-1].profile) - 1)

        recent_styles: list[TransitionStyle] = []
        learned_count = 0  # transições em que o modelo embutido trocou o estilo da regra
        min_sustain_until_a: int | None = None
        prev_was_mashup = False
        stems_available = self.opt.use_stems or _demucs_available()
        neural_stems = _demucs_available()

        for i in range(n - 1):
            raise_if_cancelled(should_cancel)
            a = ordered[i]
            b = ordered[i + 1]
            t_id_a = f"t{i + 1}"
            t_id_b = f"t{i + 2}"

            # Compatibilidade harmônica (considerando pitch-shift já aplicado em A)
            eff_key_a = a.key.transpose(pitch_shifts[i])
            hm = harmonic_compatibility(eff_key_a, b.key, allow_pitch_shift=self.opt.allow_pitch_shift)
            pitch_shifts[i + 1] = hm.pitch_shift if self.opt.allow_pitch_shift else 0

            prev_tr_beats = transitions[i - 1].beats if i > 0 else 0
            min_cue_in_a = cue_ins[i] + prev_tr_beats
            self.a_free_beats[i] = min_cue_in_a
            choice = directives.choices.get(i) if directives is not None else None
            if choice is not None:
                problem = choice_problem(a, b, choice, min_cue_in_a)
                if problem is not None:
                    if strict:
                        raise PlanDirectiveError(i, problem)
                    self.fallbacks.append((i, problem))
                    choice = None
            if choice is not None:
                # Janela escolhida fora do motor: só mede (as mesmas medidas do seletor)
                cue_dec = evaluate_cue_pair(
                    a, b, choice.cue_out_a, choice.cue_in_b, choice.beats,
                    mix_mode=self.opt.mix_mode,
                    creativity=self.opt.creativity,
                    min_cue_in_a=min_cue_in_a,
                    min_drop_sustain_until=min_sustain_until_a,
                )
            else:
                cue_dec = select_cue_pair(
                    a, b,
                    camelot_score=hm.score,
                    min_cue_in_a=min_cue_in_a,
                    requested_beats=self.opt.transition_beats,
                    mix_mode=self.opt.mix_mode,
                    creativity=self.opt.creativity,
                    min_drop_sustain_until=min_sustain_until_a,
                )
            cue_outs[i] = cue_dec.cue_out_a
            cue_ins[i + 1] = cue_dec.cue_in_b
            n_beats = cue_dec.transition_beats

            # Faixa que modula (Apple `key_segments`): o que soa junto é o tom DAS JANELAS escolhidas,
            # não o tom global. Recalcula compatibilidade e pitch-shift de B sobre elas.
            win_a = (cue_outs[i] - n_beats, cue_outs[i])
            win_b = (cue_ins[i + 1], cue_ins[i + 1] + n_beats)
            if a.has_modulation or b.has_modulation:
                eff_key_a = a.key_at_range(*win_a).transpose(pitch_shifts[i])
                hm = harmonic_compatibility(
                    eff_key_a, b.key_at_range(*win_b), allow_pitch_shift=self.opt.allow_pitch_shift,
                )
                pitch_shifts[i + 1] = hm.pitch_shift if self.opt.allow_pitch_shift else 0

            wctx = window_context(a, b, cue_outs[i], cue_ins[i + 1], n_beats, cue_dec.archetype, self.opt)
            drums_in_both = wctx.drums_in_both

            # Turrell et al. (2025): se esta transição entregou um drop em B, sustenta >= 32 batidas antes de sair
            delivered_drops_b = wctx.delivered_drops_b
            delivers_drop_b = wctx.delivers_drop_b
            if delivers_drop_b:
                anchor = drop_delivery_beat(cue_ins[i + 1], n_beats)
                target_drop_b = min(delivered_drops_b, key=lambda d: abs(d - anchor))
                min_sustain_until_a = target_drop_b + 32
            elif delivered_drops_b and cue_dec.archetype != "drop_x_intro_buildup":
                min_sustain_until_a = delivered_drops_b[0] + 32
            else:
                min_sustain_until_a = None

            b_scale = wctx.b_scale
            loop_out_cand = wctx.loop_out_cand
            loop_in_cand = wctx.loop_in_cand
            pa, pb = wctx.pa, wctx.pb
            perc_avg, tiv_sim, rhythm_align = wctx.perc_avg, wctx.tiv_sim, wctx.rhythm_align

            # Predição do estilo de transição (Rede Neural se disponível, senão modelo acústico)
            init_curves = None
            policy_probs: dict[TransitionStyle, float] = {}
            style_learned = False
            if choice is not None:
                # Estilo decidido fora do motor; mashup pedido vira `stem_vocal_bridge` (como o motor converte)
                style = "stem_vocal_bridge" if choice.mashup else choice.style
            elif self._policy_net is not None:
                ctx = build_transition_context(
                    a.profile, b.profile, cue_outs[i], cue_ins[i + 1], n_beats,
                    bpm_a=a.bpm, bpm_b=b.bpm, camelot_score=hm.score,
                    loop_a=loop_out_cand, loop_b=loop_in_cand, b_scale=b_scale,
                )
                style, policy_probs, init_curves = self._policy_net.predict(ctx)
            else:
                rule = _rule_style(a, b, cue_dec, wctx, self.opt, stems_available=stems_available)
                # Modelo embutido: a decisão da regra acima vem primeiro; só muda onde o usuário já preferiu outro
                style, style_learned = _learned_style(
                    a, b, cue_outs[i], cue_ins[i + 1], n_beats, rule, self.opt,
                    shift_a=pitch_shifts[i], shift_b=pitch_shifts[i + 1],
                )
                if style_learned:
                    learned_count += 1

            # Variedade estilística (executa COM ou SEM PolicyNet, evitando 3 idênticos seguidos fora de `subtle`).
            # Não mexe num estilo decidido fora do motor.
            if (
                choice is None
                and self.opt.creativity != "subtle"
                and len(recent_styles) >= 2
                and recent_styles[-1] == style
                and recent_styles[-2] == style
            ):
                scored_alts: list[tuple[float, TransitionStyle]] = []
                n_pool = len(_STYLE_ROTATION_POOL)
                for p_idx, cand_style in enumerate(_STYLE_ROTATION_POOL):
                    if cand_style == style:
                        continue
                    if cand_style == "loop_out_blend" and (
                        not self.opt.allow_loops or (loop_out_cand is None and loop_in_cand is None)
                    ):
                        continue
                    fit = float(policy_probs.get(cand_style, 0.0)) * 1.4
                    if cand_style in recent_styles[-2:]:
                        fit -= 0.70
                    elif cand_style in recent_styles[-4:]:
                        fit -= 0.25
                    # Rotação balanceada entre estilos para cobrir o vocabulário inteiro ao longo do set
                    if (p_idx - i) % n_pool == 0:
                        fit += 0.16
                    if cand_style == "loop_out_blend" and loop_out_cand is not None:
                        fit += 0.26 + (0.12 if loop_in_cand is not None else 0.0)
                    elif cand_style == "riser_drop_swap" and (
                        cue_dec.archetype in ("drop_outro_x_buildup_drop", "drop_x_drop")
                        or cue_dec.energy_jump > 0.06
                        or perc_avg >= 0.42
                    ):
                        fit += 0.28
                    elif cand_style == "drop_swap" and (
                        cue_dec.archetype in ("drop_x_drop", "drop_outro_x_buildup_drop")
                        or cue_dec.energy_jump > 0.04
                    ):
                        fit += 0.24
                    elif cand_style == "filter_sweep":
                        fit += 0.20 + (0.10 if tiv_sim < 0.72 else 0.0)
                    elif cand_style == "echo_out":
                        fit += 0.18 + (0.12 if (cue_dec.vocal_overlap > 0.12 or hm.score < 0.75) else 0.0)
                    elif cand_style == "stem_vocal_bridge" and (stems_available or cue_dec.vocal_overlap > 0.12):
                        fit += 0.22 + (0.12 if cue_dec.vocal_overlap > 0.15 else 0.0)
                    elif cand_style == "eq_blend" and hm.score >= 0.65:
                        fit += 0.22 + (0.10 if tiv_sim >= 0.70 else 0.0)
                    elif cand_style == "bass_swap":
                        fit += 0.12
                    scored_alts.append((fit, cand_style))
                if scored_alts:
                    scored_alts.sort(key=lambda item: item[0], reverse=True)
                    new_style = scored_alts[0][1]
                    if new_style != style:
                        style = new_style
                        init_curves = None

            recent_styles.append(style)

            # Efeitos, Loops e Stems determinados ANTES da otimização DDSP para contexto fiel
            fx_out: EffectSpec | None = None
            fx_in: EffectSpec | None = None
            loop_a: LoopSpec | None = None
            loop_b: LoopSpec | None = None
            use_stems = False if style == "crossfade" else (self.opt.use_stems or (style == "stem_vocal_bridge"))
            stem_mode: str = "none"

            tail_b = 4.0 if n_beats >= 16 else 2.0
            if style == "echo_out":
                fx_out = EffectSpec(
                    kind="spiral_echo" if self.opt.creativity == "festival" else "echo_out",
                    at_beat=float(max(0, n_beats - min(8, n_beats // 2))),
                    duration_beats=float(min(8, max(2, n_beats // 2))),
                    params=(
                        {
                            "subdivision": 0.5, "feedback": 0.58, "wet_mix": 0.72,
                            "pitch_ratio": 1.05, "tail_beats": tail_b,
                        }
                        if self.opt.creativity == "festival"
                        else {
                            "subdivision": 0.75, "feedback": 0.52, "wet_mix": 0.75,
                            "dry_fade_start": 0.25, "tail_beats": tail_b,
                        }
                    ),
                )
            elif style == "filter_sweep":
                # A varredura de filtro HPF (A) / LPF (B) é feita diretamente pelas curvas DDSP (`filter_a_knob` /
                # `filter_b_knob`), sem duplicar um insert `fx_out="filter_sweep"` em série.
                fx_out = None
            elif style == "vinyl_brake_cut":
                brake_len = min(2.0, n_beats * 0.25)
                fx_out = EffectSpec(
                    kind="vinyl_brake",
                    at_beat=float(max(0.0, n_beats * 0.5 - brake_len)),
                    duration_beats=float(brake_len),
                    params={"curve_power": 2.2},
                )
            elif style == "backspin_cut":
                spin_len = min(2.0, max(1.0, n_beats * 0.25))
                fx_out = EffectSpec(
                    kind="backspin",
                    at_beat=float(max(0.0, n_beats * 0.5 - spin_len)),
                    duration_beats=float(spin_len),
                    params={"speed_end": 5.5, "curve_power": 2.2},
                )
            elif style == "riser_drop_swap":
                riser_len = float(min(8, max(2, n_beats // 2)))
                fx_out = EffectSpec(
                    kind="noise_riser",
                    at_beat=float(max(0.0, n_beats * 0.5 - riser_len)),
                    duration_beats=riser_len,
                    params={"mode": "up", "start_hz": 260.0, "end_hz": 8400.0, "q": 2.6, "level": 0.28},
                )
                if self.opt.creativity != "subtle" and n_beats >= 8:
                    fx_in = EffectSpec(
                        kind="sub_drop",
                        at_beat=float(n_beats // 2),
                        duration_beats=min(2.0, float(n_beats - n_beats // 2)),
                        params={"start_hz": 90.0, "end_hz": 35.0, "level": 0.34, "decay_beats": 2.0},
                    )

            # Loops de transição: Loop-Out (A), Active Loop-In Tease (B) e Dual-Loop em blends estendidos
            allow_loop_b = (
                self.opt.allow_loops and self.opt.creativity != "subtle" and n_beats >= 12 and not delivers_drop_b
            )
            if choice is not None and choice.mashup:
                pass  # o mashup pede a virada sem loops (`check_mashup`)
            elif style == "loop_out_blend":
                loop_a = loop_out_cand or find_best_loop_out(
                    a, cue_outs[i], n_beats, creativity=self.opt.creativity,
                )
                if allow_loop_b:
                    loop_b = loop_in_cand or find_best_loop_in(
                        b, cue_ins[i + 1], n_beats, creativity=self.opt.creativity,
                    )
            elif style in ("bass_swap", "eq_blend", "filter_sweep", "stem_vocal_bridge") and allow_loop_b:
                extended_blend = (
                    n_beats >= 32
                    or (self.opt.creativity == "festival" and n_beats >= 16)
                    or (style in ("eq_blend", "filter_sweep") and n_beats >= 16 and loop_in_cand is not None)
                )
                if extended_blend and loop_in_cand is not None:
                    loop_b = loop_in_cand
                    # Dual-Loop (loop_a + loop_b) quando ambos os decks possuem grooves limpos
                    if loop_out_cand is not None and (
                        n_beats >= 32 or self.opt.creativity == "festival" or cue_dec.vocal_overlap > 0.12
                    ):
                        loop_a = loop_out_cand

            # Seleção de stems (`vocal_bridge_a`, `vocal_duck_a` e `drum_swap`)
            vb_mean = float(np.mean(pb.vocal_activity))
            va_mean = float(np.mean(pa.vocal_activity))
            if style == "stem_vocal_bridge":
                use_stems = True
                if drums_in_both and va_mean < 0.10 and vb_mean < 0.10 and (tiv_sim < 0.65 or rhythm_align < 0.65):
                    stem_mode = "drum_swap"
                else:
                    stem_mode = "vocal_bridge_a" if vb_mean < 0.20 else "vocal_duck_a"
            elif stems_available and style in ("bass_swap", "eq_blend", "filter_sweep", "loop_out_blend", "drop_swap"):
                if cue_dec.vocal_overlap > 0.22 and loop_a is None:
                    use_stems = True
                    stem_mode = "vocal_duck_a" if vb_mean >= 0.20 else "vocal_bridge_a"
                elif drums_in_both and self.opt.creativity != "subtle" and (
                    tiv_sim < 0.68
                    or hm.score < 0.72
                    or rhythm_align < 0.62
                    or (self.opt.use_stems and perc_avg >= 0.45 and tiv_sim < 0.80)
                ):
                    use_stems = True
                    stem_mode = "drum_swap"

            # Mashup: a voz de A sobre o instrumental de B (`planner/mashup.py`).
            # - Numa escolha de fora do motor, só vira mashup quando foi pedido;
            # - No motor automático, evita dois mashups seguidos e respeita `allow_mashups`;
            # - Se a janela padrão não casou (ex.: `cue_selector` escolheu outro sem voz), procura uma janela
            #   dedicada de mashup (gancho vocal de A × groove instrumental de B) em `club`/`festival`.
            if choice is not None:
                if choice.mashup:
                    mashup, mashup_hm = resolve_mashup_pitch(
                        a, b, cue_outs[i], cue_ins[i + 1], n_beats,
                        style=style,
                        pitch_a=pitch_shifts[i],
                        hm=hm,
                        allow_pitch_shift=self.opt.allow_pitch_shift,
                        b_scale=b_scale,
                        has_loops=loop_a is not None or loop_b is not None,
                        creativity=self.opt.creativity,
                        neural_stems=neural_stems,
                        delivers_drop_b=delivers_drop_b,
                        allow_mashups=self.opt.allow_mashups,
                    )
                else:
                    mashup, mashup_hm = _NO_MASHUP, hm
            elif not self.opt.allow_mashups:
                mashup, mashup_hm = MashupCheck(False, "mashups desativados"), hm
            elif prev_was_mashup:
                mashup, mashup_hm = MashupCheck(False, "evita mashups consecutivos"), hm
            else:
                mashup, mashup_hm = resolve_mashup_pitch(
                    a, b, cue_outs[i], cue_ins[i + 1], n_beats,
                    style=style,
                    pitch_a=pitch_shifts[i],
                    hm=hm,
                    allow_pitch_shift=self.opt.allow_pitch_shift,
                    b_scale=b_scale,
                    has_loops=loop_a is not None or loop_b is not None,
                    creativity=self.opt.creativity,
                    neural_stems=neural_stems,
                    delivers_drop_b=delivers_drop_b,
                    allow_mashups=self.opt.allow_mashups,
                )
                if (
                    not mashup.ok
                    and not delivers_drop_b
                    and style in MASHUP_STYLES
                    and loop_a is None
                    and loop_b is None
                ):
                    dedicated = find_mashup_cue_pair(
                        a, b,
                        pitch_a=pitch_shifts[i],
                        allow_pitch_shift=self.opt.allow_pitch_shift,
                        n_beats=n_beats,
                        min_cue_in_a=min_cue_in_a,
                        min_drop_sustain_until=min_sustain_until_a,
                        mix_mode=self.opt.mix_mode,
                        creativity=self.opt.creativity,
                        neural_stems=neural_stems,
                        allow_mashups=self.opt.allow_mashups,
                    )
                    if dedicated is not None:
                        cue_dec, mashup, mashup_hm = dedicated
                        cue_outs[i] = cue_dec.cue_out_a
                        cue_ins[i + 1] = cue_dec.cue_in_b
                        n_beats = cue_dec.transition_beats
                        win_a = (cue_outs[i] - n_beats, cue_outs[i])
                        win_b = (cue_ins[i + 1], cue_ins[i + 1] + n_beats)
                        wctx = window_context(
                            a, b, cue_outs[i], cue_ins[i + 1], n_beats, cue_dec.archetype, self.opt,
                        )
                        b_scale = wctx.b_scale
                        loop_a = None
                        loop_b = None
                        if wctx.delivers_drop_b:
                            anchor = drop_delivery_beat(cue_ins[i + 1], n_beats)
                            target_drop_b = min(wctx.delivered_drops_b, key=lambda d: abs(d - anchor))
                            min_sustain_until_a = target_drop_b + 32
                        elif wctx.delivered_drops_b and cue_dec.archetype != "drop_x_intro_buildup":
                            min_sustain_until_a = wctx.delivered_drops_b[0] + 32
                        else:
                            min_sustain_until_a = None

            if choice is not None and choice.mashup and not mashup.ok:
                if strict:
                    raise PlanDirectiveError(i, f"o mashup não cabe nesta janela ({mashup.reason})")
                self.fallbacks.append((i, f"mashup sem efeito: {mashup.reason}"))
            if mashup.ok:
                hm = mashup_hm
                if self.opt.allow_pitch_shift:
                    pitch_shifts[i + 1] = hm.pitch_shift
                style = "stem_vocal_bridge"
                recent_styles[-1] = style
                fx_out = None
                fx_in = None
                loop_a = None
                loop_b = None
                use_stems = True
                stem_mode = "vocal_mashup_a"
            prev_was_mashup = stem_mode == "vocal_mashup_a"

            if self.opt.dry_run:
                # Rascunho: decisões conferidas sem otimizar curvas
                curves = (
                    AutomationCurves.stem_mashup_template(33)
                    if stem_mode == "vocal_mashup_a"
                    else AutomationCurves.equal_power(33)
                )
                ddsp_metrics = {"total": 0.0, "bass_clash": 0.0, "improvement_pct": 0.0}
            elif stem_mode == "vocal_mashup_a":
                # Os stems fazem a virada; as curvas ficam abertas e só são avaliadas, não otimizadas
                curves = AutomationCurves.stem_mashup_template(33)
                ddsp_metrics = evaluate_transition_curves(
                    a.profile, b.profile,
                    cue_out_a=cue_outs[i],
                    cue_in_b=cue_ins[i + 1],
                    n_beats=n_beats,
                    curves=curves,
                    style=style,
                    bpm_a=a.bpm,
                    bpm_b=b.bpm,
                    camelot_score=hm.score,
                    stem_mode=stem_mode,
                    b_scale=b_scale,
                )
            else:
                # Otimização DDSP com contexto real pós-loop, stems, FX e b_scale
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
                    should_cancel=should_cancel,
                    loop_a=loop_a,
                    loop_b=loop_b,
                    stem_mode=stem_mode,
                    b_scale=b_scale,
                    fx_out=fx_out,
                    fx_in=fx_in,
                )

            # Escolha da rampa de andamento
            bpm_diff = effective_bpm_distance(a.bpm, b.bpm)
            ramp_curve: RampCurve = "constant" if bpm_diff < 0.005 else ("s_curve" if n_beats >= 12 else "linear")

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
                loop_a=loop_a,
                loop_b=loop_b,
                curves=curves,
                metrics={
                    "camelot_compat": hm.score,
                    "vocal_overlap": cue_dec.vocal_overlap,
                    "harmonic_clash": cue_dec.harmonic_clash,
                    "ddsp_loss": ddsp_metrics["total"],
                    "ddsp_bass_clash": ddsp_metrics["bass_clash"],
                    "ddsp_improvement_pct": ddsp_metrics["improvement_pct"],
                    # 1.0 = estilo escolhido por um modelo (TransitionPolicyNet da CLI ou o embutido, que trocou a
                    # regra aqui pelo que o usuário preferiu); 0.0 = regra fixa.
                    "style_from_model": (
                        1.0 if choice is None and (self._policy_net is not None or style_learned) else 0.0
                    ),
                    # 1.0 = estilo e janela escolhidos pela IA no modo "Criar com IA"
                    **({"style_from_llm": 1.0} if (choice is not None and from_llm) else {}),
                    **_apple_window_metrics(a, b, win_a, win_b),
                    **(
                        {
                            "mashup_vocal_a": mashup.vocal_a,
                            "mashup_vocal_b": mashup.vocal_b,
                            "mashup_tiv": mashup.tiv,
                            "mashup_level_gap_db": mashup.level_gap_db,
                            **(
                                {"mashup_swap_beat": float(mashup.swap_beat)}
                                if mashup.swap_beat > max(1, a.grid.beats_per_bar)
                                else {}
                            ),
                        }
                        if mashup.ok
                        else {}
                    ),
                },
            ))

            extra_tags: list[str] = []
            if stem_mode == "vocal_mashup_a":
                extra_tags.append("Mashup: voz de A sobre B")
            if loop_a:
                extra_tags.append(f"Loop-Out {loop_a.length_beats:g}b")
            if loop_b:
                extra_tags.append(f"Loop-In {loop_b.length_beats:g}b")
            if fx_out:
                extra_tags.append(f"FX:{fx_out.kind}")
            tag_str = f" [{' · '.join(extra_tags)}]" if extra_tags else ""
            notes.append(
                f"{t_id_a}->{t_id_b}: {style}{tag_str} ({n_beats} batidas, {a.bpm:.1f}->{b.bpm:.1f} BPM, "
                f"{eff_key_a.camelot}->{b.key_at_range(*win_b).transpose(pitch_shifts[i + 1]).camelot} "
                f"[{hm.relation}], "
                f"DDSP {ddsp_metrics['improvement_pct']:+.1f}% vs equal-power)."
            )

        if from_llm and self.fallbacks:
            for idx, why in self.fallbacks:
                notes.append(f"[IA] O motor completou a transição #{idx + 1}: {why}.")
        if learned_count:
            notes.append(
                f"Modelo embutido: {learned_count} transição(ões) com o estilo que você preferiu em votos, "
                "trocas à mão ou revisões anteriores."
            )

        # Constrói TrackEntry com cortes internos, loops criativos e efeitos solo
        entries: list[TrackEntry] = []
        for i, trk in enumerate(ordered):
            t_id = f"t{i + 1}"
            solo_start = cue_ins[i] + (transitions[i - 1].beats if i > 0 else 0)
            solo_end = cue_outs[i] - (transitions[i].beats if i < n - 1 else 0)

            cuts: tuple[BeatCut, ...] = (
                select_internal_cuts(
                    trk, solo_start, solo_end, mix_mode=self.opt.mix_mode, creativity=self.opt.creativity,
                )
                if self.opt.allow_cuts
                else ()
            )
            solo_fx, solo_loops = _schedule_solo_fx_and_loops(
                trk,
                solo_start,
                solo_end,
                track_index=i,
                creativity=self.opt.creativity,
                add_fx=self.opt.add_track_fx,
                allow_loops=self.opt.allow_loops,
                cuts=cuts,
            )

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
                loops=solo_loops,
                cuts=cuts,
            ))

        master = MasterConfig(
            sample_rate=self.opt.sample_rate,
            target_lufs=self.opt.target_lufs,
            true_peak_db=self.opt.true_peak_db,
            energy_arc=self.opt.energy_arc,
            mix_mode=self.opt.mix_mode,
            creativity=self.opt.creativity,
        )
        plan = MixPlan(tracks=entries, transitions=transitions, master=master, notes=notes)
        plan.validate()
        return plan

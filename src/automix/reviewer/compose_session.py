"""Estado determinístico da composição de um mix pela IA (modo "Criar com IA").

A IA escolhe a ordem das músicas e, por transição, uma janela (onde A sai, onde B entra, quantas batidas) e
um estilo. Ela só escolhe entre opções que o motor calcula (`rank_cue_pairs`): pontos alinhados ao compasso,
com as medidas que o motor usa. O envio é conferido pelo mesmo laço do planner em modo rascunho
(`PlanOptions.dry_run`), então o que passa aqui monta igual na hora de verdade.

Sem LLM e sem rede: o agente (`composer.py`) só chama estes métodos.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..cancellation import CancelCheck
from ..domain import TRANSITION_STYLES, MixPlan, TrackAnalysis, harmonic_compatibility
from ..planner.auto import (
    AutoMixPlanner,
    PlanOptions,
    _demucs_available,
    choice_problem,
    engine_style_for_window,
    window_context,
)
from ..planner.cue_selector import CuePairDecision, _track_drops, choose_transition_length, rank_cue_pairs
from ..planner.directives import PlanDirectiveError, PlanDirectives, TransitionChoice
from ..planner.mashup import find_mashup_cue_pair, resolve_mashup_pitch
from ..planner.sequencer import (
    edge_harmonic_score,
    effective_bpm_distance,
    target_energy_curve,
    track_energy,
    transition_edge_score,
)

# Provisórios (sem fonte): quantas janelas mostrar por duração, quantos vizinhos por faixa e as durações
# oferecidas no modo Auto além da sugerida pelo motor.
OPTIONS_PER_LENGTH = 3
NEIGHBORS_PER_TRACK = 5
AUTO_LENGTHS: tuple[int, ...] = (8, 16, 32)
NEAREST_FEASIBLE = 3


class ComposeFailed(RuntimeError):
    """A IA não chegou a enviar uma ordem válida: não há mix para montar."""


def _clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def _section_at(track: TrackAnalysis, beat: int) -> str:
    for sec in track.sections:
        if sec.start_beat <= beat < sec.end_beat:
            return sec.label
    return "fim" if track.sections and beat >= track.sections[-1].end_beat else "-"


def _point(track: TrackAnalysis, beat: int) -> dict[str, Any]:
    return {"beat": int(beat), "time": _clock(track.grid.time(beat)), "section": _section_at(track, beat)}


def _spot(track: TrackAnalysis, beat: int) -> str:
    """Ponto compacto para as opções: "1:17 drop (batida 160)"."""
    return f"{_clock(track.grid.time(beat))} {_section_at(track, beat)} (batida {int(beat)})"


@dataclass(frozen=True)
class TransitionOption:
    """Uma janela possível entre duas faixas, com o que a IA precisa para escolher."""

    option_id: str
    from_alias: str
    to_alias: str
    decision: CuePairDecision
    automix_style: str
    automix_style_learned: bool
    allowed_styles: tuple[str, ...]
    mashup_possible: bool
    mashup_note: str
    a_free_by_beat: int
    delivers_drop_b: bool

    @property
    def beats(self) -> int:
        return self.decision.transition_beats


@dataclass
class Pick:
    """Uma escolha enviada pela IA para a transição `index`."""

    index: int
    option_id: str
    style: str
    mashup: bool = False
    reason: str = ""


@dataclass
class Submission:
    order: list[str]
    picks: dict[int, Pick]
    first_cue_in: int | None
    valid: bool = False


class ComposeSession:
    """O que a IA vê e envia durante a composição. As faixas ganham apelidos curtos (`m1`..`mN`)."""

    def __init__(
        self,
        analyses: list[TrackAnalysis],
        plan_options: PlanOptions,
        *,
        should_cancel: CancelCheck | None = None,
        analysis_paths: dict[str, str] | None = None,
    ) -> None:
        if len(analyses) < 2:
            raise ValueError("a IA precisa de pelo menos 2 músicas para montar um mix")
        self.analyses = list(analyses)
        self.plan_options = plan_options
        self.should_cancel = should_cancel
        self.analysis_paths = dict(analysis_paths or {})  # arquivo de áudio → `.analysis.json` (refs no plano)
        self.aliases: dict[str, TrackAnalysis] = {f"m{i + 1}": a for i, a in enumerate(self.analyses)}
        self.options: dict[str, TransitionOption] = {}
        self.last_submission: Submission | None = None
        self.valid_submission: Submission | None = None  # o último envio que coube inteiro
        self.used_submission: Submission | None = None  # o que `build` montou
        self.submissions = 0
        self.finalized: dict[str, Any] | None = None
        self._alias_of: dict[str, str] = {a.file: alias for alias, a in self.aliases.items()}
        self._pair_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._ids_by_window: dict[tuple[str, str, int, int, int], str] = {}
        self._counters: dict[tuple[str, str, int], int] = {}

    # --- Leitura ---

    def _track(self, alias: str) -> TrackAnalysis:
        key = str(alias).strip()
        if key not in self.aliases:
            raise ValueError(f"música '{alias}' não existe (use: {', '.join(self.aliases)})")
        return self.aliases[key]

    @property
    def stems_available(self) -> bool:
        return self.plan_options.use_stems or _demucs_available()

    def library(self) -> list[dict[str, Any]]:
        """Tabela da biblioteca para o prompt inicial."""
        out: list[dict[str, Any]] = []
        for alias, a in self.aliases.items():
            drops = _track_drops(a)
            out.append({
                "track": alias,
                "name": Path(a.file).stem,
                "bpm": round(a.bpm, 2),
                "key": a.key.camelot,
                "key_name": a.key.name,
                "modulates": bool(a.has_modulation),
                "duration": _clock(a.duration),
                "beats": len(a.profile),
                "lufs": round(a.lufs, 1),
                "energy": round(float(track_energy(a)), 3),
                "vocal": round(float(np.mean(a.profile.vocal_activity)), 3) if len(a.profile) else 0.0,
                "drops": [_clock(a.grid.time(d)) for d in drops],
                "sections": [f"{s.label}@{_clock(a.grid.time(s.start_beat))}" for s in a.sections],
            })
        return out

    def neighbors(self) -> dict[str, list[dict[str, Any]]]:
        """As melhores próximas músicas de cada uma (nota global de BPM, harmonia, timbre e energia)."""
        allow = self.plan_options.allow_pitch_shift
        out: dict[str, list[dict[str, Any]]] = {}
        for alias_a, a in self.aliases.items():
            rows = []
            for alias_b, b in self.aliases.items():
                if alias_b == alias_a:
                    continue
                hm = harmonic_compatibility(a.key, b.key, allow_pitch_shift=allow)
                rows.append({
                    "to": alias_b,
                    "score": round(float(transition_edge_score(a, b, allow_pitch_shift=allow)), 3),
                    "camelot": f"{a.key.camelot}->{b.key.camelot}",
                    "harmonic": round(float(edge_harmonic_score(a, b, allow_pitch_shift=allow)), 3),
                    "relation": hm.relation,
                    "bpm_diff_pct": round(100.0 * (np.exp(effective_bpm_distance(a.bpm, b.bpm)) - 1.0), 1),
                    "energy_delta": round(float(track_energy(b) - track_energy(a)), 3),
                })
            rows.sort(key=lambda r: -r["score"])
            out[alias_a] = rows[:NEIGHBORS_PER_TRACK]
        return out

    def target_energy(self) -> list[float]:
        return [round(float(x), 3) for x in target_energy_curve(len(self.analyses), self.plan_options.energy_arc)]

    def inspect_track(self, alias: str) -> dict[str, Any]:
        a = self._track(alias)
        prof = a.profile
        n = len(prof)
        energy = prof.energy_normalized() if n else np.zeros(0)
        blocks = []
        step = 32  # 8 compassos de 4/4
        for s in range(0, n, step):
            e = min(n, s + step)
            blocks.append({
                "from": _clock(a.grid.time(s)),
                "beats": f"{s}-{e}",
                "energy": round(float(np.mean(energy[s:e])), 2),
                "vocal": round(float(np.mean(prof.vocal_activity[s:e])), 2),
                "perc": round(float(np.mean(prof.percussive_ratio[s:e])), 2),
            })
        return {
            "track": alias,
            "name": Path(a.file).stem,
            "bpm": round(a.bpm, 2),
            "key": a.key.camelot,
            "beats": n,
            "beats_per_bar": a.grid.beats_per_bar,
            "sections": [
                {**s.to_dict(), "from": _clock(a.grid.time(s.start_beat))} for s in a.sections
            ],
            "drops": [_point(a, d) for d in _track_drops(a)],
            "risers": [[int(r0), int(r1)] for r0, r1 in a.risers],
            "highlights": [h.to_dict() for h in a.highlights[:4]],
            "entry_points": [_point(a, c) for c in a.cue_in_candidates],
            "exit_points": [_point(a, c) for c in a.cue_out_candidates],
            "loops": [lc.to_dict() for lc in a.loop_candidates[:6]],
            "blocks_8_bars": blocks,
            "key_segments": [ks.to_dict() for ks in a.key_segments],
        }

    # --- Opções por par ---

    def _option_id(self, from_alias: str, to_alias: str, dec: CuePairDecision) -> str:
        win = (from_alias, to_alias, dec.cue_out_a, dec.cue_in_b, dec.transition_beats)
        if win in self._ids_by_window:
            return self._ids_by_window[win]
        ckey = (from_alias, to_alias, dec.transition_beats)
        self._counters[ckey] = self._counters.get(ckey, 0) + 1
        oid = f"{from_alias}>{to_alias}#{dec.transition_beats}.{self._counters[ckey]}"
        self._ids_by_window[win] = oid
        return oid

    def _make_option(self, from_alias: str, to_alias: str, dec: CuePairDecision) -> TransitionOption:
        a, b = self.aliases[from_alias], self.aliases[to_alias]
        opt = self.plan_options
        beats = dec.transition_beats
        win_a = (dec.cue_out_a - beats, dec.cue_out_a)
        win_b = (dec.cue_in_b, dec.cue_in_b + beats)
        ka = a.key_at_range(*win_a) if a.has_modulation else a.key
        kb = b.key_at_range(*win_b) if b.has_modulation else b.key
        hm = harmonic_compatibility(ka, kb, allow_pitch_shift=opt.allow_pitch_shift)
        shift_b = hm.pitch_shift if opt.allow_pitch_shift else 0
        ctx = window_context(a, b, dec.cue_out_a, dec.cue_in_b, beats, dec.archetype, opt)
        style, learned = engine_style_for_window(
            a, b, dec.cue_out_a, dec.cue_in_b, beats, options=opt, shift_a=0, shift_b=shift_b,
        )
        allowed = []
        for s in TRANSITION_STYLES:
            if s == "loop_out_blend" and not (opt.allow_loops and (ctx.loop_out_cand or ctx.loop_in_cand)):
                continue
            if s == "stem_vocal_bridge" and not self.stems_available:
                continue
            allowed.append(s)
        mash, _ = resolve_mashup_pitch(
            a, b, dec.cue_out_a, dec.cue_in_b, beats,
            style="stem_vocal_bridge",
            pitch_a=0,
            hm=hm,
            allow_pitch_shift=opt.allow_pitch_shift,
            b_scale=ctx.b_scale,
            has_loops=False,
            creativity=opt.creativity,
            neural_stems=_demucs_available(),
            delivers_drop_b=ctx.delivers_drop_b,
            allow_mashups=opt.allow_mashups,
        )
        oid = self._option_id(from_alias, to_alias, dec)
        option = TransitionOption(
            option_id=oid,
            from_alias=from_alias,
            to_alias=to_alias,
            decision=dec,
            automix_style=style,
            automix_style_learned=learned,
            allowed_styles=tuple(allowed),
            mashup_possible=mash.ok,
            mashup_note=mash.reason,
            a_free_by_beat=self._latest_a_free(a, b, dec, style),
            delivers_drop_b=ctx.delivers_drop_b,
        )
        self.options[oid] = option
        return option

    @staticmethod
    def _latest_a_free(a: TrackAnalysis, b: TrackAnalysis, dec: CuePairDecision, style: str) -> int:
        """A maior batida em que A pode ficar livre (entrada + transição anterior) para esta janela caber."""
        choice = TransitionChoice(dec.cue_out_a, dec.cue_in_b, dec.transition_beats, style)  # type: ignore[arg-type]
        for m in range(int(dec.cue_out_a), -1, -1):
            if choice_problem(a, b, choice, m) is None:
                return m
        return -1

    def _option_view(self, o: TransitionOption) -> dict[str, Any]:
        """Uma opção como a IA vê: compacta (num set de 15 músicas são ~130 opções num turno só)."""
        a, b = self.aliases[o.from_alias], self.aliases[o.to_alias]
        d = o.decision
        view: dict[str, Any] = {
            "id": o.option_id,
            "beats": d.transition_beats,
            "a_out": _spot(a, d.cue_out_a),
            "b_in": _spot(b, d.cue_in_b),
            "a_free_by_beat": o.a_free_by_beat,
            "b_free_from_beat": d.cue_in_b + d.transition_beats,
            "b_beats_after": len(b.profile) - (d.cue_in_b + d.transition_beats),
            "archetype": d.archetype,
            "vocal_overlap": round(d.vocal_overlap, 2),
            "harmonic_tension": round(d.harmonic_clash, 2),
            "tiv": round(d.tiv_similarity, 2),
            "energy_jump": round(d.energy_jump, 2),
            "delivers_drop_b": o.delivers_drop_b,
            "engine_score": round(d.score, 2),
            "automix_style": o.automix_style,
        }
        not_allowed = [s for s in TRANSITION_STYLES if s not in o.allowed_styles]
        if not_allowed:
            view["not_allowed"] = not_allowed
        if _demucs_available() and self.plan_options.allow_mashups:
            view["mashup_possible"] = o.mashup_possible
        return view

    def list_transition_options(self, from_alias: str, to_alias: str) -> dict[str, Any]:
        a, b = self._track(from_alias), self._track(to_alias)
        from_alias, to_alias = str(from_alias).strip(), str(to_alias).strip()
        if from_alias == to_alias:
            raise ValueError("uma música não faz transição para ela mesma")
        key = (from_alias, to_alias)
        if key in self._pair_cache:
            return self._pair_cache[key]
        opt = self.plan_options
        hm = harmonic_compatibility(a.key, b.key, allow_pitch_shift=opt.allow_pitch_shift)
        suggested = choose_transition_length(
            a, b, hm.score, requested_beats=opt.transition_beats, mix_mode=opt.mix_mode, creativity=opt.creativity,
        )
        lengths: list[int | None]
        if opt.transition_beats is not None:
            lengths = [opt.transition_beats]
        else:
            lengths = [None, *[x for x in AUTO_LENGTHS if x != suggested]]
        seen: set[tuple[int, int, int]] = set()
        views: list[dict[str, Any]] = []
        neural_mashup = _demucs_available() and opt.allow_mashups and opt.creativity != "subtle"
        for req in lengths:
            ranked = rank_cue_pairs(
                a, b, hm.score, min_cue_in_a=0, requested_beats=req, mix_mode=opt.mix_mode, creativity=opt.creativity,
            )
            taken = 0
            len_has_mashup = False
            for dec in ranked:
                win = (dec.cue_out_a, dec.cue_in_b, dec.transition_beats)
                if win in seen:
                    continue
                seen.add(win)
                opt_obj = self._make_option(from_alias, to_alias, dec)
                len_has_mashup = len_has_mashup or opt_obj.mashup_possible
                views.append(self._option_view(opt_obj))
                taken += 1
                if taken >= OPTIONS_PER_LENGTH:
                    break
            if neural_mashup and not len_has_mashup:
                len_beats = int(req if req is not None else suggested)
                dedicated = find_mashup_cue_pair(
                    a, b,
                    pitch_a=0,
                    allow_pitch_shift=opt.allow_pitch_shift,
                    n_beats=len_beats,
                    min_cue_in_a=0,
                    min_drop_sustain_until=None,
                    mix_mode=opt.mix_mode,
                    creativity=opt.creativity,
                    neural_stems=True,
                    allow_mashups=True,
                )
                if dedicated is not None:
                    m_dec = dedicated[0]
                    win = (m_dec.cue_out_a, m_dec.cue_in_b, m_dec.transition_beats)
                    if win not in seen:
                        seen.add(win)
                        views.append(self._option_view(self._make_option(from_alias, to_alias, m_dec)))
        result = {
            "from": from_alias,
            "to": to_alias,
            "camelot": f"{a.key.camelot}->{b.key.camelot}",
            "harmonic_score": round(float(hm.score), 3),
            "relation": hm.relation,
            "pitch_shift_b": int(hm.pitch_shift if opt.allow_pitch_shift else 0),
            "bpm": f"{a.bpm:.1f}->{b.bpm:.1f}",
            "bpm_diff_pct": round(100.0 * (np.exp(effective_bpm_distance(a.bpm, b.bpm)) - 1.0), 1),
            "suggested_beats": suggested,
            "options": views,
        }
        self._pair_cache[key] = result
        return result

    # --- Envio ---

    def _nearest_feasible(self, index: int, order: list[str], pick: Pick, a_free: int) -> list[dict[str, Any]]:
        """Janelas viáveis para a transição `index` com A livre na batida `a_free`, perto da escolha original."""
        from_alias, to_alias = order[index], order[index + 1]
        a, b = self.aliases[from_alias], self.aliases[to_alias]
        opt = self.plan_options
        hm = harmonic_compatibility(a.key, b.key, allow_pitch_shift=opt.allow_pitch_shift)
        original = self.options.get(pick.option_id)
        req = original.beats if original is not None else opt.transition_beats
        ranked = rank_cue_pairs(
            a, b, hm.score, min_cue_in_a=a_free, requested_beats=req, mix_mode=opt.mix_mode, creativity=opt.creativity,
        )
        out: list[dict[str, Any]] = []
        for dec in ranked:
            choice = TransitionChoice(dec.cue_out_a, dec.cue_in_b, dec.transition_beats, "bass_swap")
            if choice_problem(a, b, choice, a_free) is not None:
                continue
            out.append(self._option_view(self._make_option(from_alias, to_alias, dec)))
            if len(out) >= NEAREST_FEASIBLE:
                break
        return out

    def _dry_options(self) -> PlanOptions:
        return dataclasses.replace(self.plan_options, dry_run=True)

    def submit(
        self,
        order: list[str],
        picks: list[dict[str, Any]],
        first_track_start_beat: int | None = None,
    ) -> dict[str, Any]:
        """Confere a ordem e as escolhas. Erros por índice, ou uma prévia se tudo couber."""
        self.submissions += 1
        order = [str(x).strip() for x in order]
        if sorted(order) != sorted(self.aliases) or len(order) != len(self.aliases):
            missing = [a for a in self.aliases if a not in order]
            dup = sorted({x for x in order if order.count(x) > 1})
            unknown = [x for x in order if x not in self.aliases]
            return {
                "ok": False,
                "errors": [{
                    "index": None,
                    "message": "a ordem precisa ter cada música exatamente uma vez",
                    "missing": missing, "duplicated": dup, "unknown": unknown,
                }],
            }
        n_tr = len(order) - 1
        errors: list[dict[str, Any]] = []
        parsed: dict[int, Pick] = {}
        if len(picks) != n_tr:
            errors.append({
                "index": None,
                "message": f"envie exatamente {n_tr} transições (uma por par vizinho da ordem); vieram {len(picks)}",
            })
        chain_pitch = [0] * len(order)
        for k, raw in enumerate(picks[:n_tr]):
            pick = Pick(
                index=k,
                option_id=str(raw.get("option_id", "")).strip(),
                style=str(raw.get("style", "")).strip(),
                mashup=bool(raw.get("mashup", False)),
                reason=str(raw.get("reason", "") or "").strip(),
            )
            o = self.options.get(pick.option_id)
            pair = (order[k], order[k + 1])
            if o is None:
                errors.append({
                    "index": k, "pair": f"{pair[0]}->{pair[1]}",
                    "message": f"opção '{pick.option_id}' desconhecida: use um ID de list_transition_options",
                })
                continue
            if (o.from_alias, o.to_alias) != pair:
                errors.append({"index": k, "pair": f"{pair[0]}->{pair[1]}",
                               "message": f"a opção '{pick.option_id}' é do par {o.from_alias}->{o.to_alias}"})
                continue
            a, b = self.aliases[pair[0]], self.aliases[pair[1]]
            d = o.decision
            win_a = (d.cue_out_a - d.transition_beats, d.cue_out_a)
            win_b = (d.cue_in_b, d.cue_in_b + d.transition_beats)
            ka = (a.key_at_range(*win_a) if a.has_modulation else a.key).transpose(chain_pitch[k])
            kb = b.key_at_range(*win_b) if b.has_modulation else b.key
            hm_chain = harmonic_compatibility(ka, kb, allow_pitch_shift=self.plan_options.allow_pitch_shift)
            if pick.mashup:
                ctx = window_context(
                    a, b, d.cue_out_a, d.cue_in_b, d.transition_beats, d.archetype, self.plan_options,
                )
                mash, mash_hm = resolve_mashup_pitch(
                    a, b, d.cue_out_a, d.cue_in_b, d.transition_beats,
                    style="stem_vocal_bridge",
                    pitch_a=chain_pitch[k],
                    hm=hm_chain,
                    allow_pitch_shift=self.plan_options.allow_pitch_shift,
                    b_scale=ctx.b_scale,
                    has_loops=False,
                    creativity=self.plan_options.creativity,
                    neural_stems=_demucs_available(),
                    delivers_drop_b=ctx.delivers_drop_b,
                    allow_mashups=self.plan_options.allow_mashups,
                )
                if not mash.ok:
                    suffix = f" (com pitch_shift {chain_pitch[k]:+d} vindo da faixa anterior)" if chain_pitch[k] else ""
                    errors.append({"index": k, "pair": f"{pair[0]}->{pair[1]}",
                                   "message": f"mashup não cabe nesta janela ({mash.reason}){suffix}"})
                    continue
                chain_pitch[k + 1] = mash_hm.pitch_shift if self.plan_options.allow_pitch_shift else 0
                pick.style = "stem_vocal_bridge"
            else:
                chain_pitch[k + 1] = hm_chain.pitch_shift if self.plan_options.allow_pitch_shift else 0
                if pick.style not in o.allowed_styles:
                    errors.append({"index": k, "pair": f"{pair[0]}->{pair[1]}",
                                   "message": f"estilo '{pick.style}' não permitido aqui; permitidos: "
                                              f"{', '.join(o.allowed_styles)}"})
                    continue
            parsed[k] = pick

        first = order[0]
        first_cue: int | None = None
        if first_track_start_beat is not None:
            ft = self.aliases[first]
            allowed_starts = sorted(
                {int(c) for c in ft.cue_in_candidates}
                | {int(ft.grid.snap_to_bar(max(0, h.start_beat))) for h in ft.highlights}
            )
            if int(first_track_start_beat) not in allowed_starts:
                errors.append({"index": None, "message": (
                    f"a primeira música ({first}) só pode entrar num dos pontos dela: {allowed_starts}"
                )})
            else:
                first_cue = int(first_track_start_beat)

        self.last_submission = Submission(order=order, picks=parsed, first_cue_in=first_cue)
        if errors:
            return {"ok": False, "errors": errors}

        planner = AutoMixPlanner(self._dry_options())
        try:
            plan = planner.plan(
                [self.aliases[x] for x in order],
                directives=self._directives(self.last_submission),
                strict=False,
                should_cancel=self.should_cancel,
            )
        except PlanDirectiveError as exc:  # só a entrada da primeira faixa chega aqui em modo não estrito
            return {"ok": False, "errors": [{"index": exc.index, "message": exc.message}]}
        except ValueError as exc:
            return {"ok": False, "errors": [{"index": None, "message": str(exc)}]}
        if planner.fallbacks:
            for idx, why in planner.fallbacks:
                item: dict[str, Any] = {"index": idx, "pair": f"{order[idx]}->{order[idx + 1]}", "message": why}
                pick = parsed.get(idx)
                if pick is not None and not why.startswith(("a primeira faixa", "mashup")):
                    item["a_free_beat"] = planner.a_free_beats.get(idx)
                    item["nearest_feasible_options"] = self._nearest_feasible(
                        idx, order, pick, planner.a_free_beats.get(idx, 0),
                    )
                errors.append(item)
            return {
                "ok": False,
                "errors": errors,
                "hint": "corrija só as transições apontadas (as de depois podem mudar junto) e envie de novo",
            }
        self.last_submission.valid = True
        self.valid_submission = self.last_submission
        return {"ok": True, "preview": self._preview(plan, order)}

    def _directives(self, sub: Submission) -> PlanDirectives:
        choices = {}
        for k, pick in sub.picks.items():
            o = self.options[pick.option_id]
            choices[k] = TransitionChoice(
                cue_out_a=o.decision.cue_out_a,
                cue_in_b=o.decision.cue_in_b,
                beats=o.decision.transition_beats,
                style=pick.style,  # type: ignore[arg-type]
                mashup=pick.mashup,
            )
        return PlanDirectives(
            order=[self.aliases[x].file for x in sub.order],
            choices=choices,
            first_cue_in=sub.first_cue_in,
            origin="llm",
        )

    def _preview(self, plan: MixPlan, order: list[str]) -> dict[str, Any]:
        rows = []
        warnings: list[str] = []
        for k, tr in enumerate(plan.transitions):
            ea, eb = plan.tracks[k], plan.tracks[k + 1]
            a, b = self.aliases[order[k]], self.aliases[order[k + 1]]
            m = tr.metrics
            rows.append({
                "index": k,
                "pair": f"{order[k]}->{order[k + 1]}",
                "style": tr.style + (" (mashup)" if tr.stem_mode == "vocal_mashup_a" else ""),
                "beats": tr.beats,
                "a_out": _clock(a.grid.time(ea.cue_out)),
                "b_in": _clock(b.grid.time(eb.cue_in)),
                "camelot_compat": round(float(m.get("camelot_compat", 0.0)), 3),
                "vocal_overlap": round(float(m.get("vocal_overlap", 0.0)), 3),
                "pitch_shift_b": eb.pitch_shift_semitones,
                "bpm_diff_pct": round(100.0 * (np.exp(effective_bpm_distance(a.bpm, b.bpm)) - 1.0), 1),
                "stems": tr.stem_mode if tr.use_stems else "none",
            })
            # Drop entregue em B precisa de >= 32 batidas antes da próxima saída (Turrell et al. 2025)
            if k + 1 < len(plan.transitions):
                nxt = plan.transitions[k + 1]
                delivered = [d for d in _track_drops(b) if eb.cue_in - 2 <= d <= eb.cue_in + tr.beats + 4]
                for d in delivered:
                    if eb.cue_out - nxt.beats < d + 32:
                        warnings.append(
                            f"transição #{k + 2}: {order[k + 1]} sai {d + 32 - (eb.cue_out - nxt.beats)} batidas "
                            f"antes de completar 32 batidas depois do drop que a transição #{k + 1} entregou"
                        )
                        break
        styles = [tr.style for tr in plan.transitions]
        repeats = sum(1 for x, y, z in zip(styles, styles[1:], styles[2:]) if x == y == z)
        if repeats:
            warnings.append(f"{repeats} trecho(s) com o mesmo estilo 3 vezes seguidas")
        total = 0.0
        for k, entry in enumerate(plan.tracks):
            total += entry.effective_beats * 60.0 / entry.bpm
            if k > 0:
                total -= plan.transitions[k - 1].beats * 60.0 / entry.bpm
        return {
            "transitions": rows,
            "energy_by_position": [round(float(track_energy(self.aliases[x])), 3) for x in order],
            "target_energy_by_position": self.target_energy(),
            "estimated_duration": _clock(total),
            "warnings": warnings,
        }

    # --- Final ---

    def finalize(self, summary: str, highlights: list[str] | None = None) -> dict[str, Any]:
        self.finalized = {
            "summary": summary.strip(),
            "highlights": [h.strip() for h in (highlights or []) if h and h.strip()],
        }
        return {"ok": True, "finalized": True, "accepted_submission": self.valid_submission is not None}

    def build(self) -> tuple[MixPlan, list[tuple[int, str]], list[int]]:
        """Monta o mix de verdade (com DDSP) a partir do último envio.

        Devolve `(plano, índices completados pelo motor com o motivo, índices sem escolha da IA)`. Sem uma
        ordem válida, levanta `ComposeFailed`.
        """
        sub = self.valid_submission or self.last_submission
        if sub is None:
            raise ComposeFailed("a IA não enviou uma ordem válida para as músicas")
        self.used_submission = sub
        n_tr = len(sub.order) - 1
        missing = [k for k in range(n_tr) if k not in sub.picks]
        planner = AutoMixPlanner(dataclasses.replace(self.plan_options, dry_run=False))
        plan = planner.plan(
            [self.aliases[x] for x in sub.order],
            self.analysis_paths or None,
            directives=self._directives(sub),
            strict=False,
            should_cancel=self.should_cancel,
        )
        return plan, list(planner.fallbacks), missing

    def build_option_preview_plan(
        self,
        option_id: str,
        *,
        style: str | None = None,
        mashup: bool = False,
    ) -> tuple[MixPlan, TransitionOption, str]:
        """Monta um mini-MixPlan de 2 faixas para pré-ouvir uma opção candidata de transição."""
        clean_id = str(option_id).strip()
        o = self.options.get(clean_id)
        if o is None:
            raise ValueError(f"opção '{option_id}' desconhecida: chame list_transition_options primeiro")

        chosen_style = "stem_vocal_bridge" if mashup else str(style or o.automix_style).strip()
        if mashup and not o.mashup_possible:
            raise ValueError(f"mashup não está disponível nesta janela ({o.mashup_note or 'indisponível'})")
        if not mashup and chosen_style not in o.allowed_styles:
            raise ValueError(
                f"estilo '{chosen_style}' não permitido nesta janela; permitidos: {', '.join(o.allowed_styles)}"
            )

        a, b = self.aliases[o.from_alias], self.aliases[o.to_alias]
        d = o.decision
        directives = PlanDirectives(
            order=[a.file, b.file],
            choices={
                0: TransitionChoice(
                    cue_out_a=d.cue_out_a,
                    cue_in_b=d.cue_in_b,
                    beats=d.transition_beats,
                    style=chosen_style,  # type: ignore[arg-type]
                    mashup=mashup,
                )
            },
            first_cue_in=0,
            origin="llm",
        )
        preview_opts = dataclasses.replace(
            self.plan_options,
            ddsp_steps=min(40, max(10, int(self.plan_options.ddsp_steps))),
            dry_run=False,
        )
        plan = AutoMixPlanner(preview_opts).plan(
            [a, b],
            self.analysis_paths or None,
            directives=directives,
            strict=False,
            should_cancel=self.should_cancel,
        )
        return plan, o, chosen_style

    def chosen(self) -> list[dict[str, Any]]:
        """As escolhas do envio montado (ou do último), para o relatório."""
        sub = self.used_submission or self.valid_submission or self.last_submission
        if sub is None:
            return []
        out = []
        for k in range(len(sub.order) - 1):
            pick = sub.picks.get(k)
            if pick is None:
                continue
            o = self.options[pick.option_id]
            out.append({
                "index": k,
                "from": sub.order[k],
                "to": sub.order[k + 1],
                "from_file": self.aliases[sub.order[k]].file,
                "to_file": self.aliases[sub.order[k + 1]].file,
                "option_id": pick.option_id,
                "cue_out_a": o.decision.cue_out_a,
                "cue_in_b": o.decision.cue_in_b,
                "beats": o.decision.transition_beats,
                "style": pick.style,
                "mashup": pick.mashup,
                "automix_style": o.automix_style,
                "reason": pick.reason,
            })
        return out

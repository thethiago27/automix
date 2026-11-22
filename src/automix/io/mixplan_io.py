"""Leitura e escrita do roteiro de mixagem DJ (`mix.yaml`), no estilo legível do `reelbeat`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..domain import (
    AutomationCurves,
    BeatCut,
    EffectSpec,
    LoopSpec,
    MasterConfig,
    MixPlan,
    TrackEntry,
    TransitionSpec,
)


def dump_mixplan(plan: MixPlan) -> str:
    """Serializa `MixPlan` em YAML limpo e editável à mão."""
    data: dict[str, Any] = {
        "master": {
            "sample_rate": plan.master.sample_rate,
            "target_lufs": round(plan.master.target_lufs, 2),
            "true_peak_db": round(plan.master.true_peak_db, 2),
            "energy_arc": plan.master.energy_arc,
            "mix_mode": plan.master.mix_mode,
            "creativity": plan.master.creativity,
            "crossover_low_hz": round(plan.master.crossover_low_hz, 1),
            "crossover_high_hz": round(plan.master.crossover_high_hz, 1),
        },
        "tracks": [],
        "transitions": [],
    }
    if plan.notes:
        data["notes"] = list(plan.notes)

    for t in plan.tracks:
        item: dict[str, Any] = {
            "id": t.id,
            "file": t.file,
            "bpm": round(t.bpm, 3),
            "key": t.key,
            "lufs": round(t.lufs, 2),
            "cue_in": int(t.cue_in),
            "cue_out": int(t.cue_out),
        }
        if t.analysis:
            item["analysis"] = t.analysis
        if t.pitch_shift_semitones:
            item["pitch_shift_semitones"] = int(t.pitch_shift_semitones)
        if abs(t.gain_db) > 1e-4:
            item["gain_db"] = round(float(t.gain_db), 2)
        if t.cuts:
            item["cuts"] = [c.to_dict() for c in t.cuts]
        if t.loops:
            item["loops"] = [lp.to_dict() for lp in t.loops]
        if t.fx:
            item["fx"] = [fx.to_dict() for fx in t.fx]
        data["tracks"].append(item)

    for tr in plan.transitions:
        item = {
            "from": tr.from_id,
            "to": tr.to_id,
            "style": tr.style,
            "beats": int(tr.beats),
            "tempo_ramp": tr.tempo_ramp,
        }
        if tr.use_stems:
            item["use_stems"] = True
            item["stem_mode"] = tr.stem_mode
        if tr.loop_a:
            item["loop_a"] = tr.loop_a.to_dict()
        if tr.loop_b:
            item["loop_b"] = tr.loop_b.to_dict()
        if tr.fx_out:
            item["fx_out"] = tr.fx_out.to_dict()
        if tr.fx_in:
            item["fx_in"] = tr.fx_in.to_dict()
        if tr.metrics:
            item["metrics"] = {k: round(float(v), 4) for k, v in tr.metrics.items()}
        if tr.curves:
            item["curves"] = tr.curves.to_dict()
        data["transitions"].append(item)

    header = (
        "# Roteiro AutoMix DJ (editável — ajuste cues, trechos, loops, estilos, FX ou curvas "
        "e rode `automix render`)\n"
    )
    return header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120)


def save_mixplan(plan: MixPlan, path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(dump_mixplan(plan), encoding="utf-8")
    return dest


def load_mixplan(path: Path | str) -> MixPlan:
    src = Path(path)
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"roteiro YAML inválido: {src}")

    m = raw.get("master", {}) or {}
    master = MasterConfig(
        sample_rate=int(m.get("sample_rate", 44100)),
        target_lufs=float(m.get("target_lufs", -14.0)),
        true_peak_db=float(m.get("true_peak_db", -1.0)),
        energy_arc=m.get("energy_arc", "warmup_peak_cooldown"),
        mix_mode=m.get("mix_mode", "club"),
        creativity=m.get("creativity", "club"),
        crossover_low_hz=float(m.get("crossover_low_hz", 250.0)),
        crossover_high_hz=float(m.get("crossover_high_hz", 2500.0)),
    )

    tracks: list[TrackEntry] = []
    for item in raw.get("tracks", []):
        fx = tuple(EffectSpec.from_dict(f) for f in item.get("fx", ()))
        loops = tuple(LoopSpec.from_dict(lp) for lp in item.get("loops", ()))
        cuts = tuple(BeatCut.from_dict(c) for c in item.get("cuts", ()))
        tracks.append(TrackEntry(
            id=str(item["id"]),
            file=str(item["file"]),
            bpm=float(item["bpm"]),
            key=str(item["key"]),
            lufs=float(item.get("lufs", -14.0)),
            cue_in=int(item["cue_in"]),
            cue_out=int(item["cue_out"]),
            analysis=item.get("analysis"),
            pitch_shift_semitones=int(item.get("pitch_shift_semitones", 0)),
            gain_db=float(item.get("gain_db", 0.0)),
            fx=fx,
            loops=loops,
            cuts=cuts,
        ))

    transitions: list[TransitionSpec] = []
    for item in raw.get("transitions", []):
        curves_raw = item.get("curves")
        curves = AutomationCurves.from_dict(curves_raw) if isinstance(curves_raw, dict) else None
        fx_out = EffectSpec.from_dict(item["fx_out"]) if item.get("fx_out") else None
        fx_in = EffectSpec.from_dict(item["fx_in"]) if item.get("fx_in") else None
        loop_a = LoopSpec.from_dict(item["loop_a"]) if item.get("loop_a") else None
        loop_b = LoopSpec.from_dict(item["loop_b"]) if item.get("loop_b") else None
        transitions.append(TransitionSpec(
            from_id=str(item["from"]),
            to_id=str(item["to"]),
            style=item["style"],
            beats=int(item["beats"]),
            tempo_ramp=item.get("tempo_ramp", "s_curve"),
            use_stems=bool(item.get("use_stems", False)),
            stem_mode=item.get("stem_mode", "none"),
            fx_out=fx_out,
            fx_in=fx_in,
            loop_a=loop_a,
            loop_b=loop_b,
            curves=curves,
            metrics={k: float(v) for k, v in (item.get("metrics") or {}).items()},
        ))

    plan = MixPlan(
        tracks=tracks,
        transitions=transitions,
        master=master,
        notes=[str(n) for n in raw.get("notes", ())],
    )
    plan.validate()
    return plan

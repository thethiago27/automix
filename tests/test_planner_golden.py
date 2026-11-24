"""Fotos de referência do motor padrão: as decisões do `AutoMixPlanner` não podem mudar sem querer.

Cada caso roda o planner sobre faixas sintéticas e compara um resumo do plano (ordem, cues, pitch, cortes,
loops, FX, estilos, durações, stems, rampas, métricas não-DDSP e notas) com `fixtures/planner_golden.json`.
As curvas e as métricas `ddsp_*` ficam de fora: são o resultado numérico do otimizador, não decisões.

Uma mudança INTENCIONAL no motor regrava as fotos com `AUTOMIX_REGEN_GOLDEN=1 pytest tests/test_planner_golden.py`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from automix.domain import TrackAnalysis
from automix.io import dump_mixplan
from automix.ml import TransitionPolicyNet
from automix.ml.style_learner import StylePreference, fit_style_model, transition_features
from automix.planner import AutoMixPlanner, PlanOptions
from tests.test_mashup import _track as _mashup_track
from tests.test_ml_and_planner import _make_structured_long_track, _make_track

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "planner_golden.json"
_DDSP_NOTE = re.compile(r"DDSP [+-]?\d+(?:\.\d+)?% vs equal-power")


def _long4() -> list[TrackAnalysis]:
    return [
        _make_structured_long_track("w1.wav", 124.0, "8A", 0.55, n_beats=224),
        _make_structured_long_track("w2.wav", 124.5, "8A", 0.62, n_beats=224, drop_at=72, second_drop=152),
        _make_structured_long_track("w3.wav", 125.0, "9A", 0.70, n_beats=224, drop_at=56, second_drop=136),
        _make_structured_long_track("w4.wav", 125.5, "9A", 0.78, n_beats=224),
    ]


def _contrast5() -> list[TrackAnalysis]:
    kw = dict(n_beats=192, intro_energy=0.30, intro_perc=0.24)
    return [
        _make_structured_long_track("s1.wav", 124.0, "8A", 0.55, n_beats=192, intro_energy=0.28, intro_perc=0.22),
        _make_structured_long_track("s2.wav", 124.5, "3B", 0.65, n_beats=192, intro_energy=0.28, intro_perc=0.22),
        _make_structured_long_track("s3.wav", 125.0, "8A", 0.70, **kw),
        _make_structured_long_track("s4.wav", 125.5, "9A", 0.75, **kw),
        _make_structured_long_track("s5.wav", 126.0, "10A", 0.80, **kw),
    ]


def _short3() -> list[TrackAnalysis]:
    return [
        _make_track("/lib/pl_a.wav", 122.0, "8A", 0.45, vocal_in_outro=0.6),
        _make_track("/lib/pl_b.wav", 125.0, "9A", 0.70, vocal_in_intro=0.5),
        _make_track("/lib/pl_c.wav", 128.0, "10A", 0.85),
    ]


def _similar6() -> list[TrackAnalysis]:
    """Seis faixas quase iguais: a regra tende a repetir o estilo e a rotação de variedade entra."""
    return [
        _make_structured_long_track(f"r{i}.wav", 124.0 + 0.2 * i, "8A", 0.55 + 0.03 * i, n_beats=192)
        for i in range(6)
    ]


def _learned_model(lib: list[TrackAnalysis]):
    """Modelo embutido com um voto que troca o estilo da regra na primeira janela (como no app)."""
    by_file = {a.file: a for a in lib}
    rule_plan = AutoMixPlanner(PlanOptions(ddsp_steps=2)).plan(lib)
    tr = rule_plan.transitions[0]
    ta, tb = rule_plan.tracks[0], rule_plan.tracks[1]
    z, _ = transition_features(
        by_file[ta.file], by_file[tb.file], ta.cue_out, tb.cue_in, tr.beats, bpm_a=ta.bpm, bpm_b=tb.bpm,
        shift_a=ta.pitch_shift_semitones, shift_b=tb.pitch_shift_semitones,
    )
    wanted = "echo_out" if tr.style != "echo_out" else "filter_sweep"
    return fit_style_model([StylePreference(wanted, tr.style, z, 1.0, "ab_vote")])  # type: ignore[arg-type]


def _const_policy(tmp_dir: Path, style_index: int) -> Path:
    torch.manual_seed(0)
    net = TransitionPolicyNet()
    with torch.no_grad():
        for p in net.style_head.parameters():
            p.zero_()
        net.style_head[-1].bias[style_index] = 10.0
    path = tmp_dir / f"const_{style_index}.pt"
    net.save_checkpoint(path)
    return path


Case = tuple[Callable[[], list[TrackAnalysis]], Callable[[list[TrackAnalysis], Path], dict[str, Any]], bool]


def _cases() -> dict[str, Case]:
    """nome → (faixas, opções do PlanOptions, Demucs "instalado")."""
    return {
        "short_default": (_short3, lambda lib, d: {}, False),
        "long_keep_club_club": (_long4, lambda lib, d: {"energy_arc": "keep_order"}, False),
        "long_keep_club_festival": (
            _long4, lambda lib, d: {"energy_arc": "keep_order", "creativity": "festival"}, False,
        ),
        "long_festival_festival": (_long4, lambda lib, d: {"mix_mode": "festival", "creativity": "festival"}, False),
        "long_quick_club": (_long4, lambda lib, d: {"mix_mode": "quick_mix"}, False),
        "long_full_subtle_plain": (
            _long4,
            lambda lib, d: {"mix_mode": "full", "creativity": "subtle", "allow_loops": False, "allow_cuts": False},
            False,
        ),
        "long_fixed16_nopitch_ascending": (
            _long4,
            lambda lib, d: {"transition_beats": 16, "allow_pitch_shift": False, "energy_arc": "ascending"},
            False,
        ),
        "contrast_stems_festival": (
            _contrast5, lambda lib, d: {"creativity": "festival", "use_stems": True}, False,
        ),
        "similar_rotation_club": (_similar6, lambda lib, d: {"energy_arc": "keep_order"}, False),
        "similar_neural_stems": (_similar6, lambda lib, d: {"energy_arc": "keep_order"}, True),
        "learned_preference": (_short3, lambda lib, d: {"style_model": _learned_model(lib)}, False),
        "policy_const_bass_festival": (
            _contrast5,
            lambda lib, d: {"creativity": "festival", "use_stems": True, "model_path": _const_policy(d, 0)},
            False,
        ),
        "mashup_neural": (
            lambda: [_mashup_track("ma.wav", vocal_from=20), _mashup_track("mb.wav", vocal_from=20)],
            lambda lib, d: {
                "transition_beats": 16, "allow_loops": False, "allow_cuts": False, "add_track_fx": False,
            },
            True,
        ),
    }


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def plan_summary(plan) -> dict[str, Any]:
    """Tudo o que o planner DECIDE, sem as curvas e as medidas do otimizador DDSP."""
    data = yaml.safe_load(dump_mixplan(plan))
    for tr in data.get("transitions", []):
        tr.pop("curves", None)
        metrics = tr.get("metrics") or {}
        tr["metrics"] = {k: v for k, v in metrics.items() if not k.startswith("ddsp_")}
    data["notes"] = [_DDSP_NOTE.sub("DDSP <otimizado>", n) for n in data.get("notes", [])]
    return _round(data)


def run_case(name: str, tmp_dir: Path, monkeypatch: pytest.MonkeyPatch | None = None) -> dict[str, Any]:
    import automix.planner.auto as auto_mod

    tracks_fn, opts_fn, neural = _cases()[name]
    lib = tracks_fn()
    opts = PlanOptions(ddsp_steps=4, **opts_fn(lib, tmp_dir))
    if neural:
        assert monkeypatch is not None
        monkeypatch.setattr(auto_mod, "_demucs_available", lambda: True)
    summary = plan_summary(AutoMixPlanner(opts).plan(lib))
    # O checkpoint da rede fica numa pasta temporária diferente a cada execução
    summary["notes"] = [n.replace(str(tmp_dir), "<tmp>") for n in summary["notes"]]
    return summary


@pytest.mark.parametrize("name", sorted(_cases()))
def test_default_planner_matches_the_reference_photos(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = run_case(name, tmp_path, monkeypatch)
    if os.environ.get("AUTOMIX_REGEN_GOLDEN"):
        golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.exists() else {}
        golden[name] = got
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(golden, ensure_ascii=False, indent=1, sort_keys=True) + "\n", "utf-8")
        pytest.skip("foto regravada")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert name in golden, f"sem foto para {name}: rode com AUTOMIX_REGEN_GOLDEN=1"
    assert got == golden[name]

"""Plano declarativo de mixagem (`MixPlan`), serializável em YAML (equivalente ao `Storyboard` do reelbeat).

Descreve toda a sessão de DJ em índices de batida: faixas, cue points, efeitos DJ sincronizados,
estilos de transição, rampas de andamento e curvas contínuas de automação (EQ 3-bandas, faders, filtros, FX).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .beatgrid import RampCurve

TransitionStyle = Literal[
    "bass_swap",
    "eq_blend",
    "filter_sweep",
    "echo_out",
    "stem_vocal_bridge",
    "drop_swap",
    "vinyl_brake_cut",
]

TRANSITION_STYLES: tuple[TransitionStyle, ...] = (
    "bass_swap",
    "eq_blend",
    "filter_sweep",
    "echo_out",
    "stem_vocal_bridge",
    "drop_swap",
    "vinyl_brake_cut",
)

EffectKind = Literal[
    "filter_sweep",
    "echo_out",
    "reverb_wash",
    "beat_repeat",
    "vinyl_brake",
    "flanger",
    "eq_kill",
]

EFFECT_KINDS: tuple[EffectKind, ...] = (
    "filter_sweep",
    "echo_out",
    "reverb_wash",
    "beat_repeat",
    "vinyl_brake",
    "flanger",
    "eq_kill",
)

EnergyArc = Literal["warmup_peak_cooldown", "ascending", "club_peak", "chill", "keep_order"]


@dataclass(frozen=True)
class MasterConfig:
    sample_rate: int = 44100
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    energy_arc: EnergyArc = "warmup_peak_cooldown"
    crossover_low_hz: float = 250.0
    crossover_high_hz: float = 2500.0

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate precisa ser positivo")
        if not (20.0 < self.crossover_low_hz < self.crossover_high_hz < self.sample_rate * 0.45):
            raise ValueError("frequências de crossover inválidas")


@dataclass(frozen=True)
class EffectSpec:
    """Especificação de um efeito DJ sincronizado à grade de batidas."""

    kind: EffectKind
    at_beat: float
    duration_beats: float
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EFFECT_KINDS:
            raise ValueError(f"efeito desconhecido: {self.kind!r} (opções: {', '.join(EFFECT_KINDS)})")
        if self.duration_beats <= 0:
            raise ValueError("duration_beats precisa ser maior que zero")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "at_beat": round(float(self.at_beat), 3),
            "duration_beats": round(float(self.duration_beats), 3),
        }
        if self.params:
            out["params"] = dict(self.params)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EffectSpec:
        return cls(
            kind=data["kind"],
            at_beat=float(data["at_beat"]),
            duration_beats=float(data["duration_beats"]),
            params=dict(data.get("params", {})),
        )


@dataclass(frozen=True)
class AutomationCurves:
    """Curvas contínuas de automação durante uma transição (controladas por pontos de controle em u ∈ [0, 1]).

    Convenções:
    - `gain_a`, `gain_b`: ganhos lineares de fader em [0.0, 1.2]
    - `eq_*_{low,mid,high}`: ganhos lineares do isolador LR4 em [0.0, 1.3] (0.0 = kill total, 1.0 = flat)
    - `filter_{a,b}_knob`: knob bipolar de DJ Color FX em [-1.0, +1.0]:
        * 0.0 = bypass transparente
        * < 0 = Low-Pass (fecha agudos até ~80 Hz em -1.0)
        * > 0 = High-Pass (corta graves até ~10 kHz em +1.0)
    - `fx_{a,b}_wet`: intensidade de envio de FX (echo/reverb) em [0.0, 1.0]
    """

    u: tuple[float, ...]
    gain_a: tuple[float, ...]
    gain_b: tuple[float, ...]
    eq_a_low: tuple[float, ...]
    eq_a_mid: tuple[float, ...]
    eq_a_high: tuple[float, ...]
    eq_b_low: tuple[float, ...]
    eq_b_mid: tuple[float, ...]
    eq_b_high: tuple[float, ...]
    filter_a_knob: tuple[float, ...]
    filter_b_knob: tuple[float, ...]
    fx_a_wet: tuple[float, ...]
    fx_b_wet: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.u)
        if n < 2:
            raise ValueError("curvas precisam de pelo menos 2 pontos")
        for field_name in (
            "gain_a", "gain_b",
            "eq_a_low", "eq_a_mid", "eq_a_high",
            "eq_b_low", "eq_b_mid", "eq_b_high",
            "filter_a_knob", "filter_b_knob",
            "fx_a_wet", "fx_b_wet",
        ):
            vals = getattr(self, field_name)
            if len(vals) != n:
                raise ValueError(f"curva {field_name!r} tem {len(vals)} pontos, esperado {n}")

    @classmethod
    def equal_power(cls, n_points: int = 33) -> AutomationCurves:
        """Baseline clássico: crossfade equal-power (cos/sin) com EQ flat."""
        u = np.linspace(0.0, 1.0, n_points)
        ga = np.cos(0.5 * np.pi * u)
        gb = np.sin(0.5 * np.pi * u)
        ones = tuple(1.0 for _ in range(n_points))
        zeros = tuple(0.0 for _ in range(n_points))
        return cls(
            u=tuple(float(x) for x in u),
            gain_a=tuple(float(x) for x in ga),
            gain_b=tuple(float(x) for x in gb),
            eq_a_low=ones, eq_a_mid=ones, eq_a_high=ones,
            eq_b_low=ones, eq_b_mid=ones, eq_b_high=ones,
            filter_a_knob=zeros, filter_b_knob=zeros,
            fx_a_wet=zeros, fx_b_wet=zeros,
        )

    @classmethod
    def bass_swap_template(cls, n_points: int = 33, swap_u: float = 0.5) -> AutomationCurves:
        """Template clássico de DJ: entra B sem grave, troca o grave em `swap_u`, sai A."""
        u = np.linspace(0.0, 1.0, n_points)
        # Curvas S suaves
        def _sig(x: np.ndarray, center: float, sharpness: float = 14.0) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-sharpness * (x - center)))

        # Faders: B sobe nos primeiros 30%, A cai nos últimos 35%
        gain_b = np.clip(u / 0.30, 0.0, 1.0) ** 0.8
        gain_a = np.clip((1.0 - u) / 0.35, 0.0, 1.0) ** 0.8
        gain_a[0], gain_a[-1] = 1.0, 0.0
        gain_b[0], gain_b[-1] = 0.0, 1.0

        # Bass swap nítido e limpo em swap_u
        swap = _sig(u, swap_u, sharpness=24.0)
        eq_a_low = 1.0 - swap
        eq_b_low = swap

        # Médios fazem crossfade equal-power para evitar choque harmônico/vocal
        eq_a_mid = np.cos(0.5 * np.pi * u) ** 0.8
        eq_b_mid = np.sin(0.5 * np.pi * u) ** 0.8

        # Agudos cruzam suavemente mantendo brilho
        eq_a_high = np.clip(1.0 - 0.85 * u, 0.0, 1.0)
        eq_b_high = np.clip(0.25 + 0.75 * u, 0.0, 1.0)

        zeros = tuple(0.0 for _ in range(n_points))
        return cls(
            u=tuple(float(x) for x in u),
            gain_a=tuple(float(x) for x in gain_a),
            gain_b=tuple(float(x) for x in gain_b),
            eq_a_low=tuple(float(x) for x in eq_a_low),
            eq_a_mid=tuple(float(x) for x in eq_a_mid),
            eq_a_high=tuple(float(x) for x in eq_a_high),
            eq_b_low=tuple(float(x) for x in eq_b_low),
            eq_b_mid=tuple(float(x) for x in eq_b_mid),
            eq_b_high=tuple(float(x) for x in eq_b_high),
            filter_a_knob=zeros,
            filter_b_knob=zeros,
            fx_a_wet=zeros,
            fx_b_wet=zeros,
        )

    def sample_curve(self, name: str, n_samples: int) -> np.ndarray:
        """Interpola suavemente a curva `name` para `n_samples` amostras."""
        u_grid = np.asarray(self.u, dtype=np.float64)
        vals = np.asarray(getattr(self, name), dtype=np.float64)
        target_u = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        return np.interp(target_u, u_grid, vals).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        def _r(seq: tuple[float, ...]) -> list[float]:
            return [round(float(x), 4) for x in seq]

        return {
            "u": _r(self.u),
            "gain_a": _r(self.gain_a),
            "gain_b": _r(self.gain_b),
            "eq_a_low": _r(self.eq_a_low),
            "eq_a_mid": _r(self.eq_a_mid),
            "eq_a_high": _r(self.eq_a_high),
            "eq_b_low": _r(self.eq_b_low),
            "eq_b_mid": _r(self.eq_b_mid),
            "eq_b_high": _r(self.eq_b_high),
            "filter_a_knob": _r(self.filter_a_knob),
            "filter_b_knob": _r(self.filter_b_knob),
            "fx_a_wet": _r(self.fx_a_wet),
            "fx_b_wet": _r(self.fx_b_wet),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutomationCurves:
        return cls(
            u=tuple(float(x) for x in data["u"]),
            gain_a=tuple(float(x) for x in data["gain_a"]),
            gain_b=tuple(float(x) for x in data["gain_b"]),
            eq_a_low=tuple(float(x) for x in data["eq_a_low"]),
            eq_a_mid=tuple(float(x) for x in data["eq_a_mid"]),
            eq_a_high=tuple(float(x) for x in data["eq_a_high"]),
            eq_b_low=tuple(float(x) for x in data["eq_b_low"]),
            eq_b_mid=tuple(float(x) for x in data["eq_b_mid"]),
            eq_b_high=tuple(float(x) for x in data["eq_b_high"]),
            filter_a_knob=tuple(float(x) for x in data["filter_a_knob"]),
            filter_b_knob=tuple(float(x) for x in data["filter_b_knob"]),
            fx_a_wet=tuple(float(x) for x in data["fx_a_wet"]),
            fx_b_wet=tuple(float(x) for x in data["fx_b_wet"]),
        )


@dataclass(frozen=True)
class TrackEntry:
    """Uma faixa posicionada no setlist com seus pontos de entrada/saída em batidas e FX."""

    id: str
    file: str
    bpm: float
    key: str
    lufs: float
    cue_in: int
    cue_out: int
    analysis: str | None = None
    pitch_shift_semitones: int = 0
    gain_db: float = 0.0
    fx: tuple[EffectSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.bpm <= 0:
            raise ValueError(f"BPM inválido em {self.id}: {self.bpm}")
        if self.cue_out <= self.cue_in:
            raise ValueError(f"cue_out ({self.cue_out}) precisa ser maior que cue_in ({self.cue_in}) em {self.id}")


@dataclass(frozen=True)
class TransitionSpec:
    """Transição DJ entre duas faixas consecutivas do setlist."""

    from_id: str
    to_id: str
    style: TransitionStyle
    beats: int
    tempo_ramp: RampCurve = "s_curve"
    use_stems: bool = False
    stem_mode: Literal["none", "vocal_duck_a", "vocal_bridge_a", "drum_swap"] = "none"
    fx_out: EffectSpec | None = None
    fx_in: EffectSpec | None = None
    curves: AutomationCurves | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.style not in TRANSITION_STYLES:
            raise ValueError(f"estilo de transição desconhecido: {self.style!r}")
        if self.beats < 2:
            raise ValueError("transição precisa de pelo menos 2 batidas")


@dataclass
class MixPlan:
    """Roteiro completo de mixagem DJ (editável em YAML)."""

    tracks: list[TrackEntry]
    transitions: list[TransitionSpec]
    master: MasterConfig = field(default_factory=MasterConfig)
    notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.tracks:
            raise ValueError("o plano de mixagem não contém faixas")
        ids = [t.id for t in self.tracks]
        if len(ids) != len(set(ids)):
            raise ValueError("IDs de faixa duplicados no plano")
        if len(self.transitions) != len(self.tracks) - 1:
            raise ValueError(
                f"esperadas {len(self.tracks) - 1} transições para {len(self.tracks)} faixas, "
                f"recebidas {len(self.transitions)}"
            )
        for idx, tr in enumerate(self.transitions):
            a, b = self.tracks[idx], self.tracks[idx + 1]
            if tr.from_id != a.id or tr.to_id != b.id:
                raise ValueError(f"transição #{idx} liga ({tr.from_id}->{tr.to_id}), esperado ({a.id}->{b.id})")
            if tr.beats > (a.cue_out - a.cue_in):
                raise ValueError(f"transição #{idx} ({tr.beats} batidas) excede duração útil de {a.id}")
            if tr.beats > (b.cue_out - b.cue_in):
                raise ValueError(f"transição #{idx} ({tr.beats} batidas) excede duração útil de {b.id}")

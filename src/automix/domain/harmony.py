"""Teoria musical matemática: Roda de Camelot, compatibilidade harmônica e espaço Tonnetz.

Permite avaliar compatibilidade tonal entre faixas, sugerir pitch-shift transparente (±1 semitom)
e medir dissonância harmônica contínua entre cromagramas sobrepostos durante uma transição.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

Mode = Literal["major", "minor"]

PITCH_CLASSES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

# Mapeamento (tonic_pc, mode) -> número Camelot (1..12)
# Menores (A): Ab=1A, Eb=2A, Bb=3A, F=4A, C=5A, G=6A, D=7A, A=8A, E=9A, B=10A, F#=11A, C#=12A
# Maiores (B): B=1B, F#=2B, C#=3B, Ab=4B, Eb=5B, Bb=6B, F=7B, C=8B, G=9B, D=10B, A=11B, E=12B
_MINOR_TO_CAMELOT: dict[int, int] = {
    8: 1, 3: 2, 10: 3, 5: 4, 0: 5, 7: 6, 2: 7, 9: 8, 4: 9, 11: 10, 6: 11, 1: 12,
}
_MAJOR_TO_CAMELOT: dict[int, int] = {
    11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7, 0: 8, 7: 9, 2: 10, 9: 11, 4: 12,
}
_CAMELOT_TO_MINOR: dict[int, int] = {v: k for k, v in _MINOR_TO_CAMELOT.items()}
_CAMELOT_TO_MAJOR: dict[int, int] = {v: k for k, v in _MAJOR_TO_CAMELOT.items()}

_CAMELOT_RE = re.compile(r"^\s*(1[0-2]|[1-9])\s*([AaBb])\s*$")
_KEY_RE = re.compile(r"^\s*([A-Ga-g][#b]?)\s*(major|maj|minor|min|m)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class MusicalKey:
    """Tonalidade musical (altura 0..11 + modo major/minor) com notação Camelot."""

    tonic: int
    mode: Mode

    def __post_init__(self) -> None:
        if not (0 <= self.tonic <= 11):
            raise ValueError(f"tônica inválida: {self.tonic} (esperado 0..11)")
        if self.mode not in ("major", "minor"):
            raise ValueError(f"modo inválido: {self.mode!r}")

    @classmethod
    def parse(cls, text: str) -> MusicalKey:
        """Aceita formatos como '8A', '11B', 'A minor', 'Am', 'F# minor', 'C major', 'Bb'."""
        m = _CAMELOT_RE.match(text)
        if m:
            num = int(m.group(1))
            letter = m.group(2).upper()
            if letter == "A":
                return cls(_CAMELOT_TO_MINOR[num], "minor")
            return cls(_CAMELOT_TO_MAJOR[num], "major")

        k = _KEY_RE.match(text)
        if not k:
            raise ValueError(f"tonalidade não reconhecida: {text!r}")
        note = k.group(1).upper()
        if note not in _NOTE_TO_PC:
            raise ValueError(f"nota desconhecida: {note!r}")
        suffix = (k.group(2) or "").lower()
        mode: Mode = "minor" if suffix in ("m", "min", "minor") else "major"
        return cls(_NOTE_TO_PC[note], mode)

    @property
    def name(self) -> str:
        return f"{PITCH_CLASSES[self.tonic]} {self.mode}"

    @property
    def short_name(self) -> str:
        return f"{PITCH_CLASSES[self.tonic]}{'m' if self.mode == 'minor' else ''}"

    @property
    def camelot_number(self) -> int:
        return _MINOR_TO_CAMELOT[self.tonic] if self.mode == "minor" else _MAJOR_TO_CAMELOT[self.tonic]

    @property
    def camelot_letter(self) -> Literal["A", "B"]:
        return "A" if self.mode == "minor" else "B"

    @property
    def camelot(self) -> str:
        return f"{self.camelot_number}{self.camelot_letter}"

    def transpose(self, semitones: int) -> MusicalKey:
        """Transpõe a tonalidade por `semitones` semitons."""
        return MusicalKey((self.tonic + semitones) % 12, self.mode)

    def __str__(self) -> str:
        return f"{self.camelot} ({self.short_name})"


@dataclass(frozen=True)
class HarmonicMatch:
    """Resultado da avaliação de compatibilidade harmônica entre duas tonalidades."""

    score: float
    relation: str
    pitch_shift: int = 0  # semitons sugeridos na faixa de entrada (B)


def camelot_wheel_steps(n1: int, n2: int) -> int:
    """Distância circular assinada no relógio Camelot em [-5, +6] (positivo = sentido horário)."""
    diff = (n2 - n1) % 12
    return diff - 12 if diff > 6 else diff


def _raw_compatibility(k1: MusicalKey, k2: MusicalKey) -> tuple[float, str]:
    steps = camelot_wheel_steps(k1.camelot_number, k2.camelot_number)
    abs_steps = abs(steps)
    same_mode = k1.mode == k2.mode

    if abs_steps == 0 and same_mode:
        return 1.00, "exact"
    if abs_steps == 0 and not same_mode:
        return 0.94, "relative"
    if abs_steps == 1 and same_mode:
        return 0.92, "adjacent_fifth"
    if steps == 2 and same_mode:
        return 0.80, "energy_boost"
    if abs_steps == 1 and not same_mode:
        return 0.76, "diagonal"
    if steps == -2 and same_mode:
        return 0.72, "energy_drop"
    if abs_steps == 5 and same_mode:
        # +7 posições Camelot = +1 semitom (modulação ascendente)
        return 0.65, "semitone_modulation"
    if abs_steps == 2 and not same_mode:
        return 0.58, "distant_relative"
    if abs_steps == 3:
        return 0.45, "minor_third_shift"
    return max(0.15, 0.50 - 0.06 * abs_steps - (0.08 if not same_mode else 0.0)), "clash"


def harmonic_compatibility(k1: MusicalKey, k2: MusicalKey, allow_pitch_shift: bool = True) -> HarmonicMatch:
    """Avalia compatibilidade harmônica entre k1 (saindo) e k2 (entrando).

    Quando `allow_pitch_shift=True`, testa também ±1 semitom em k2 (com penalidade
    acústica de 0.07 por semitom para evitar alterar timbres desnecessariamente).
    """
    base_score, base_rel = _raw_compatibility(k1, k2)
    best = HarmonicMatch(base_score, base_rel, 0)
    if not allow_pitch_shift or base_score >= 0.90:
        return best

    for shift in (-1, 1):
        shifted_score, shifted_rel = _raw_compatibility(k1, k2.transpose(shift))
        penalized = shifted_score - 0.07 * abs(shift)
        if penalized > best.score + 0.04:
            best = HarmonicMatch(round(penalized, 4), f"pitch_shift({shift:+d}):{shifted_rel}", shift)
    return best


# Matriz de projeção Tonnetz 6x12 (Harte, Sandler & Gasser, 2006)
# Projeta o vetor de 12 classes de altura nos 3 círculos harmônicos:
# - Quintas justas (r1 = 1.0)
# - Terças menores (r2 = 1.0)
# - Terças maiores (r3 = 0.5)
def _build_tonnetz_matrix() -> np.ndarray:
    l_idx = np.arange(12, dtype=np.float64)
    r1, r2, r3 = 1.0, 1.0, 0.5
    phi = np.vstack([
        r1 * np.sin(l_idx * (7.0 * math.pi / 6.0)),
        r1 * np.cos(l_idx * (7.0 * math.pi / 6.0)),
        r2 * np.sin(l_idx * (3.0 * math.pi / 2.0)),
        r2 * np.cos(l_idx * (3.0 * math.pi / 2.0)),
        r3 * np.sin(l_idx * (2.0 * math.pi / 3.0)),
        r3 * np.cos(l_idx * (2.0 * math.pi / 3.0)),
    ])
    return phi


TONNETZ_MATRIX: np.ndarray = _build_tonnetz_matrix()


def chroma_to_tonnetz(chroma: np.ndarray) -> np.ndarray:
    """Projeta cromagrama de forma (12, ...) no espaço harmônico Tonnetz de forma (6, ...)."""
    c = np.asarray(chroma, dtype=np.float64)
    if c.shape[0] != 12:
        raise ValueError(f"esperado eixo 0 com 12 classes de altura, recebido {c.shape}")
    norm = np.sum(np.abs(c), axis=0, keepdims=True) + 1e-8
    return TONNETZ_MATRIX @ (c / norm)


def tonnetz_distance(chroma_a: np.ndarray, chroma_b: np.ndarray) -> np.ndarray:
    """Distância euclidiana normalizada [0, 1] no espaço Tonnetz quadro a quadro."""
    ta = chroma_to_tonnetz(chroma_a)
    tb = chroma_to_tonnetz(chroma_b)
    # Raio máximo de um ponto Tonnetz é sqrt(1^2 + 1^2 + 0.5^2) = 1.5 => diâmetro = 3.0
    dist = np.linalg.norm(ta - tb, axis=0) / 3.0
    return np.clip(dist, 0.0, 1.0)

"""Grade de batidas, compassos (downbeats) e rampas contínuas de BPM por integração de fase.

Módulo 100% puro (sem I/O): toda a lógica temporal do AutoMix opera em índices de batida.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from statistics import median
from typing import Literal

import numpy as np

RampCurve = Literal["constant", "linear", "s_curve"]


@dataclass(frozen=True)
class BeatGrid:
    """Instantes (em segundos) de cada batida da música, com suporte a compassos e frases.

    Batidas fracionárias são interpoladas linearmente entre batidas adjacentes e
    valores fora da grade são extrapolados pelo período mediano.
    """

    times: tuple[float, ...]
    downbeats: tuple[int, ...] = ()
    beats_per_bar: int = 4

    def __post_init__(self) -> None:
        if len(self.times) < 2:
            raise ValueError("a grade precisa de pelo menos 2 batidas")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("as batidas precisam estar em ordem estritamente crescente")
        if self.beats_per_bar < 1:
            raise ValueError("beats_per_bar precisa ser >= 1")
        if self.downbeats:
            n = len(self.times)
            if any(d < 0 or d >= n for d in self.downbeats):
                raise ValueError("índices de downbeat fora dos limites da grade")

    @classmethod
    def regular(
        cls,
        bpm: float,
        count: int,
        offset: float = 0.0,
        beats_per_bar: int = 4,
        first_downbeat: int = 0,
    ) -> BeatGrid:
        if bpm <= 0:
            raise ValueError("BPM precisa ser maior que zero")
        step = 60.0 / bpm
        times = tuple(offset + i * step for i in range(count))
        downbeats = tuple(range(first_downbeat % beats_per_bar, count, beats_per_bar))
        return cls(times=times, downbeats=downbeats, beats_per_bar=beats_per_bar)

    @property
    def period(self) -> float:
        return median(b - a for a, b in zip(self.times, self.times[1:]))

    @property
    def bpm(self) -> float:
        return 60.0 / self.period

    @property
    def downbeat_phase(self) -> int:
        """Fase dominante (0..beats_per_bar-1) do primeiro tempo do compasso."""
        if not self.downbeats:
            return 0
        counts = [0] * self.beats_per_bar
        for d in self.downbeats:
            counts[d % self.beats_per_bar] += 1
        return int(max(range(self.beats_per_bar), key=lambda k: counts[k]))

    def __len__(self) -> int:
        return len(self.times)

    def time(self, beat: float) -> float:
        """Instante (em segundos) em que a batida `beat` ocorre."""
        last = len(self.times) - 1
        if beat < 0:
            return self.times[0] + beat * self.period
        if beat >= last:
            return self.times[-1] + (beat - last) * self.period
        i = int(math.floor(beat))
        frac = beat - i
        return self.times[i] + frac * (self.times[i + 1] - self.times[i])

    def beat(self, t: float) -> float:
        """Inverso de `time`: índice fracionário de batida no instante `t`."""
        if t < self.times[0]:
            return (t - self.times[0]) / self.period
        if t >= self.times[-1]:
            return len(self.times) - 1 + (t - self.times[-1]) / self.period
        i = bisect_right(self.times, t) - 1
        return i + (t - self.times[i]) / (self.times[i + 1] - self.times[i])

    def times_array(self, beats: np.ndarray) -> np.ndarray:
        """Versão vetorizada de `time(beat)` para arrays NumPy."""
        n = len(self.times)
        idx = np.arange(n, dtype=np.float64)
        t_arr = np.asarray(self.times, dtype=np.float64)
        b = np.asarray(beats, dtype=np.float64)
        out = np.interp(b, idx, t_arr)
        low = b < 0
        high = b > n - 1
        if np.any(low):
            out[low] = t_arr[0] + b[low] * self.period
        if np.any(high):
            out[high] = t_arr[-1] + (b[high] - (n - 1)) * self.period
        return out

    def beats_array(self, times: np.ndarray) -> np.ndarray:
        """Versão vetorizada de `beat(t)` (inverso exato de `times_array`)."""
        n = len(self.times)
        idx = np.arange(n, dtype=np.float64)
        t_arr = np.asarray(self.times, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        out = np.interp(t, t_arr, idx)
        low = t < t_arr[0]
        high = t > t_arr[-1]
        if np.any(low):
            out[low] = (t[low] - t_arr[0]) / self.period
        if np.any(high):
            out[high] = (n - 1) + (t[high] - t_arr[-1]) / self.period
        return out

    def local_bpm(self, beat: float) -> float:
        """Andamento instantâneo (BPM) do intervalo de batida que contém `beat`."""
        last_interval = len(self.times) - 2
        i = min(max(int(math.floor(beat)), 0), last_interval)
        return 60.0 / (self.times[i + 1] - self.times[i])

    def shifted(self, offset_seconds: float) -> BeatGrid:
        """Cópia da grade deslocada no tempo (positivo = batidas mais tarde)."""
        if abs(offset_seconds) < 1e-12:
            return self
        return BeatGrid(
            times=tuple(t + offset_seconds for t in self.times),
            downbeats=self.downbeats,
            beats_per_bar=self.beats_per_bar,
        )

    def half_tempo(self, phase: int = 0) -> BeatGrid:
        """Subamostra a grade para metade do andamento (1 batida a cada 2 originais)."""
        p = phase % 2
        times = self.times[p::2]
        if len(times) < 2:
            raise ValueError("grade muito curta para reduzir andamento pela metade")
        downbeats = tuple((d - p) // 2 for d in self.downbeats if d >= p and (d - p) % 2 == 0)
        return BeatGrid(times=times, downbeats=downbeats, beats_per_bar=self.beats_per_bar)

    def double_tempo(self) -> BeatGrid:
        """Duplica a densidade de batidas interpolando o ponto médio entre batidas adjacentes."""
        t = np.asarray(self.times, dtype=np.float64)
        doubled = np.empty(2 * len(t) - 1, dtype=np.float64)
        doubled[0::2] = t
        doubled[1::2] = 0.5 * (t[:-1] + t[1:])
        downbeats = tuple(d * 2 for d in self.downbeats if d * 2 < len(doubled))
        return BeatGrid(
            times=tuple(float(v) for v in doubled),
            downbeats=downbeats,
            beats_per_bar=self.beats_per_bar,
        )

    def regularized(
        self,
        half_window: int = 12,
        clip_sigma: float = 2.5,
        floor_seconds: float = 0.002,
        max_iter: int = 4,
    ) -> BeatGrid:
        """Remove o jitter de quantização e os outliers do beat tracker por ajuste linear local robusto.

        Beat trackers baseados em quadros (ex.: `librosa`, hop de 512 amostras) entregam batidas
        quantizadas em ~11.6 ms e erros pontuais de dezenas de ms. Como o warp de transição segue a
        grade batida a batida, esse ruído vira oscilação de andamento audível. Para cada batida `i`,
        ajusta uma reta `t(k)` às batidas vizinhas `[i - half_window, i + half_window]`, descarta
        resíduos acima de `clip_sigma` desvios robustos (MAD) e reavalia a reta em `i`. É local (não
        global) para acompanhar variações reais de andamento ao longo da música.
        """
        t = np.asarray(self.times, dtype=np.float64)
        n = len(t)
        if n < 4:
            return self
        w_len = min(n, 2 * half_window + 1)
        k = np.arange(n, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)

        for i in range(n):
            lo = max(0, min(i - half_window, n - w_len))
            x = k[lo : lo + w_len] - i
            y = t[lo : lo + w_len]
            keep = np.ones(w_len, dtype=bool)
            value = t[i]
            for _ in range(max_iter):
                xs, ys = x[keep], y[keep]
                s0 = float(len(xs))
                sx, sy = float(xs.sum()), float(ys.sum())
                den = s0 * float(np.dot(xs, xs)) - sx * sx
                if s0 < 3 or den <= 0.0:
                    break
                slope = (s0 * float(np.dot(xs, ys)) - sx * sy) / den
                value = (sy - slope * sx) / s0
                residual = y - (value + slope * x)
                scale = max(floor_seconds, 1.4826 * float(np.median(np.abs(residual[keep]))))
                new_keep = np.abs(residual) <= clip_sigma * scale
                if int(new_keep.sum()) < 3 or np.array_equal(new_keep, keep):
                    break
                keep = new_keep
            out[i] = value

        # Garante ordem estritamente crescente (proteção numérica em grades degeneradas)
        min_step = 0.25 * float(np.median(np.diff(t)))
        for i in range(1, n):
            if out[i] < out[i - 1] + min_step:
                out[i] = out[i - 1] + min_step

        return BeatGrid(
            times=tuple(float(v) for v in out),
            downbeats=self.downbeats,
            beats_per_bar=self.beats_per_bar,
        )

    def snap_to_bar(self, beat: float, direction: Literal["nearest", "floor", "ceil"] = "nearest") -> int:
        """Alinha uma batida ao downbeat (tempo 1 do compasso) mais próximo."""
        p = self.downbeat_phase
        bpb = self.beats_per_bar
        shifted = (beat - p) / bpb
        if direction == "floor":
            bar = math.floor(shifted)
        elif direction == "ceil":
            bar = math.ceil(shifted)
        else:
            bar = round(shifted)
        snapped = p + bar * bpb
        return max(0, min(len(self.times) - 1, int(snapped)))

    def snap_to_phrase(self, beat: float, phrase_bars: int = 4) -> int:
        """Alinha uma batida ao início da frase musical (múltiplo de `phrase_bars` compassos)."""
        p = self.downbeat_phase
        step = self.beats_per_bar * phrase_bars
        bar_group = round((beat - p) / step)
        snapped = p + bar_group * step
        return max(0, min(len(self.times) - 1, int(snapped)))

    def phrase_boundaries(self, phrase_bars: int = 8) -> tuple[int, ...]:
        """Retorna os índices de batida de todos os inícios de frase na música."""
        step = self.beats_per_bar * phrase_bars
        return tuple(range(self.downbeat_phase, len(self.times), step))


@dataclass(frozen=True)
class TempoRamp:
    """Rampa contínua de andamento B(phi) entre `bpm_start` e `bpm_end` ao longo de `beats` batidas.

    Usa integração analítica exata de fase:
        dt = (60 / B(phi)) * dphi

    Suporta três perfis analíticos inversíveis com precisão de máquina:
    - 'constant': B(u) = B_0
    - 'linear':   B(u) = B_0 + (B_1 - B_0) * u
    - 's_curve':  B(u) = (B_0 + B_1)/2 - (B_1 - B_0)/2 * cos(pi * u)
                  (integral exata via substituição de Weierstrass; duração total = 60*N / sqrt(B_0*B_1))
    """

    bpm_start: float
    bpm_end: float
    beats: float
    curve: RampCurve = "s_curve"

    def __post_init__(self) -> None:
        if self.bpm_start <= 0 or self.bpm_end <= 0:
            raise ValueError("BPMs da rampa precisam ser maiores que zero")
        if self.beats <= 0:
            raise ValueError("duração em batidas da rampa precisa ser maior que zero")
        if self.curve not in ("constant", "linear", "s_curve"):
            raise ValueError(f"curva desconhecida: {self.curve!r}")

    @property
    def _is_flat(self) -> bool:
        return self.curve == "constant" or abs(self.bpm_end - self.bpm_start) < 1e-6

    @property
    def duration(self) -> float:
        """Duração exata (em segundos) da transição completa de `beats` batidas."""
        return float(self.time(self.beats))

    def bpm_at_beat(self, phi: float | np.ndarray) -> float | np.ndarray:
        """Andamento instantâneo B(phi) na posição de batida `phi`."""
        scalar = np.isscalar(phi)
        u = np.clip(np.asarray(phi, dtype=np.float64) / self.beats, 0.0, 1.0)
        if self._is_flat:
            res = np.full_like(u, self.bpm_start)
        elif self.curve == "linear":
            res = self.bpm_start + (self.bpm_end - self.bpm_start) * u
        else:
            a = 0.5 * (self.bpm_start + self.bpm_end)
            b = 0.5 * (self.bpm_end - self.bpm_start)
            res = a - b * np.cos(np.pi * u)
        return float(res) if scalar else res

    def time(self, phi: float | np.ndarray) -> float | np.ndarray:
        """Instante t(phi) em segundos correspondente à posição de batida `phi` em [0, beats]."""
        scalar = np.isscalar(phi)
        p = np.clip(np.asarray(phi, dtype=np.float64), 0.0, self.beats)
        u = p / self.beats

        if self._is_flat:
            t = 60.0 * p / self.bpm_start
        elif self.curve == "linear":
            delta = self.bpm_end - self.bpm_start
            t = (60.0 * self.beats / delta) * np.log1p((delta / self.bpm_start) * u)
        else:
            # S-curve analítica via Weierstrass:
            # int_0^u ds / (B0 cos^2(pi*s/2) + B1 sin^2(pi*s/2))
            # = (2 / (pi * sqrt(B0*B1))) * arctan(sqrt(B1/B0) * tan(pi*u/2))
            geom = math.sqrt(self.bpm_start * self.bpm_end)
            ratio = math.sqrt(self.bpm_end / self.bpm_start)
            half_angle = 0.5 * np.pi * u
            # atan2 evita overflow exatamente em u = 1.0 (tan(pi/2) = inf)
            ang = np.arctan2(ratio * np.sin(half_angle), np.cos(half_angle))
            t = (120.0 * self.beats / (np.pi * geom)) * ang

        return float(t) if scalar else t

    def beat(self, t: float | np.ndarray) -> float | np.ndarray:
        """Inverso exato de `time`: posição de batida phi(t) no instante `t` em [0, duration]."""
        scalar = np.isscalar(t)
        dur = self.duration
        ts = np.clip(np.asarray(t, dtype=np.float64), 0.0, dur)

        if self._is_flat:
            phi = ts * (self.bpm_start / 60.0)
        elif self.curve == "linear":
            delta = self.bpm_end - self.bpm_start
            phi = (self.beats * self.bpm_start / delta) * np.expm1(delta * ts / (60.0 * self.beats))
        else:
            geom = math.sqrt(self.bpm_start * self.bpm_end)
            inv_ratio = math.sqrt(self.bpm_start / self.bpm_end)
            theta = (np.pi * geom / (120.0 * self.beats)) * ts
            u = (2.0 / np.pi) * np.arctan2(inv_ratio * np.sin(theta), np.cos(theta))
            phi = self.beats * u

        return float(phi) if scalar else phi

    def speed_ratio(self, phi: float | np.ndarray, source_bpm: float) -> float | np.ndarray:
        """Razão de velocidade instantânea B(phi) / source_bpm (>1 acelera, <1 desacelera)."""
        if source_bpm <= 0:
            raise ValueError("source_bpm precisa ser maior que zero")
        return self.bpm_at_beat(phi) / source_bpm

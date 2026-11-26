"""Modelo de estilo embutido: começa igual à regra fixa e aprende com o usuário, sem treino manual.

O app não tem mais rodadas, taxa de aprendizado nem lote para configurar. O modelo já vem pronto: sem nenhuma
preferência guardada ele devolve exatamente o estilo que a regra fixa do planner escolheu. A cada sinal do
usuário ele se ajusta de novo, na hora.

**De onde vêm as preferências.** Cada uma diz "o estilo W soou melhor que L nesta virada":

1. Votos do teste A/B. O vencedor ganha do perdedor. Em "Nenhuma", o estilo que o usuário diz que usaria
   ganha dos dois rejeitados. Empate, e "Nenhuma" sem estilo escolhido, ficam registrados mas não ensinam nada.
2. Trocas de estilo feitas à mão que chegaram até a exportação: o estilo novo ganha do anterior.
3. Revisões por IA que trocaram o estilo, exceto as forçadas por bandeira da auditoria: o novo ganha do
   original. Valem menos (`SOURCE_WEIGHTS`), porque a IA segue as regras do próprio prompt.

**Modelo.** É a comparação pareada de Bradley & Terry (1952, *Biometrika* 39(3/4):324–345,
doi:10.2307/2334029): P(W ≻ L) = σ(u_W − u_L).
- Aqui a força de cada estilo depende da virada: u_s(x) = b_s + w_s · z(x).
- z(x) marca em que faixa cada um de 6 traços da janela caiu (`TRAITS`), num vetor de 0/1 com exatamente 6 uns.
  Duas viradas que dividem k traços compartilham k/6 do que foi aprendido em uma delas.
- O ajuste é por máxima verossimilhança com penalidade L2. É um problema convexo, então a solução é única e
  determinística.
- São escolhas minhas, sem fonte (provisório): a extensão com contexto, as faixas, a penalidade e o limiar de troca.

**Decisão.** O modelo parte do estilo da regra e só o troca por um estilo s* que já ganhou dele diretamente
(num voto, numa troca à mão ou numa revisão), e só quando estima P(s* ≻ estilo da regra) ≥ `OVERRIDE_PROBABILITY`
nesta virada.
- Sem preferências todas as forças valem 0 (P = 0,5), então nunca troca e não tem como travar num estilo só, que
  foi a falha medida na rede treinada à mão em 2026-11-24.
- A exigência de comparação direta evita trocas só por transitividade. Medido nos dados reais do set2 em
  2026-11-24: 9 das 13 revisões diziam "Troca de graves ganha de Mistura longa/Filtro"; sem a exigência, a força
  global de Troca de graves passava das trocas de drop (que nunca foram comparadas com ela) e 8 das 10 transições
  mudavam.

Os traços usam as mesmas medidas da regra (`rule_style_for_window`) e a mesma função (`window_measures`) no
ajuste e no planner, para o que foi aprendido valer igual nos dois lados.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle, harmonic_compatibility
from ..io import find_sidecar_analysis, load_analysis
from .review_dataset import ListeningFeedback, ReviewedTransition
from .trainer import STRETCH_COST_CUT, STRETCH_COST_SHORT, transition_stretch_cost

PreferenceSource = Literal["ab_vote", "manual_edit", "ai_review"]

# Sobe quando `WindowMeasures.features` muda: registros gravados com outra versão têm a virada recalculada
FEATURES_VERSION = 1

# --- Hiperparâmetros (provisório: escolhas minhas, sem fonte; calibrar pelo uso) ---
# Penalidade L2 em todas as forças. Com 2,0, um único voto na mesma virada leva P(vencedor ≻ perdedor) a ~0,80
# e uma virada que divide 3 dos 6 traços a ~0,69 (abaixo do limiar: não troca).
L2_PENALTY = 2.0
# Só troca o estilo da regra quando P(s* ≻ regra) passa disto. Com o L2 acima, um voto não troca um estilo que
# nunca foi comparado (P ≈ 0,67), mas "Nenhuma" + estilo escolhido troca (P ≈ 0,75).
OVERRIDE_PROBABILITY = 0.70
SOURCE_WEIGHTS: dict[str, float] = {"ab_vote": 1.0, "manual_edit": 1.0, "ai_review": 0.5}

# Faixas de cada traço, com limites tirados dos limiares da própria regra fixa (provisório)
STRETCH_EDGES = (STRETCH_COST_SHORT, STRETCH_COST_CUT)
VOCAL_EDGES = (0.12, 0.25)
PERCUSSION_EDGES = (0.35, 0.40)
ENERGY_EDGES = (-0.08, 0.12)
HARMONY_EDGES = (0.50, 0.80)

# (nome, rótulos das faixas em pt-BR) na ordem do vetor de traços
TRAITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("stretch", ("BPM próximos", "BPM um pouco distantes", "BPM muito distantes")),
    ("vocal", ("sem vocais juntos", "alguns vocais juntos", "vocais juntos")),
    ("percussion", ("pouca percussão", "percussão média", "muita percussão")),
    ("energy", ("energia caindo", "energia estável", "energia subindo")),
    ("loop_out", ("sem loop de saída", "com loop de saída")),
    ("harmony", ("tons em choque", "tons razoáveis", "tons compatíveis")),
)
N_FEATURES = sum(len(labels) for _, labels in TRAITS)

_STYLES: tuple[TransitionStyle, ...] = TRANSITION_STYLES
_IDX: dict[str, int] = {s: i for i, s in enumerate(_STYLES)}


def _bin(value: float, edges: tuple[float, float]) -> int:
    if value <= edges[0]:
        return 0
    return 1 if value <= edges[1] else 2


@dataclass(frozen=True)
class WindowMeasures:
    """As medidas da janela de virada que a regra fixa usa, mais a compatibilidade harmônica."""

    stretch_cost: float
    vocal_overlap: float
    perc_avg: float
    energy_jump: float
    has_loop_out: bool
    camelot_score: float

    def bins(self) -> tuple[int, ...]:
        """Faixa de cada traço, na ordem de `TRAITS`."""
        return (
            _bin(self.stretch_cost, STRETCH_EDGES),
            _bin(self.vocal_overlap, VOCAL_EDGES),
            _bin(self.perc_avg, PERCUSSION_EDGES),
            _bin(self.energy_jump, ENERGY_EDGES),
            1 if self.has_loop_out else 0,
            _bin(self.camelot_score, HARMONY_EDGES),
        )

    def features(self) -> np.ndarray:
        """Vetor 0/1 `(N_FEATURES,)` com um 1 por traço (a faixa em que a medida caiu)."""
        z = np.zeros(N_FEATURES, dtype=np.float64)
        offset = 0
        for (_, labels), b in zip(TRAITS, self.bins(), strict=True):
            z[offset + b] = 1.0
            offset += len(labels)
        return z

    def describe(self) -> list[str]:
        """Rótulos em pt-BR das faixas desta janela (para explicar o que o modelo olha)."""
        return [labels[b] for (_, labels), b in zip(TRAITS, self.bins(), strict=True)]


def window_measures(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    bpm_a: float,
    bpm_b: float,
    camelot_score: float,
) -> WindowMeasures:
    """Medidas da janela, calculadas como em `rule_style_for_window` (mesmo loop de saída, criatividade padrão)."""
    from ..planner.cue_selector import find_best_loop_out

    n = max(1, int(n_beats))
    pa = a.profile.slice_beats(cue_out_a - n, cue_out_a)
    pb = b.profile.slice_beats(cue_in_b, cue_in_b + n)
    m = min(len(pa), len(pb))
    voc_ov = float(np.mean(pa.vocal_activity[:m] * pb.vocal_activity[:m])) if m else 0.0
    perc_a = float(np.mean(pa.percussive_ratio)) if len(pa) else 0.0
    perc_b = float(np.mean(pb.percussive_ratio)) if len(pb) else 0.0

    ea_full = a.profile.energy_normalized()
    eb_full = b.profile.energy_normalized()
    ea_win = ea_full[max(0, cue_out_a - n) : cue_out_a]
    eb_win = eb_full[cue_in_b : min(len(eb_full), cue_in_b + n)]
    e_jump = (float(np.mean(eb_win)) if len(eb_win) else 0.0) - (float(np.mean(ea_win)) if len(ea_win) else 0.0)

    return WindowMeasures(
        stretch_cost=float(transition_stretch_cost(bpm_a, bpm_b)),
        vocal_overlap=voc_ov,
        perc_avg=0.5 * (perc_a + perc_b),
        energy_jump=e_jump,
        has_loop_out=find_best_loop_out(a, cue_out_a, n) is not None,
        camelot_score=float(camelot_score),
    )


def transition_features(
    a: TrackAnalysis,
    b: TrackAnalysis,
    cue_out_a: int,
    cue_in_b: int,
    n_beats: int,
    *,
    bpm_a: float,
    bpm_b: float,
    shift_a: int = 0,
    shift_b: int = 0,
) -> tuple[np.ndarray, float]:
    """`(traços, compatibilidade harmônica)` da virada como ela toca no plano.

    Usa o tom das janelas (`key_at_range`, para faixas que modulam) já com o pitch shift de cada faixa. É a
    mesma função no planner (na hora de decidir o estilo) e no servidor (A/B e trocas exportadas): o voto cai
    na mesma faixa de traços que o planner consulta depois.
    """
    n = max(1, int(n_beats))
    key_a = a.key_at_range(cue_out_a - n, cue_out_a).transpose(int(shift_a))
    key_b = b.key_at_range(cue_in_b, cue_in_b + n).transpose(int(shift_b))
    camelot = float(harmonic_compatibility(key_a, key_b, allow_pitch_shift=False).score)
    z = window_measures(
        a, b, cue_out_a, cue_in_b, n, bpm_a=bpm_a, bpm_b=bpm_b, camelot_score=camelot,
    ).features()
    return z, camelot


# --- Modelo ---


@dataclass(frozen=True)
class StylePreference:
    """Uma comparação: `winner` soou melhor que `loser` na virada descrita por `features`."""

    winner: TransitionStyle
    loser: TransitionStyle
    features: np.ndarray
    weight: float
    source: PreferenceSource
    window: str = ""  # arquivos e cues da virada, só para conferência


class StylePreferenceModel:
    """Forças ajustadas: `bias` `(n_estilos,)` e `weights` `(n_estilos, N_FEATURES)`. Vazio = regra fixa."""

    def __init__(
        self,
        bias: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        *,
        n_preferences: int = 0,
        observed: Iterable[tuple[str, str]] = (),
    ) -> None:
        s = len(_STYLES)
        self.bias = np.zeros(s) if bias is None else np.asarray(bias, dtype=np.float64).reshape(s)
        self.weights = (
            np.zeros((s, N_FEATURES)) if weights is None
            else np.asarray(weights, dtype=np.float64).reshape(s, N_FEATURES)
        )
        self.n_preferences = int(n_preferences)
        # Pares (vencedor, perdedor) vistos diretamente nos dados: só eles autorizam trocar o estilo da regra
        self.observed: frozenset[tuple[str, str]] = frozenset((str(w), str(lose)) for w, lose in observed)

    @classmethod
    def empty(cls) -> StylePreferenceModel:
        return cls()

    @property
    def is_empty(self) -> bool:
        return self.n_preferences == 0

    def strengths(self, z: np.ndarray) -> np.ndarray:
        """Força de cada estilo nesta virada, `(n_estilos,)`, na ordem de `TRANSITION_STYLES`."""
        return self.bias + self.weights @ np.asarray(z, dtype=np.float64)

    def win_probability(self, style: str, other: str, z: np.ndarray) -> float:
        """P(`style` soa melhor que `other` nesta virada) segundo o modelo."""
        u = self.strengths(z)
        return float(expit(u[_IDX[style]] - u[_IDX[other]]))

    def decide(
        self,
        z: np.ndarray,
        rule_style: TransitionStyle,
        *,
        allowed: Iterable[str] | None = None,
    ) -> TransitionStyle:
        """Estilo para esta virada: o da regra, salvo quando um estilo que já ganhou dele diretamente o vence
        aqui com P ≥ `OVERRIDE_PROBABILITY`."""
        if self.is_empty or rule_style not in _IDX:
            return rule_style
        candidates = [
            s for s in (allowed if allowed is not None else _STYLES)
            if s in _IDX and s != rule_style and (s, rule_style) in self.observed
        ]
        if not candidates:
            return rule_style
        u = self.strengths(z)
        # Maior força; empate resolvido pela ordem fixa dos estilos (determinístico)
        best = max(candidates, key=lambda s: (u[_IDX[s]], -_IDX[s]))
        p = float(expit(u[_IDX[best]] - u[_IDX[rule_style]]))
        return best if p >= OVERRIDE_PROBABILITY else rule_style  # type: ignore[return-value]

    def challenger(
        self,
        z: np.ndarray,
        current: str,
        *,
        exclude: Iterable[str] = (),
        rng: random.Random | None = None,
    ) -> TransitionStyle | None:
        """Melhor alternativa a `current` para comparar no A/B. Empates (ex.: sem dados) são sorteados."""
        blocked = set(exclude) | {current}
        candidates = [s for s in _STYLES if s not in blocked]
        if not candidates:
            return None
        u = self.strengths(z)
        top = max(u[_IDX[s]] for s in candidates)
        tied = [s for s in candidates if u[_IDX[s]] >= top - 1e-9]
        return (rng or random.SystemRandom()).choice(tied)

    def to_dict(self) -> dict[str, Any]:
        return {
            "styles": list(_STYLES),
            "features_version": FEATURES_VERSION,
            "n_preferences": self.n_preferences,
            "observed": sorted([w, lose] for w, lose in self.observed),
            "bias": [round(float(v), 6) for v in self.bias],
            "weights": [[round(float(v), 6) for v in row] for row in self.weights],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StylePreferenceModel:
        """Lê `to_dict`. Outra lista de estilos ou de traços não vale: devolve o modelo vazio (refazer o ajuste)."""
        if list(raw.get("styles") or []) != list(_STYLES) or raw.get("features_version") != FEATURES_VERSION:
            return cls.empty()
        try:
            return cls(
                np.asarray(raw["bias"], dtype=np.float64),
                np.asarray(raw["weights"], dtype=np.float64),
                n_preferences=int(raw.get("n_preferences", 0)),
                observed=[(str(pair[0]), str(pair[1])) for pair in raw.get("observed") or [] if len(pair) == 2],
            )
        except (KeyError, TypeError, ValueError):
            return cls.empty()


def fit_style_model(
    preferences: Sequence[StylePreference],
    *,
    l2: float = L2_PENALTY,
) -> StylePreferenceModel:
    """Máxima verossimilhança penalizada (L2) do Bradley–Terry com contexto. Sem preferências: modelo vazio."""
    usable = [
        p for p in preferences
        if p.winner in _IDX and p.loser in _IDX and p.winner != p.loser and p.weight > 0.0
    ]
    if not usable:
        return StylePreferenceModel.empty()
    n_s = len(_STYLES)
    z = np.stack([np.asarray(p.features, dtype=np.float64).reshape(N_FEATURES) for p in usable])
    wi = np.asarray([_IDX[p.winner] for p in usable])
    li = np.asarray([_IDX[p.loser] for p in usable])
    om = np.asarray([p.weight for p in usable], dtype=np.float64)

    def _objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[:n_s]
        w = theta[n_s:].reshape(n_s, N_FEATURES)
        d = (b[wi] - b[li]) + np.einsum("nf,nf->n", w[wi] - w[li], z)
        loss = float(np.sum(om * np.logaddexp(0.0, -d))) + 0.5 * l2 * float(theta @ theta)
        g = -om * expit(-d)  # derivada da perda em relação a d
        gb = np.zeros(n_s)
        np.add.at(gb, wi, g)
        np.add.at(gb, li, -g)
        gw = np.zeros((n_s, N_FEATURES))
        np.add.at(gw, wi, g[:, None] * z)
        np.add.at(gw, li, -g[:, None] * z)
        return loss, np.concatenate([gb, gw.ravel()]) + l2 * theta

    res = minimize(
        _objective, np.zeros(n_s * (1 + N_FEATURES)), jac=True, method="L-BFGS-B",
        options={"maxiter": 1000, "gtol": 1e-10},
    )
    theta = np.asarray(res.x, dtype=np.float64)
    return StylePreferenceModel(
        theta[:n_s], theta[n_s:], n_preferences=len(usable), observed={(p.winner, p.loser) for p in usable},
    )


# --- Fontes de preferência (arquivos .jsonl em ~/.automix/training) ---


@dataclass
class PreferenceStats:
    """Contagem por fonte das preferências usadas no último ajuste."""

    votes: int = 0  # votos A/B que ensinaram algo (com vencedor ou estilo escolhido em "Nenhuma")
    votes_total: int = 0  # todos os votos válidos depois do último recomeço (inclui empates)
    edits: int = 0
    reviews: int = 0
    skipped: int = 0  # registros sem análise das músicas ou com janela que não cabe nelas

    def to_dict(self) -> dict[str, int]:
        return {
            "votes": self.votes, "votes_total": self.votes_total, "edits": self.edits,
            "reviews": self.reviews, "skipped": self.skipped,
        }


def _norm(path: str) -> str:
    return str(Path(path).expanduser().resolve())


class _AnalysisResolver:
    """Acha a análise de cada faixa: a biblioteca aberta, o `.analysis.json` guardado ou o arquivo ao lado do áudio."""

    def __init__(self, analyses: Iterable[TrackAnalysis]) -> None:
        self.by_file = {_norm(a.file): a for a in analyses}
        self._loaded: dict[str, TrackAnalysis | None] = {}

    def get(self, audio: str, analysis_path: str | None) -> TrackAnalysis | None:
        if not audio:
            return None
        hit = self.by_file.get(_norm(audio))
        if hit is not None:
            return hit
        key = f"{_norm(audio)}|{analysis_path or ''}"
        if key not in self._loaded:
            found: TrackAnalysis | None = None
            try:
                if analysis_path and Path(analysis_path).expanduser().exists():
                    found = load_analysis(Path(analysis_path).expanduser())
                elif Path(audio).expanduser().exists():
                    sidecar = find_sidecar_analysis(Path(audio).expanduser())
                    found = sidecar[0] if sidecar is not None else None
            except Exception:  # análise ilegível conta como ausente
                found = None
            self._loaded[key] = found
        return self._loaded[key]


def _opt_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def window_key(file_a: str, file_b: str, cue_out_a: int, cue_in_b: int, beats: int) -> str:
    return f"{_norm(file_a)}|{_norm(file_b)}|{int(cue_out_a)}|{int(cue_in_b)}|{int(beats)}"


def features_for_record(
    raw: Mapping[str, Any],
    resolver: _AnalysisResolver,
    cache: dict[str, np.ndarray] | None = None,
) -> np.ndarray | None:
    """Traços da virada de um registro: os gravados nele (mesma versão) ou recalculados a partir das análises."""
    stored = raw.get("features")
    if raw.get("features_version") == FEATURES_VERSION and isinstance(stored, list) and len(stored) == N_FEATURES:
        try:
            return np.asarray(stored, dtype=np.float64)
        except (TypeError, ValueError):
            pass
    try:
        file_a, file_b = str(raw["file_a"]), str(raw["file_b"])
        cue_out_a, cue_in_b, beats = int(raw["cue_out_a"]), int(raw["cue_in_b"]), int(raw["beats"])
    except (KeyError, TypeError, ValueError):
        return None
    bpm_a, bpm_b = _opt_float(raw.get("bpm_a")), _opt_float(raw.get("bpm_b"))
    camelot = _opt_float(raw.get("camelot_score"))
    key = f"{window_key(file_a, file_b, cue_out_a, cue_in_b, beats)}|{bpm_a}|{bpm_b}|{camelot}"
    if cache is not None and key in cache:
        return cache[key]
    a = resolver.get(file_a, raw.get("analysis_a"))  # type: ignore[arg-type]
    b = resolver.get(file_b, raw.get("analysis_b"))  # type: ignore[arg-type]
    if a is None or b is None or beats < 1:
        return None
    if cue_out_a - beats < 0 or cue_out_a > len(a.profile) or cue_in_b < 0 or cue_in_b + beats > len(b.profile):
        return None
    if camelot is None:
        camelot = float(harmonic_compatibility(a.key, b.key, allow_pitch_shift=False).score)
    z = window_measures(
        a, b, cue_out_a, cue_in_b, beats,
        bpm_a=bpm_a if bpm_a is not None else float(a.bpm),
        bpm_b=bpm_b if bpm_b is not None else float(b.bpm),
        camelot_score=camelot,
    ).features()
    if cache is not None:
        cache[key] = z
    return z


def _jsonl_records(path: Path, skip_lines: int = 0) -> list[dict[str, Any]]:
    """Linhas JSON válidas de `path`, ignorando as `skip_lines` primeiras (as de antes do último recomeço)."""
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if i < skip_lines or not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError:
            continue
        if isinstance(raw, dict):
            out.append(raw)
    return out


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len(path.read_text(encoding="utf-8").splitlines())


def vote_pairs(raw: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """`(vencedor, perdedor)` de um voto A/B, de qualquer versão do registro. `None` = linha inválida.

    - v3 (modelo embutido) grava `positive_style` e `rejected_styles`.
    - v1/v2 (regra × rede) são lidas por `ListeningFeedback`, que deriva os mesmos dois campos.
    """
    if int(raw.get("v", 1) or 1) >= 3:
        pos = raw.get("positive_style")
        rejected = [str(s) for s in (raw.get("rejected_styles") or [])]
    else:
        try:
            fb = ListeningFeedback.from_dict(dict(raw))
        except (KeyError, TypeError, ValueError):
            return None
        pos, rejected = fb.positive_style, list(fb.rejected_styles)
    if pos not in _IDX:
        return []
    return [(str(pos), r) for r in dict.fromkeys(rejected) if r in _IDX and r != pos]


def collect_preferences(
    *,
    listening_path: Path,
    reviews_path: Path,
    edits_path: Path,
    analyses: Iterable[TrackAnalysis] = (),
    skip_lines: Mapping[str, int] | None = None,
    feature_cache: dict[str, np.ndarray] | None = None,
    include_flag_forced: bool = False,
) -> tuple[list[StylePreference], PreferenceStats]:
    """Lê as três fontes e devolve as comparações, com a contagem por fonte.

    `skip_lines` (`{"listening"|"reviews"|"edits": n}`) ignora as linhas gravadas antes do último recomeço.
    """
    skip = dict(skip_lines or {})
    resolver = _AnalysisResolver(analyses)
    prefs: list[StylePreference] = []
    stats = PreferenceStats()

    for raw in _jsonl_records(listening_path, int(skip.get("listening", 0))):
        pairs = vote_pairs(raw)
        if pairs is None:
            continue
        stats.votes_total += 1
        if not pairs:
            continue
        z = features_for_record(raw, resolver, feature_cache)
        if z is None:
            stats.skipped += 1
            continue
        stats.votes += 1
        win = window_key(str(raw.get("file_a", "")), str(raw.get("file_b", "")),
                         int(raw.get("cue_out_a", 0)), int(raw.get("cue_in_b", 0)), int(raw.get("beats", 0)))
        for w, lose in pairs:
            prefs.append(StylePreference(w, lose, z, SOURCE_WEIGHTS["ab_vote"], "ab_vote", win))  # type: ignore[arg-type]

    for raw in _jsonl_records(edits_path, int(skip.get("edits", 0))):
        to_s, from_s = raw.get("to_style"), raw.get("from_style")
        if to_s not in _IDX or from_s not in _IDX or to_s == from_s:
            continue
        z = features_for_record(raw, resolver, feature_cache)
        if z is None:
            stats.skipped += 1
            continue
        stats.edits += 1
        win = window_key(str(raw.get("file_a", "")), str(raw.get("file_b", "")),
                         int(raw.get("cue_out_a", 0)), int(raw.get("cue_in_b", 0)), int(raw.get("beats", 0)))
        prefs.append(StylePreference(to_s, from_s, z, SOURCE_WEIGHTS["manual_edit"], "manual_edit", win))  # type: ignore[arg-type]

    # A revisão mais recente de cada janela prevalece (como em `load_reviewed_transitions`)
    latest_review: dict[str, tuple[ReviewedTransition, dict[str, Any]]] = {}
    for raw in _jsonl_records(reviews_path, int(skip.get("reviews", 0))):
        try:
            ex = ReviewedTransition.from_dict(raw)
        except (KeyError, TypeError, ValueError):
            continue
        latest_review[window_key(ex.file_a, ex.file_b, ex.cue_out_a, ex.cue_in_b, ex.beats)] = (ex, raw)
    for ex, raw in latest_review.values():
        if not ex.style_changed or ex.original_style not in _IDX:
            continue
        if ex.label_origin == "forced" and not include_flag_forced:
            continue
        z = features_for_record(raw, resolver, feature_cache)
        if z is None:
            stats.skipped += 1
            continue
        stats.reviews += 1
        prefs.append(StylePreference(
            ex.style, ex.original_style, z, SOURCE_WEIGHTS["ai_review"], "ai_review",  # type: ignore[arg-type]
            window_key(ex.file_a, ex.file_b, ex.cue_out_a, ex.cue_in_b, ex.beats),
        ))
    return prefs, stats


# --- Serviço usado pelo app (thread-safe) ---


@dataclass
class _LearnerState:
    model: StylePreferenceModel = field(default_factory=StylePreferenceModel.empty)
    stats: PreferenceStats = field(default_factory=PreferenceStats)
    preferences: list[StylePreference] = field(default_factory=list)
    fitted: bool = False
    fitted_at: float | None = None


class StyleLearner:
    """Guarda as fontes, refaz o ajuste quando chega um sinal novo e entrega o modelo atual ao planner e ao A/B.

    Tem lock próprio. O ajuste lê análises (e pode levar alguns segundos na primeira vez, com registros antigos
    sem traços gravados), então nunca deve rodar com o lock do estado do estúdio preso.
    """

    STATE_FILE = "style_model.json"
    EDITS_FILE = "style_edits.jsonl"

    def __init__(self, training_dir: Path) -> None:
        self.training_dir = Path(training_dir)
        self.listening_path = self.training_dir / "listening_tests.jsonl"
        self.reviews_path = self.training_dir / "reviewed_transitions.jsonl"
        self.edits_path = self.training_dir / self.EDITS_FILE
        self.state_path = self.training_dir / self.STATE_FILE
        self._refit_lock = threading.Lock()
        self._lock = threading.Lock()
        self._feature_cache: dict[str, np.ndarray] = {}
        self._state = _LearnerState()
        self._skip: dict[str, int] = {"listening": 0, "reviews": 0, "edits": 0}
        self._reset_at: float | None = None
        self._load_state()

    # -- persistência --

    def _source_counts(self) -> dict[str, int]:
        return {
            "listening": count_lines(self.listening_path),
            "reviews": count_lines(self.reviews_path),
            "edits": count_lines(self.edits_path),
        }

    def _load_state(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        skip = raw.get("reset_offsets")
        if isinstance(skip, dict):
            self._skip = {k: max(0, int(skip.get(k, 0) or 0)) for k in ("listening", "reviews", "edits")}
        self._reset_at = _opt_float(raw.get("reset_at"))
        # O modelo salvo só vale se as fontes e o vocabulário não mudaram desde o ajuste; senão o próximo uso refaz
        saved_model = raw.get("model")
        if (
            isinstance(saved_model, dict)
            and raw.get("source_counts") == self._source_counts()
            and list(saved_model.get("styles") or []) == list(_STYLES)
            and saved_model.get("features_version") == FEATURES_VERSION
        ):
            model = StylePreferenceModel.from_dict(saved_model)
            stats_raw = raw.get("stats") if isinstance(raw.get("stats"), dict) else {}
            stats = PreferenceStats(**{k: int(stats_raw.get(k, 0)) for k in PreferenceStats().to_dict()})
            self._state = _LearnerState(model=model, stats=stats, fitted=True,
                                        fitted_at=_opt_float(raw.get("fitted_at")))

    def _save_state(self, counts: dict[str, int]) -> None:
        with self._lock:
            payload = {
                "v": 1,
                "reset_offsets": dict(self._skip),
                "reset_at": self._reset_at,
                "fitted_at": self._state.fitted_at,
                "source_counts": counts,
                "stats": self._state.stats.to_dict(),
                "model": self._state.model.to_dict(),
            }
        try:
            self.training_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(f".{self.state_path.name}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)
        except OSError:
            pass  # o ajuste continua valendo na memória; o arquivo é só um atalho para a próxima abertura

    # -- uso --

    def model(self) -> StylePreferenceModel:
        with self._lock:
            return self._state.model

    def ensure_fitted(self, analyses: Iterable[TrackAnalysis] = ()) -> StylePreferenceModel:
        with self._lock:
            if self._state.fitted:
                return self._state.model
        return self.refit(analyses)

    def refit(self, analyses: Iterable[TrackAnalysis] = ()) -> StylePreferenceModel:
        """Relê as fontes e refaz o ajuste (rápido: os traços de registros antigos ficam em cache)."""
        with self._refit_lock:
            counts = self._source_counts()
            with self._lock:
                skip = dict(self._skip)
            prefs, stats = collect_preferences(
                listening_path=self.listening_path, reviews_path=self.reviews_path, edits_path=self.edits_path,
                analyses=analyses, skip_lines=skip, feature_cache=self._feature_cache,
            )
            model = fit_style_model(prefs)
            with self._lock:
                self._state = _LearnerState(model=model, stats=stats, preferences=prefs, fitted=True,
                                            fitted_at=time.time())
            self._save_state(counts)
            return model

    def reset(self) -> None:
        """Recomeça do zero sem apagar nada: as linhas já gravadas passam a ser ignoradas."""
        with self._refit_lock:
            counts = self._source_counts()
            with self._lock:
                self._skip = dict(counts)
                self._reset_at = time.time()
                self._state = _LearnerState(fitted=True, fitted_at=time.time())
            self._save_state(counts)

    def record_edit(self, record: Mapping[str, Any]) -> None:
        """Acrescenta uma troca de estilo feita à mão (já confirmada pela exportação) às fontes."""
        self.training_dir.mkdir(parents=True, exist_ok=True)
        with self.edits_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"v": 1, **dict(record)}, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        """O que o modelo aprendeu até agora, para a tela (sem detalhes técnicos)."""
        with self._lock:
            st = self._state
            prefs = list(st.preferences)
            out: dict[str, Any] = {
                "fitted": st.fitted,
                "preferences": st.model.n_preferences,
                **st.stats.to_dict(),
                "reset_at": self._reset_at,
                "fitted_at": st.fitted_at,
            }
        # Últimas comparações aprendidas (mais recentes primeiro), para "o que ele aprendeu"
        recent: list[dict[str, str]] = []
        for p in reversed(prefs):
            item = {"winner": p.winner, "loser": p.loser, "source": p.source}
            if item not in recent:
                recent.append(item)
            if len(recent) >= 5:
                break
        out["recent"] = recent
        return out

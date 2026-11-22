"""Transições revisadas pela IA e confirmadas pela auditoria, guardadas para treinar a `TransitionPolicyNet`.

Cada linha do arquivo `.jsonl` é uma transição do mix final de uma revisão em que a nota não caiu.
O rótulo é o estilo que ficou no plano depois da revisão. O arquivo guarda só referências (caminhos,
cues, duração, BPM, compatibilidade harmônica): o contexto espectral é montado de novo na hora do
treino, a partir da análise das duas faixas, sempre com os cues e a duração FINAIS da revisão.

Cada linha registra também quais problemas da auditoria estavam abertos na transição quando a IA trocou
o estilo, e se algum deles é uma bandeira cujo protocolo no prompt do revisor manda exatamente o estilo
escolhido (ex.: `BASS_CLASH_*` → `bass_swap`). Essas trocas "forçadas por bandeira" ensinam as regras do
prompt e da auditoria, não o gosto de DJs; o treino as separa das trocas "livres" (`label_origin`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle
from ..io import load_analysis

# v2: `audit_flags`, `style_flag` e `flags_recorded` (linhas v1 continuam válidas, com origem desconhecida)
DATASET_VERSION = 2

LabelOrigin = Literal["unchanged", "forced", "free", "unknown"]


def _norm(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def pair_group_key(file_a: str, file_b: str) -> str:
    """Par de músicas sem ordem (A→B e B→A contam juntos): unidade das separações treino/validação."""
    a, b = sorted((_norm(file_a), _norm(file_b)))
    return f"{a}|{b}"


@dataclass(frozen=True)
class ReviewedTransition:
    """Uma transição aprovada pela revisão: o par de faixas, a janela final e o estilo escolhido."""

    file_a: str
    file_b: str
    cue_out_a: int
    cue_in_b: int
    beats: int
    bpm_a: float
    bpm_b: float
    camelot_score: float
    style: TransitionStyle
    original_style: str | None = None  # estilo antes da revisão (None = par criado ao reordenar)
    original_from_model: bool = False  # o estilo original veio da TransitionPolicyNet (não da regra fixa)
    analysis_a: str | None = None
    analysis_b: str | None = None
    use_stems: bool = False
    stem_mode: str = "none"
    tempo_ramp: str = "constant"
    score_before: float | None = None  # nota da transição antes da revisão
    score_after: float = 0.0
    review_score_before: float = 0.0  # nota do mix inteiro antes/depois
    review_score_after: float = 0.0
    model_id: str = ""
    created_at: str = ""
    # Problemas da auditoria abertos na transição no momento em que a IA trocou o estilo
    audit_flags: tuple[str, ...] = ()
    # Bandeira entre `audit_flags` cujo protocolo do prompt manda o estilo final (None = troca livre)
    style_flag: str | None = None
    # False nas linhas gravadas antes de o registro das bandeiras existir (origem desconhecida)
    flags_recorded: bool = False

    @property
    def style_changed(self) -> bool:
        return self.original_style is not None and self.original_style != self.style

    @property
    def label_origin(self) -> LabelOrigin:
        """De onde vem o rótulo: estilo mantido, troca forçada por bandeira, troca livre ou desconhecida."""
        if not self.style_changed:
            return "unchanged"
        if self.style_flag:
            return "forced"
        return "free" if self.flags_recorded else "unknown"

    @property
    def pair_key(self) -> str:
        """Par de músicas sem ordem (A→B e B→A contam juntos): unidade da separação treino/validação."""
        return pair_group_key(self.file_a, self.file_b)

    @property
    def key(self) -> str:
        """Identifica a janela (par + cues + duração). A revisão mais recente da mesma janela prevalece."""
        return f"{self.file_a}|{self.file_b}|{self.cue_out_a}|{self.cue_in_b}|{self.beats}"

    def to_json(self) -> str:
        return json.dumps({"v": DATASET_VERSION, **asdict(self)}, ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: dict) -> ReviewedTransition:
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in raw.items() if k in known}
        if "audit_flags" in data:
            data["audit_flags"] = tuple(str(c) for c in (data["audit_flags"] or ()))
        ex = cls(**data)
        if ex.style not in TRANSITION_STYLES:
            raise ValueError(f"estilo desconhecido: {ex.style!r}")
        if ex.beats < 4:
            raise ValueError(f"transição curta demais: {ex.beats} batidas")
        return ex


def append_reviewed_transitions(path: str | Path, examples: Iterable[ReviewedTransition]) -> int:
    """Acrescenta exemplos ao arquivo `.jsonl` (cria a pasta se preciso). Devolve quantos foram gravados."""
    items = list(examples)
    if not items:
        return 0
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as fh:
        for ex in items:
            fh.write(ex.to_json() + "\n")
    return len(items)


def load_reviewed_transitions(path: str | Path) -> list[ReviewedTransition]:
    """Lê o arquivo `.jsonl`. Ignora linhas inválidas e mantém só a revisão mais recente de cada janela."""
    src = Path(path)
    if not src.exists():
        return []
    latest: dict[str, ReviewedTransition] = {}
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ex = ReviewedTransition.from_dict(json.loads(line))
        except (ValueError, TypeError):
            continue
        latest.pop(ex.key, None)
        latest[ex.key] = ex
    return list(latest.values())


def pair_with_analyses(
    examples: Sequence[ReviewedTransition],
    analyses: Iterable[TrackAnalysis],
    *,
    load_missing: bool = True,
) -> tuple[list[tuple[ReviewedTransition, TrackAnalysis, TrackAnalysis]], int]:
    """Junta cada exemplo às análises das suas duas faixas.

    Procura primeiro entre `analyses` (pelo caminho do áudio) e, com `load_missing`, no `.analysis.json`
    guardado no exemplo. Descarta exemplos sem análise ou cuja janela não cabe nas faixas.
    Devolve `(pares, descartados)`.
    """
    by_file: dict[str, TrackAnalysis] = {_norm(a.file): a for a in analyses}
    loaded: dict[str, TrackAnalysis | None] = {}

    def _find(audio: str, analysis_path: str | None) -> TrackAnalysis | None:
        hit = by_file.get(_norm(audio))
        if hit is not None or not load_missing or not analysis_path:
            return hit
        key = _norm(analysis_path)
        if key not in loaded:
            try:
                loaded[key] = load_analysis(key) if Path(key).exists() else None
            except Exception:
                loaded[key] = None
        return loaded[key]

    out: list[tuple[ReviewedTransition, TrackAnalysis, TrackAnalysis]] = []
    skipped = 0
    for ex in examples:
        ana_a = _find(ex.file_a, ex.analysis_a)
        ana_b = _find(ex.file_b, ex.analysis_b)
        fits = (
            ana_a is not None
            and ana_b is not None
            and ex.cue_out_a - ex.beats >= 0
            and ex.cue_out_a <= len(ana_a.profile)
            and ex.cue_in_b >= 0
            and ex.cue_in_b + ex.beats <= len(ana_b.profile)
        )
        if fits:
            out.append((ex, ana_a, ana_b))  # type: ignore[arg-type]
        else:
            skipped += 1
    return out, skipped

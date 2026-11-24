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

from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle, harmonic_compatibility
from ..io import find_sidecar_analysis, load_analysis

# v2: `audit_flags`, `style_flag` e `flags_recorded` (linhas v1 continuam válidas, com origem desconhecida)
# v3: `source` ("review" = revisão por IA; "llm_compose" = mix composto pela IA, comparado com o estilo que o
# AutoMix escolheria na mesma janela). Linhas v1/v2 são revisões.
DATASET_VERSION = 3

LabelOrigin = Literal["unchanged", "forced", "free", "unknown"]
ListeningWinner = Literal["rule", "net", "tie", "neither"]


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
    # "review": a IA revisou um mix (`original_style` = estilo antes da revisão). "llm_compose": a IA compôs o
    # mix (`original_style` = o que o AutoMix escolheria nesta janela: regra + modelo embutido).
    source: str = "review"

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


# --- Feedback de testes de escuta às cegas (A/B, incluindo "neither" / "Nenhuma") ---


@dataclass(frozen=True)
class ListeningFeedback:
    """Um voto do teste A/B de escuta (positivo, empate ou rejeição dupla `neither`)."""

    file_a: str
    file_b: str
    cue_out_a: int
    cue_in_b: int
    beats: int
    rule_style: TransitionStyle
    net_style: TransitionStyle
    winner: ListeningWinner
    rejected_styles: tuple[TransitionStyle, ...] = ()
    preferred_style: TransitionStyle | None = None
    bpm_a: float | None = None
    bpm_b: float | None = None
    camelot_score: float | None = None
    analysis_a: str | None = None
    analysis_b: str | None = None
    test_id: str = ""
    model_path: str = ""
    created_at: float | str = ""
    voted_at: float | str = ""

    @property
    def positive_style(self) -> TransitionStyle | None:
        """Estilo escolhido pelo usuário (vitória A/B ou `preferred_style` após rejeitar ambos)."""
        if self.preferred_style is not None:
            return self.preferred_style
        if self.winner == "rule":
            return self.rule_style
        if self.winner == "net":
            return self.net_style
        return None

    @property
    def pair_key(self) -> str:
        """Par de músicas sem ordem (`pair_group_key`): unidade das separações treino/validação."""
        return pair_group_key(self.file_a, self.file_b)

    @property
    def key(self) -> str:
        """Identifica a janela (par normalizado + cues + duração) para agregação de votos."""
        return f"{_norm(self.file_a)}|{_norm(self.file_b)}|{self.cue_out_a}|{self.cue_in_b}|{self.beats}"

    @classmethod
    def from_dict(cls, raw: dict) -> ListeningFeedback:
        winner = str(raw.get("winner") or "")
        if winner not in ("rule", "net", "tie", "neither"):
            raise ValueError(f"vencedor desconhecido: {winner!r}")
        rule_style = str(raw.get("rule_style") or "")
        net_style = str(raw.get("net_style") or "")
        if rule_style not in TRANSITION_STYLES:
            raise ValueError(f"estilo de regra desconhecido: {rule_style!r}")
        if net_style not in TRANSITION_STYLES:
            raise ValueError(f"estilo do modelo desconhecido: {net_style!r}")
        file_a = str(raw.get("file_a") or "")
        file_b = str(raw.get("file_b") or "")
        if not file_a or not file_b:
            raise ValueError("file_a e file_b são obrigatórios")
        cue_out_a = int(raw["cue_out_a"])
        cue_in_b = int(raw["cue_in_b"])
        beats = int(raw["beats"])
        if beats < 4:
            raise ValueError(f"transição curta demais: {beats} batidas")

        raw_pref = raw.get("preferred_style")
        preferred_style: TransitionStyle | None = None
        if raw_pref is not None and str(raw_pref).strip():
            pref_s = str(raw_pref).strip()
            if pref_s not in TRANSITION_STYLES:
                raise ValueError(f"preferred_style desconhecido: {pref_s!r}")
            preferred_style = pref_s  # type: ignore[assignment]

        raw_rej = raw.get("rejected_styles")
        if isinstance(raw_rej, (list, tuple)):
            rej_list: list[TransitionStyle] = [
                s for s in dict.fromkeys(str(x) for x in raw_rej) if s in TRANSITION_STYLES  # type: ignore[misc]
            ]
        elif winner == "neither":
            rej_list = list(dict.fromkeys((rule_style, net_style)))  # type: ignore[arg-type]
        elif winner == "rule":
            rej_list = [net_style] if net_style != rule_style else []  # type: ignore[list-item]
        elif winner == "net":
            rej_list = [rule_style] if rule_style != net_style else []  # type: ignore[list-item]
        else:
            rej_list = []

        def _opt_float(val: object) -> float | None:
            if val is None or val == "":
                return None
            return float(val)  # type: ignore[arg-type]

        def _opt_str(val: object) -> str | None:
            if val is None:
                return None
            s = str(val).strip()
            return s if s else None

        return cls(
            file_a=file_a,
            file_b=file_b,
            cue_out_a=cue_out_a,
            cue_in_b=cue_in_b,
            beats=beats,
            rule_style=rule_style,  # type: ignore[arg-type]
            net_style=net_style,  # type: ignore[arg-type]
            winner=winner,  # type: ignore[arg-type]
            rejected_styles=tuple(rej_list),
            preferred_style=preferred_style,
            bpm_a=_opt_float(raw.get("bpm_a")),
            bpm_b=_opt_float(raw.get("bpm_b")),
            camelot_score=_opt_float(raw.get("camelot_score")),
            analysis_a=_opt_str(raw.get("analysis_a")),
            analysis_b=_opt_str(raw.get("analysis_b")),
            test_id=str(raw.get("test_id") or ""),
            model_path=str(raw.get("model_path") or ""),
            created_at=raw.get("created_at") if raw.get("created_at") is not None else "",
            voted_at=raw.get("voted_at") if raw.get("voted_at") is not None else "",
        )


def load_listening_feedback(path: str | Path) -> list[ListeningFeedback]:
    """Lê `listening_tests.jsonl` em ordem cronológica (compatível com linhas v1 sem campos extras)."""
    src = Path(path)
    if not src.exists():
        return []
    items: list[ListeningFeedback] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict):
                continue
            items.append(ListeningFeedback.from_dict(raw))
        except (ValueError, TypeError, KeyError):
            continue
    return items


def _aggregate_feedback_by_window(feedback: Sequence[ListeningFeedback]) -> list[ListeningFeedback]:
    """Agrega votos na mesma janela: une `rejected_styles` e mantém o positivo explícito mais recente."""
    buckets: dict[str, list[ListeningFeedback]] = {}
    for fb in feedback:
        buckets.setdefault(fb.key, []).append(fb)

    aggregated: list[ListeningFeedback] = []
    for group in buckets.values():
        latest = group[-1]
        rejected: list[TransitionStyle] = []
        latest_pos_fb: ListeningFeedback | None = None
        for item in group:
            for s in item.rejected_styles:
                if s not in rejected:
                    rejected.append(s)
            if item.positive_style is not None:
                latest_pos_fb = item
            elif latest_pos_fb is not None and latest_pos_fb.positive_style in item.rejected_styles:
                # Voto posterior rejeitou explicitamente o estilo antes aprovado sem escolher substituto
                latest_pos_fb = None

        pos_style = latest_pos_fb.positive_style if latest_pos_fb is not None else None
        if pos_style is not None:
            rejected = [s for s in rejected if s != pos_style]

        # Janela só com empates ("tie"): sem sinal direcional positivo nem negativo
        if pos_style is None and not rejected:
            continue

        # Preserva metadados mais ricos disponíveis no grupo (ex.: bpm/camelot/analysis de votos mais novos)
        def _last_non_none(attr: str, items: Sequence[ListeningFeedback] = group):
            for it in reversed(items):
                val = getattr(it, attr)
                if val is not None:
                    return val
            return None

        ref = latest_pos_fb if latest_pos_fb is not None else latest
        winner: ListeningWinner = ref.winner if pos_style is not None else "neither"
        aggregated.append(
            ListeningFeedback(
                file_a=latest.file_a,
                file_b=latest.file_b,
                cue_out_a=latest.cue_out_a,
                cue_in_b=latest.cue_in_b,
                beats=latest.beats,
                rule_style=ref.rule_style,
                net_style=ref.net_style,
                winner=winner,
                rejected_styles=tuple(rejected),
                preferred_style=pos_style if (winner == "neither" or ref.preferred_style is not None) else None,
                bpm_a=_last_non_none("bpm_a"),
                bpm_b=_last_non_none("bpm_b"),
                camelot_score=_last_non_none("camelot_score"),
                analysis_a=_last_non_none("analysis_a"),
                analysis_b=_last_non_none("analysis_b"),
                test_id=latest.test_id,
                model_path=latest.model_path,
                created_at=latest.created_at,
                voted_at=latest.voted_at,
            )
        )
    return aggregated


def pair_feedback_with_analyses(
    feedback: Sequence[ListeningFeedback],
    analyses: Iterable[TrackAnalysis],
    *,
    load_missing: bool = True,
) -> tuple[list[tuple[ListeningFeedback, TrackAnalysis, TrackAnalysis]], int]:
    """Agrega votos A/B por janela de transição e pareia com as análises das duas faixas.

    Linhas antigas (v1) sem `bpm_a`/`bpm_b`/`camelot_score`/`analysis_a`/`analysis_b` resolvem pelo
    caminho do áudio (biblioteca ativa ou sidecar `.analysis.json`) e completam BPM e Camelot a partir
    das análises pareadas. Devolve `(pares_agregados, descartados)`.
    """
    aggregated = _aggregate_feedback_by_window(feedback)
    by_file: dict[str, TrackAnalysis] = {_norm(a.file): a for a in analyses}
    loaded_json: dict[str, TrackAnalysis | None] = {}
    loaded_sidecar: dict[str, TrackAnalysis | None] = {}

    def _find(audio: str, analysis_path: str | None) -> TrackAnalysis | None:
        norm_audio = _norm(audio)
        hit = by_file.get(norm_audio)
        if hit is not None or not load_missing:
            return hit
        if analysis_path:
            key = _norm(analysis_path)
            if key not in loaded_json:
                try:
                    loaded_json[key] = load_analysis(key) if Path(key).exists() else None
                except Exception:
                    loaded_json[key] = None
            if loaded_json[key] is not None:
                return loaded_json[key]
        if norm_audio not in loaded_sidecar:
            try:
                p = Path(norm_audio)
                sidecar = find_sidecar_analysis(p) if p.exists() else None
                loaded_sidecar[norm_audio] = sidecar[0] if sidecar is not None else None
            except Exception:
                loaded_sidecar[norm_audio] = None
        return loaded_sidecar[norm_audio]

    out: list[tuple[ListeningFeedback, TrackAnalysis, TrackAnalysis]] = []
    skipped = 0
    for fb in aggregated:
        ana_a = _find(fb.file_a, fb.analysis_a)
        ana_b = _find(fb.file_b, fb.analysis_b)
        fits = (
            ana_a is not None
            and ana_b is not None
            and fb.cue_out_a - fb.beats >= 0
            and fb.cue_out_a <= len(ana_a.profile)
            and fb.cue_in_b >= 0
            and fb.cue_in_b + fb.beats <= len(ana_b.profile)
        )
        if not fits:
            skipped += 1
            continue
        assert ana_a is not None and ana_b is not None
        bpm_a = fb.bpm_a if fb.bpm_a is not None else float(ana_a.bpm)
        bpm_b = fb.bpm_b if fb.bpm_b is not None else float(ana_b.bpm)
        camelot = (
            fb.camelot_score
            if fb.camelot_score is not None
            else float(harmonic_compatibility(ana_a.key, ana_b.key, allow_pitch_shift=False).score)
        )
        resolved = ListeningFeedback(
            file_a=fb.file_a,
            file_b=fb.file_b,
            cue_out_a=fb.cue_out_a,
            cue_in_b=fb.cue_in_b,
            beats=fb.beats,
            rule_style=fb.rule_style,
            net_style=fb.net_style,
            winner=fb.winner,
            rejected_styles=fb.rejected_styles,
            preferred_style=fb.preferred_style,
            bpm_a=bpm_a,
            bpm_b=bpm_b,
            camelot_score=camelot,
            analysis_a=fb.analysis_a,
            analysis_b=fb.analysis_b,
            test_id=fb.test_id,
            model_path=fb.model_path,
            created_at=fb.created_at,
            voted_at=fb.voted_at,
        )
        out.append((resolved, ana_a, ana_b))
    return out, skipped

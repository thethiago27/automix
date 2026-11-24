"""Decisões tomadas fora do motor (ex.: pela IA) que o `AutoMixPlanner` executa no lugar das próprias.

Puro, sem I/O. O planner continua fazendo tudo o que vem depois dessas decisões: pitch, loops, stems,
FX do estilo, curvas DDSP, rampa de andamento, cortes e FX solo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..domain import TransitionStyle


@dataclass(frozen=True)
class TransitionChoice:
    """Janela e estilo de UMA transição: onde A sai, onde B entra, quantas batidas e como."""

    cue_out_a: int
    cue_in_b: int
    beats: int
    style: TransitionStyle
    # Voz de A sobre o instrumental de B (`stem_vocal_bridge` + `vocal_mashup_a`), se a janela permitir
    mashup: bool = False


@dataclass(frozen=True)
class PlanDirectives:
    """O que o planner deve seguir em vez de decidir sozinho.

    - `order`: arquivos (`TrackAnalysis.file`) na ordem do set; `None` = o sequenciador escolhe.
    - `choices`: índice da transição → escolha; índices ausentes ficam com o motor.
    - `first_cue_in`: batida em que a primeira faixa entra; `None` = a do motor.
    - `origin`: quem decidiu (`"llm"` marca as métricas e as notas do plano); `None` = sem marca.
    """

    order: list[str] | None = None
    choices: dict[int, TransitionChoice] = field(default_factory=dict)
    first_cue_in: int | None = None
    origin: str | None = None


class PlanDirectiveError(ValueError):
    """Uma escolha não cabe na faixa (ou na cadeia de transições): índice da transição e o motivo."""

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"transição #{index + 1}: {message}")
        self.index = index
        self.message = message

"""Cancelamento cooperativo de tarefas longas (DDSP, planejamento, revisão por IA, treino, render).

Python não interrompe threads: "threads cannot be destroyed, stopped, suspended, resumed, or
interrupted" (docs de `threading`). Por isso cada tarefa recebe uma função `should_cancel()` e a
confere nos pontos de checagem (entre passos de DDSP, entre turnos do LLM, entre épocas) e,
obrigatoriamente, antes de aplicar o resultado. Quando ela responde `True`, o código levanta
`OperationCancelled` e a tarefa termina sem gravar nada.
"""

from __future__ import annotations

from collections.abc import Callable

CancelCheck = Callable[[], bool]


class OperationCancelled(Exception):
    """A tarefa foi cancelada a pedido do usuário antes de terminar."""


def raise_if_cancelled(should_cancel: CancelCheck | None) -> None:
    """Ponto de checagem: levanta `OperationCancelled` se o cancelamento foi pedido."""
    if should_cancel is not None and should_cancel():
        raise OperationCancelled()

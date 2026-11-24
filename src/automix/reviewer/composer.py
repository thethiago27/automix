"""Compositor por IA: o LLM monta o mix do zero (modo "Criar com IA") e o motor executa.

1. O LLM vê a biblioteca (apelidos `m1`..`mN`) e os melhores vizinhos de cada música. Não vê a ordem nem o
   plano que o motor faria.
2. Pede as janelas possíveis de cada par (`list_transition_options`): pontos alinhados ao compasso calculados
   pelo motor, com o estilo que o AutoMix escolheria em cada uma (regra + o que aprendeu com o usuário).
3. Envia a ordem e uma escolha por transição (`submit_mix`). O motor confere em rascunho, pelo mesmo laço da
   montagem, e devolve o que não cabe com as opções viáveis mais próximas.
4. Fecha com um resumo (`finalize_composition`). O motor monta o mix de verdade: pitch, loops, stems, FX do
   estilo, curvas DDSP, rampas, cortes e FX solo.

Depois disso o revisor (`agent.py`) faz o ajuste final do mix, como numa revisão comum.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from collections.abc import Callable
from typing import Any

import ai
import pydantic

from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle
from ..planner.auto import PlanOptions, _demucs_available
from . import agent as _agent
from .compose_session import ComposeFailed, ComposeSession
from .models import ComposeOptions, ComposeResult
from .storage import make_review_id, serialize_ai_messages

ProgressCallback = Callable[[str], None]


class TransitionPickArg(pydantic.BaseModel):
    """Uma escolha de transição no `submit_mix`."""

    option_id: str = pydantic.Field(description="ID de uma opção de list_transition_options para este par")
    style: TransitionStyle = pydantic.Field(description="Estilo da virada (fora dos not_allowed da opção)")
    mashup: bool = pydantic.Field(
        default=False, description="True só se a opção tiver mashup_possible: voz de A sobre o instrumental de B",
    )
    reason: str = pydantic.Field(default="", description="Motivo musical curto da escolha")


_COMPOSER_SYSTEM_PROMPT = f"""Você é o DJ residente do AutoMix Studio montando um set do zero.
Você decide a ORDEM das músicas e, em cada transição, ONDE a música atual sai, ONDE a próxima entra, QUANTAS
batidas dura a virada e o ESTILO dela. O motor do AutoMix executa as suas decisões: beatmatching, ajuste de tom,
curvas DDSP de volume/EQ/filtro, efeitos do estilo, loops, stems, volume final e render. Depois que você terminar,
um revisor ajusta efeitos e stems olhando a auditoria do mix montado.

### Regras (obrigatório)
- Use TODAS as músicas da biblioteca, cada uma uma única vez.
- Escolha janelas SOMENTE entre as opções devolvidas por `list_transition_options` (pelo ID). Você não inventa
  batidas: os pontos já vêm alinhados ao compasso pelo motor.
- A transição k liga `ordem[k]` → `ordem[k+1]`: a opção dela precisa ser desse par, nessa direção.
- Cadeia: a música só pode sair depois de entrar e de terminar a transição anterior. Cada opção traz
  `b_free_from_beat` (a batida em que a próxima música fica livre depois dela) e `a_free_by_beat` (a opção só cabe
  se a música que sai estiver livre até essa batida). Regra: a opção da transição k+1 precisa ter
  `a_free_by_beat` >= `b_free_from_beat` da opção escolhida na transição k. A primeira música fica livre na batida
  em que entra: no começo (batida 0) ou em `first_track_start_beat`, se você escolher um dos `entry_points` dela.
- Estilo: qualquer um de {", ".join(TRANSITION_STYLES)}, menos os de `not_allowed` da opção. `mashup=true` (só
  com `mashup_possible: true`) põe a voz da música que sai sobre o instrumental da próxima (estilo final
  `stem_vocal_bridge`).
- `automix_style` é o estilo que o AutoMix escolheria naquela janela, já com o que ele aprendeu do gosto do usuário.
  É uma referência: discorde quando houver motivo musical.

### Critérios musicais
- Siga o arco de energia pedido (energia alvo por posição) e o pedido do usuário, se houver.
- Prefira vizinhos com Camelot compatível e BPM próximo. Salto grande de BPM (> 6-8%) ou tom incompatível pede
  virada curta de impacto (`echo_out`, `vinyl_brake_cut`, `backspin_cut`, `drop_swap`, `riser_drop_swap`,
  `filter_sweep`).
- Evite duas vozes juntas (`vocal_overlap` alto): prefira janelas instrumentais ou estilos que resolvem
  (`loop_out_blend`, `stem_vocal_bridge`, `echo_out`).
- Blends longos (`bass_swap`, `eq_blend`, `filter_sweep`, `loop_out_blend`) pedem harmonia compatível.
- `drop_outro_x_buildup_drop` e `drop_x_drop` entregam o drop da próxima no ponto de troca; `outro_x_intro` é a mais
  suave. Depois de entregar um drop, deixe a música tocar pelo menos 32 batidas antes de sair dela.
- Varie os estilos ao longo do set e respeite `mix_mode` e `creativity`.

### Protocolo (economize turnos)
1. Leia a biblioteca e os vizinhos. Se precisar, chame `inspect_track` (várias no mesmo turno).
2. Escolha uma ordem e chame `list_transition_options` para TODOS os pares vizinhos dela no MESMO turno.
3. Chame `submit_mix` com a ordem e uma escolha por transição. Se vierem erros, corrija só as transições
   apontadas (as opções viáveis mais próximas já vêm no erro) e envie de novo.
4. Com o envio aceito (`ok: true`), chame `finalize_composition` com um resumo curto da intenção do set e destaques.
"""


def _json_lines(rows: list[dict[str, Any]]) -> str:
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]"


def _build_compose_prompt(session: ComposeSession, options: ComposeOptions) -> str:
    opt = session.plan_options
    beats = (
        f"fixa em {opt.transition_beats} batidas (as opções já vêm nessa duração)"
        if opt.transition_beats
        else "Auto (o motor sugere uma por par em `suggested_beats`; as opções trazem outras durações também)"
    )
    lines = [
        f"Idioma do resumo final: {options.language}.",
        (
            f"Set: {len(session.aliases)} músicas. energy_arc={opt.energy_arc} (energia alvo por posição: "
            f"{session.target_energy()}), mix_mode={opt.mix_mode}, creativity={opt.creativity}."
        ),
        f"Duração das transições: {beats}.",
        (
            "Recursos: ajuste de tom "
            + ("automático de até ±1 semitom" if opt.allow_pitch_shift else "desligado")
            + "; separação de voz/bateria (stems) "
            + ("disponível" if session.stems_available else "indisponível")
            + "; loops "
            + ("permitidos" if opt.allow_loops else "desligados")
            + "; mashup "
            + ("possível onde a opção indicar" if _demucs_available() else "indisponível (sem separação neural)")
            + "."
        ),
        f"Orçamento: até {options.max_turns} turnos. Peça as opções de todos os pares de uma vez.",
    ]
    if options.user_instructions and options.user_instructions.strip():
        lines.append(f"\nPedido do usuário (PRIORIDADE ALTA):\n{options.user_instructions.strip()}")
    lines.extend([
        "\nBiblioteca (energia e voz de 0 a 1; drops e seções em minutos:segundos):",
        _json_lines(session.library()),
        "\nMelhores próximas músicas de cada uma (score de 0 a 1 combina BPM, harmonia, timbre e energia):",
        json.dumps(session.neighbors(), ensure_ascii=False),
        "\nMonte o set seguindo o protocolo e termine com `finalize_composition`.",
    ])
    return "\n".join(lines)


def _build_compose_tools(session: ComposeSession) -> list[ai.AgentTool]:
    """Ferramentas `@ai.tool` ligadas à `ComposeSession` ativa."""

    @ai.tool
    async def inspect_track(track: str) -> dict[str, Any]:
        """Estrutura de uma música: seções, drops, risers, destaques, pontos de entrada/saída, loops e blocos de
        8 compassos com energia, voz e percussão."""
        try:
            return session.inspect_track(track)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    @ai.tool
    async def list_transition_options(from_track: str, to_track: str) -> dict[str, Any]:
        """Janelas possíveis da transição from_track → to_track (IDs para o submit_mix), com medidas e estilos."""
        try:
            return session.list_transition_options(from_track, to_track)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    @ai.tool
    async def submit_mix(
        order: list[str],
        transitions: list[TransitionPickArg],
        first_track_start_beat: int | None = None,
    ) -> dict[str, Any]:
        """Envia a ordem (todas as músicas) e uma escolha por transição; devolve erros por índice ou a prévia."""
        return session.submit(order, [t.model_dump() for t in transitions], first_track_start_beat)

    @ai.tool
    async def finalize_composition(summary: str, highlights: list[str] | None = None) -> dict[str, Any]:
        """Encerra a composição com um resumo curto da intenção do set e os destaques."""
        return session.finalize(summary, highlights)

    return [inspect_track, list_transition_options, submit_mix, finalize_composition]


def _last_assistant_text(messages: list[ai.messages.Message]) -> str:
    return next((m.text for m in reversed(messages) if m.role == "assistant" and m.text.strip()), "")


async def compose_mix_plan_async(
    analyses: list[TrackAnalysis],
    *,
    options: ComposeOptions | None = None,
    plan_options: PlanOptions | None = None,
    model: ai.Model | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    analysis_paths: dict[str, str] | None = None,
) -> ComposeResult:
    """Deixa o LLM compor o mix e monta o resultado com o motor.

    Levanta `ComposeFailed` se o LLM não enviar uma ordem válida (nada é montado) e `OperationCancelled` se a
    tarefa for cancelada. Um envio com erros, ou turnos esgotados, monta mesmo assim: o motor decide as transições
    que a IA não deixou prontas, e o plano diz quais foram.
    """
    opt = options or ComposeOptions()
    popt = plan_options or PlanOptions()
    created_at = time.time()
    compose_id = make_review_id(created_at)
    started = time.monotonic()
    logs: list[str] = []

    def _log(msg: str) -> None:
        logs.append(msg)
        if progress is not None:
            progress(msg)

    _log(f"Preparando a biblioteca de {len(analyses)} músicas para a IA...")
    session = ComposeSession(analyses, popt, should_cancel=should_cancel, analysis_paths=analysis_paths)

    # Pelo atributo do módulo: o mesmo monkeypatch de `agent.resolve_gateway_model` vale na composição e na revisão
    resolved_model = model or _agent.resolve_gateway_model(
        opt.model_id, api_key=opt.api_key, studio_root=opt.studio_root,
    )
    model_id = resolved_model.id
    if model is None and not resolved_model.provider.is_configured():
        raise RuntimeError(
            "Vercel AI Gateway não configurado: defina a variável de ambiente AI_GATEWAY_API_KEY "
            "(ou informe a chave na interface) para criar o mix com IA."
        )

    raise_if_cancelled(should_cancel)
    messages = [
        ai.system_message(_COMPOSER_SYSTEM_PROMPT),
        ai.user_message(_build_compose_prompt(session, opt)),
    ]
    agent = _agent._MixReviewerAgent(
        tools=_build_compose_tools(session),
        max_turns=opt.max_turns,
        should_stop=lambda: session.finalized is not None or bool(should_cancel and should_cancel()),
        turn_timeout=opt.turn_timeout,
    )
    _log(f"Iniciando composição com {model_id} via Vercel AI Gateway...")

    final_messages: list[ai.messages.Message] = []
    async with agent.run(resolved_model, messages) as stream:
        async for event in stream:
            if isinstance(event, ai.events.ToolEnd):
                _log(f"  → LLM chamou ferramenta: {event.tool_call.tool_name}")
            elif isinstance(event, ai.events.ToolCallResult):
                for part in event.results:
                    if part.is_error:
                        _log(f"  ! Ferramenta {part.tool_name} retornou erro")
                    elif part.tool_name == "submit_mix" and isinstance(part.result, dict):
                        if part.result.get("ok"):
                            _log("  ✓ Envio aceito pelo motor")
                        else:
                            n_err = len(part.result.get("errors") or [])
                            _log(f"  ! Envio com {n_err} problema(s); a IA vai corrigir")
        final_messages = list(stream.messages)

    raise_if_cancelled(should_cancel)
    usage = _agent._accumulate_usage(final_messages)
    transcript = serialize_ai_messages(final_messages, phase="compose")

    if session.last_submission is None:
        exc = ComposeFailed("a IA não enviou uma ordem válida para as músicas")
        exc.details = {  # type: ignore[attr-defined]
            "compose_id": compose_id,
            "created_at": created_at,
            "model_id": model_id,
            "turns_used": agent.turns_used,
            "usage": usage,
            "submissions": session.submissions,
            "user_instructions": opt.user_instructions,
            "last_text": _last_assistant_text(final_messages),
            "transcript": transcript,
            "progress_logs": list(logs),
        }
        raise exc

    _log("Montando as transições escolhidas pela IA (curvas DDSP)...")
    plan, fallbacks, missing = await asyncio.to_thread(session.build)
    raise_if_cancelled(should_cancel)

    fin = session.finalized or {}
    summary = str(fin.get("summary") or "").strip() or _last_assistant_text(final_messages).strip()
    highlights = list(fin.get("highlights") or [])
    engine_filled = [{"index": i, "reason": why} for i, why in fallbacks]
    engine_filled += [{"index": k, "reason": "a IA não escolheu esta transição"} for k in missing]
    notes = [f"[IA · {model_id}] Mix composto pela IA: {summary or '(sem resumo)'}"]
    notes += [f"[IA] A IA não escolheu a transição #{k + 1}; o motor decidiu." for k in missing]
    plan.notes[1:1] = notes
    _log(
        f"Composição concluída: {len(plan.tracks)} músicas, {len(plan.transitions)} transições "
        f"({len(engine_filled)} completada(s) pelo motor)."
    )
    return ComposeResult(
        plan=plan,
        model_id=model_id,
        summary=summary,
        highlights=highlights,
        order=[t.file for t in plan.tracks],
        choices=session.chosen(),
        engine_filled=engine_filled,
        turns_used=agent.turns_used,
        usage=usage,
        submissions=session.submissions,
        compose_id=compose_id,
        created_at=created_at,
        duration_seconds=round(time.monotonic() - started, 3),
        user_instructions=opt.user_instructions,
        transcript=transcript,
        progress_logs=logs,
    )


def compose_mix_plan(
    analyses: list[TrackAnalysis],
    *,
    options: ComposeOptions | None = None,
    plan_options: PlanOptions | None = None,
    model: ai.Model | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    analysis_paths: dict[str, str] | None = None,
) -> ComposeResult:
    """Wrapper síncrono de `compose_mix_plan_async`, seguro dentro ou fora de um event loop."""
    coro = compose_mix_plan_async(
        analyses,
        options=options,
        plan_options=plan_options,
        model=model,
        progress=progress,
        should_cancel=should_cancel,
        analysis_paths=analysis_paths,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


__all__ = ["ComposeFailed", "compose_mix_plan", "compose_mix_plan_async"]

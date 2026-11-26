"""Compositor por IA: o LLM monta o mix do zero (modo "Criar com IA") e o motor executa.

Usa o Google Antigravity SDK (`google-antigravity`) diretamente com modelos Google Gemini:
1. O LLM vê a biblioteca (apelidos `m1`..`mN`) e os melhores vizinhos de cada música. Não vê a ordem nem o
   plano que o motor faria. Quando a escuta real está ligada, também ouve trechos das músicas via `types.Audio`.
2. Pede as janelas possíveis de cada par (`list_transition_options`): pontos alinhados ao compasso calculados
   pelo motor, com o estilo que o AutoMix escolheria em cada uma (regra + o que aprendeu com o usuário). Com a
   escuta ligada, pode pré-ouvir qualquer opção candidata (`preview_transition_option`) antes de decidir.
3. Envia a ordem e uma escolha por transição (`submit_mix`). O motor confere em rascunho, pelo mesmo laço da
   montagem, e devolve o que não cabe com as opções viáveis mais próximas.
4. Fecha com um resumo (`finalize_composition`). O motor monta o mix de verdade: pitch, loops, stems, FX do
   estilo, curvas DDSP, rampas, cortes e FX solo.

Depois disso o revisor (`agent.py`) faz o ajuste final do mix, como numa revisão comum.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pydantic
from google.antigravity import types as agy_types
from google.antigravity.tools.tool_runner import ToolWithSchema

from ..cancellation import CancelCheck, raise_if_cancelled
from ..domain import TRANSITION_STYLES, TrackAnalysis, TransitionStyle
from ..planner.auto import PlanOptions, _demucs_available
from . import agent as _agent
from .audit import (
    TrackAudioClip,
    TransitionAudioClip,
    render_library_track_previews,
    render_transition_audio_clip,
)
from .compose_session import ComposeFailed, ComposeSession
from .models import ComposeOptions, ComposeResult
from .storage import TranscriptRecorder, make_review_id, serialize_file_attachment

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
- Blends longos (`bass_swap`, `eq_blend`, `filter_sweep`, `loop_out_blend`, `crossfade`) pedem harmonia compatível.
- Nem toda transição pede um efeito DJ: use `crossfade` (fade limpo só no volume equal-power, sem EQ/filtro/FX)
  quando efeitos de transição não casarem com o estilo das músicas (ex.: trechos orgânicos, acústicos, ambientais,
  saídas/entradas suaves ou viradas curtas discretas onde o cruzamento limpo soa mais natural).
- `drop_outro_x_buildup_drop` e `drop_x_drop` entregam o drop da próxima no ponto de troca; `outro_x_intro` é a mais
  suave. Depois de entregar um drop, deixe a música tocar pelo menos 32 batidas antes de sair dela.
- Varie os estilos ao longo do set e respeite `mix_mode` e `creativity`.
- **Escuta real de áudio (quando habilitada)**: se os trechos das músicas (`track_m1...`) estiverem anexados, ouça
  gênero, timbre, groove e presença vocal real para montar uma narrativa coesa; quando `preview_transition_option`
  estiver disponível, você pode testar de ouvido opções sensíveis ou mashups (encerrando o turno brevemente para
  receber o áudio renderizado) antes de confirmar `submit_mix` e `finalize_composition`.

### Protocolo (economize turnos)
1. Leia a biblioteca e os vizinhos (e ouça as prévias das faixas, se anexadas). Se precisar, chame `inspect_track`
   (várias no mesmo turno).
2. Escolha uma ordem e chame `list_transition_options` para TODOS os pares vizinhos dela no MESMO turno.
3. (Opcional, com escuta ligada) Se estiver em dúvida sobre uma virada difícil ou mashup, chame
   `preview_transition_option` para ouvi-la antes de fechar.
4. Chame `submit_mix` com a ordem e uma escolha por transição. Se vierem erros, corrija só as transições
   apontadas (as opções viáveis mais próximas já vêm no erro) e envie de novo.
5. Com o envio aceito (`ok: true`), chame `finalize_composition` com um resumo curto da intenção do set e destaques.
"""


def _json_lines(rows: list[dict[str, Any]]) -> str:
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]"


def _build_compose_prompt(
    session: ComposeSession,
    options: ComposeOptions,
    *,
    track_clips: Sequence[TrackAudioClip] = (),
) -> str:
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
            + (
                "desligado pelo usuário"
                if not opt.allow_mashups
                else ("possível onde a opção indicar" if _demucs_available() else "indisponível (sem separação neural)")
            )
            + "; escuta real de áudio "
            + ("ativa (`preview_transition_option` disponível)" if options.include_audio_listen else "desligada")
            + "."
        ),
        f"Orçamento: até {options.max_turns} turnos. Peça as opções de todos os pares de uma vez.",
    ]
    if track_clips:
        lines.append(
            f"\nPrévias de áudio das músicas anexadas ({len(track_clips)} clipe(s), na ordem abaixo) — "
            "ouça o timbre, gênero, groove e vocal real de cada faixa:"
        )
        for clip in track_clips:
            lines.append(f"  - `{clip.filename}` ({clip.mime_type}): {clip.description}")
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


def _build_compose_tools(
    session: ComposeSession,
    *,
    recorder: TranscriptRecorder | None = None,
    on_result: _agent.ToolResultCallback | None = None,
    audio_queue: list[TransitionAudioClip] | None = None,
    stem_cache_dir: Path | None = None,
) -> list[ToolWithSchema]:
    """Ferramentas do Google Antigravity SDK ligadas à `ComposeSession` ativa."""

    async def inspect_track(track: str) -> dict[str, Any]:
        """Estrutura de uma música: seções, drops, risers, destaques, pontos de entrada/saída, loops e blocos de
        8 compassos com energia, voz e percussão."""
        try:
            return session.inspect_track(track)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    async def list_transition_options(from_track: str, to_track: str) -> dict[str, Any]:
        """Janelas possíveis da transição from_track → to_track (IDs para o submit_mix), com medidas e estilos."""
        try:
            return session.list_transition_options(from_track, to_track)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    async def preview_transition_option(
        option_id: str,
        style: TransitionStyle | None = None,
        mashup: bool = False,
        lead_seconds: float = 2.0,
    ) -> dict[str, Any]:
        """Renderiza o áudio real de uma opção candidata (solo A + virada + solo B) para ouvir na próxima mensagem."""
        if audio_queue is None:
            return {"ok": False, "error": "Escuta real de áudio está desabilitada nesta composição."}
        raise_if_cancelled(session.should_cancel)
        lead_clamped = float(max(1.0, min(4.0, lead_seconds)))
        try:
            mini_plan, option, chosen_style = await asyncio.to_thread(
                session.build_option_preview_plan,
                option_id,
                style=style,
                mashup=mashup,
            )
            a, b = session.aliases[option.from_alias], session.aliases[option.to_alias]
            ana_map = {
                mini_plan.tracks[0].id: a,
                mini_plan.tracks[1].id: b,
                a.file: a,
                b.file: b,
            }
            raw_clip = await asyncio.to_thread(
                render_transition_audio_clip,
                mini_plan,
                0,
                analyses=ana_map,
                base_dir=session.plan_options.base_dir,
                stem_cache_dir=stem_cache_dir,
                lead_seconds=lead_clamped,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": f"Falha ao renderizar prévia da opção '{option_id}': {exc}"}
        raise_if_cancelled(session.should_cancel)
        ext = Path(raw_clip.filename).suffix or ".wav"
        mash_tag = " (mashup)" if mashup else ""
        filename = f"preview_{option.from_alias}_to_{option.to_alias}_{chosen_style}{ext}"
        tr_end = round(min(raw_clip.duration_seconds, raw_clip.lead_in_seconds + raw_clip.transition_seconds), 1)
        description = (
            f"Prévia da opção '{option.option_id}' ({option.from_alias} → {option.to_alias} | "
            f"{chosen_style}{mash_tag}, {option.beats} batidas): 0.0–{raw_clip.lead_in_seconds:.1f}s solo A, "
            f"{raw_clip.lead_in_seconds:.1f}–{tr_end:.1f}s virada, "
            f"{tr_end:.1f}–{raw_clip.duration_seconds:.1f}s solo B."
        )
        clip = dataclasses.replace(raw_clip, filename=filename, description=description)
        audio_queue.append(clip)
        return {
            "ok": True,
            "queued": True,
            "option_id": option.option_id,
            "style": chosen_style,
            "mashup": bool(mashup),
            "filename": clip.filename,
            "mime_type": clip.mime_type,
            "duration_seconds": clip.duration_seconds,
            "description": clip.description,
            "note": "Prévia renderizada. Encerre este turno para receber e ouvir o clipe na próxima mensagem.",
        }

    async def submit_mix(
        order: list[str],
        transitions: list[TransitionPickArg],
        first_track_start_beat: int | None = None,
    ) -> dict[str, Any]:
        """Envia a ordem (todas as músicas) e uma escolha por transição; devolve erros por índice ou a prévia."""
        dumped = [t.model_dump() if isinstance(t, pydantic.BaseModel) else dict(t) for t in transitions]
        return session.submit(order, dumped, first_track_start_beat)

    async def finalize_composition(summary: str, highlights: list[str] | None = None) -> dict[str, Any]:
        """Encerra a composição com um resumo curto da intenção do set e os destaques."""
        return session.finalize(summary, highlights)

    raw_tools: list[Callable[..., Any]] = [
        inspect_track,
        list_transition_options,
        submit_mix,
        finalize_composition,
    ]
    if audio_queue is not None:
        raw_tools.insert(2, preview_transition_option)

    return [
        _agent.make_schema_tool(fn, recorder=recorder, on_result=on_result)
        for fn in raw_tools
    ]


async def compose_mix_plan_async(
    analyses: list[TrackAnalysis],
    *,
    options: ComposeOptions | None = None,
    plan_options: PlanOptions | None = None,
    agent_factory: _agent.AgentFactory | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    analysis_paths: dict[str, str] | None = None,
    stem_cache_dir: Path | None = None,
) -> ComposeResult:
    """Deixa o LLM compor o mix via Google Antigravity SDK e monta o resultado com o motor.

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

    recorder = TranscriptRecorder(phase="compose")

    def _on_tool_result(tool_name: str, result: Any, is_error: bool) -> None:
        if is_error:
            _log(f"  ! Ferramenta {tool_name} retornou erro")
        elif tool_name == "submit_mix" and isinstance(result, dict):
            if result.get("ok"):
                _log("  ✓ Envio aceito pelo motor")
            else:
                n_err = len(result.get("errors") or [])
                _log(f"  ! Envio com {n_err} problema(s); a IA vai corrigir")

    audio_queue: list[TransitionAudioClip] | None = [] if opt.include_audio_listen else None
    tools = _build_compose_tools(
        session,
        recorder=recorder,
        on_result=_on_tool_result,
        audio_queue=audio_queue,
        stem_cache_dir=stem_cache_dir,
    )

    # Pelo atributo do módulo: o mesmo monkeypatch de `agent.create_antigravity_agent` vale na composição e na revisão
    factory = agent_factory or _agent.create_antigravity_agent
    using_default_factory = factory is _agent._DEFAULT_AGENT_FACTORY

    config, model_id = _agent.build_antigravity_config(
        model_id=opt.model_id,
        api_key=opt.api_key,
        studio_root=opt.studio_root,
        system_instructions=_COMPOSER_SYSTEM_PROMPT,
        tools=tools,
        max_turns=opt.max_turns,
        require_credentials=using_default_factory,
    )

    raise_if_cancelled(should_cancel)
    media_attachments: list[_agent.MediaAttachment] = []
    track_clips: list[TrackAudioClip] = []
    if opt.include_audio_listen:
        _log("Renderizando prévias de áudio das músicas para escuta multimodal...")
        track_clips = await asyncio.to_thread(
            render_library_track_previews,
            session.aliases,
            base_dir=popt.base_dir,
            should_cancel=should_cancel,
        )
        for clip in track_clips:
            media_attachments.append((
                agy_types.Audio(
                    data=clip.data,
                    mime_type=clip.mime_type,
                    description=clip.description,
                ),
                serialize_file_attachment(clip.data, media_type=clip.mime_type, filename=clip.filename),
            ))

    def _next_compose_audio_followup() -> tuple[str, Sequence[_agent.MediaAttachment]] | None:
        if not audio_queue:
            return None
        clips = list(audio_queue)
        audio_queue.clear()
        _log(f"Enviando prévia de áudio de {len(clips)} opção(ões) para a IA ouvir...")
        lines = [
            f"Prévia de áudio de {len(clips)} opção(ões) solicitada via `preview_transition_option`:"
        ]
        attachments: list[_agent.MediaAttachment] = []
        for clip in clips:
            lines.append(f"  - `{clip.filename}` ({clip.mime_type}): {clip.description}")
            attachments.append((
                agy_types.Audio(
                    data=clip.data,
                    mime_type=clip.mime_type,
                    description=clip.description,
                ),
                serialize_file_attachment(clip.data, media_type=clip.mime_type, filename=clip.filename),
            ))
        lines.append(
            "Ouça as prévias anexadas acima, ajuste suas escolhas se necessário e finalize com "
            "`submit_mix` e `finalize_composition`."
        )
        return "\n".join(lines), attachments

    user_prompt = _build_compose_prompt(session, opt, track_clips=track_clips)
    _log(f"Iniciando composição com {model_id} via Google Gemini (Antigravity SDK)...")

    transcript, usage, turns_used, last_text = await _agent.run_antigravity_agent(
        config,
        system_prompt=_COMPOSER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        recorder=recorder,
        agent_factory=factory,
        media_attachments=media_attachments,
        next_followup=_next_compose_audio_followup if audio_queue is not None else None,
        should_stop=lambda: session.finalized is not None,
        should_cancel=should_cancel,
        turn_timeout=opt.turn_timeout,
        log=_log,
        on_tool_result=_on_tool_result,
    )

    raise_if_cancelled(should_cancel)

    if session.last_submission is None:
        exc = ComposeFailed("a IA não enviou uma ordem válida para as músicas")
        exc.details = {  # type: ignore[attr-defined]
            "compose_id": compose_id,
            "created_at": created_at,
            "model_id": model_id,
            "turns_used": turns_used,
            "usage": usage,
            "submissions": session.submissions,
            "user_instructions": opt.user_instructions,
            "last_text": last_text,
            "transcript": transcript,
            "progress_logs": list(logs),
        }
        raise exc

    _log("Montando as transições escolhidas pela IA (curvas DDSP)...")
    plan, fallbacks, missing = await asyncio.to_thread(session.build)
    raise_if_cancelled(should_cancel)

    fin = session.finalized or {}
    summary = str(fin.get("summary") or "").strip() or last_text.strip()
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
        turns_used=turns_used,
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
    agent_factory: _agent.AgentFactory | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    analysis_paths: dict[str, str] | None = None,
    stem_cache_dir: Path | None = None,
) -> ComposeResult:
    """Wrapper síncrono de `compose_mix_plan_async`, seguro dentro ou fora de um event loop."""
    coro = compose_mix_plan_async(
        analyses,
        options=options,
        plan_options=plan_options,
        agent_factory=agent_factory,
        progress=progress,
        should_cancel=should_cancel,
        analysis_paths=analysis_paths,
        stem_cache_dir=stem_cache_dir,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


__all__ = ["ComposeFailed", "compose_mix_plan", "compose_mix_plan_async"]

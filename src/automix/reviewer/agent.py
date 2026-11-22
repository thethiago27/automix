"""Agente Revisor Automático de Mixagens usando Vercel AI SDK for Python (`ai`) e Vercel AI Gateway.

Executa um loop agêntico seguro e auditável:
1. Recebe o diagnóstico completo do `MixPlan` (espectral, harmônico Camelot/Tonnetz, DDSP 7 termos, estrutura);
2. Opcionalmente recebe a folha diagnóstica espectral PNG via `ai.file_part` para visão multimodal;
3. Chama ferramentas reais de estúdio DJ (`@ai.tool`) para inspecionar, testar cues, corrigir estilos,
   ativar stems, ajustar pitch/cues/FX, reordenar setlist, re-otimizar curvas DDSP e auditar o áudio DSP real;
4. Finaliza com um relatório estruturado (`LLMReviewVerdict`) e retorna o `MixPlan` validado e impecável.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import tempfile
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import ai
from ai.types import usage as ai_usage

from ..cancellation import CancelCheck, OperationCancelled, raise_if_cancelled
from ..domain import EFFECT_KINDS, TRANSITION_STYLES, MixPlan, TrackAnalysis
from ..render import render_diagnostic_sheet, render_mix
from .audit import load_plan_analyses
from .models import (
    DEFAULT_REVIEW_MODEL,
    SUGGESTED_GATEWAY_MODELS,
    LLMReviewVerdict,
    ReviewOptions,
    ReviewResult,
    ReviewVerdictKind,
    is_allowed_review_model,
)
from .session import ReviewSession

ProgressCallback = Callable[[str], None]

_SYSTEM_PROMPT = f"""Você é o Engenheiro de Som Master & DJ Residente sênior do AutoMix Studio.
Sua missão é revisar automaticamente o roteiro de mixagem (`MixPlan`) gerado pelo motor heurístico/DDSP e corrigir
tudo o que for necessário para deixar o set **impecável** — digno de um DJ profissional de clube/festival.

### Arquitetura DSP que você controla
- **Isolador LR4 3 bandas (24 dB/oit) + All-Pass**: reconstrução plana 0.00 dB, Bass Swap limpo sem comb filtering.
- **Cytomic TPT-SVF Color FX**: filtro ressonante HPF/LPF estável em varreduras rápidas.
- **TempoRamp analítico (Weierstrass S-curve / linear / constant)** + Rubber Band R3 + Kick Phase Sync (<150 Hz).
- **Otimizador DDSP PyTorch**: otimiza continuamente curvas de Fader, EQ Low/Mid/High e Filter minimizando:
  `loudness`, `bass_clash`, `vocal_clash`, `spectral_masking` (ponderado por Tonnetz), `band_balance` e `smoothness`.
- **Stems (`vocal_duck_a`, `vocal_bridge_a`, `drum_swap`)**: elimina choques vocais mantendo o groove.
- **Loops & Cortes DJ**: `loop_a` (Loop-Out instrumental na saída de A para viradas sem choque vocal),
  `loop_b` (Loop-In teaser em B), `solo_loops` (ganchos e roll_halving pré-drop) e `cuts` (saltos no compasso).
- **Estilos de transição**: {", ".join(TRANSITION_STYLES)}.
- **Efeitos beat-synced (estilo Pioneer DJM-A9)**: {", ".join(EFFECT_KINDS)}.

### Protocolo rigoroso de revisão (siga nesta ordem)
1. **Analise a auditoria inicial** fornecida no prompt (score 0..100, issues `critical`/`warning`/`info`,
   métricas por transição e por faixa).
2. **Priorize problemas críticos e graves primeiro**:
   - `BASS_CLASH_HIGH` / `BASS_CLASH_MODERATE`: prefira `bass_swap`, ajuste duração/cues e re-otimize DDSP
     (140–180 passos).
   - `VOCAL_CLASH_HIGH`: ative `use_stems=True` com `stem_mode="vocal_duck_a"` (quando B também tem vocal) ou
     `"vocal_bridge_a"` (quando B entra instrumental), ou mova `cue_out`/`cue_in` via `inspect_transition_window`.
   - `HARMONIC_CLASH`: teste pitch-shift ±1 semitom (nunca exceda ±1st salvo necessidade extrema), OU reduza para
     8 batidas com `echo_out`, `filter_sweep`, `drop_swap` ou `vinyl_brake_cut`, OU considere `reorder_setlist`.
   - `TEMPO_RAMP_MISMATCH` / `BPM_JUMP_LARGE`: nunca use `constant` se BPM mudar > 0.8%; em saltos > 8%, prefira
     8 batidas com `echo_out`/`vinyl_brake_cut`/`filter_sweep` ou reordene.
   - `CUE_IN_NOT_BAR_ALIGNED` / `CUE_OUT_NOT_BAR_ALIGNED`: alinhe cues aos downbeats / frases (`beats_per_bar`)
     usando `inspect_track_structure`.
   - `SOLO_TOO_SHORT` / `FX_OUT_OF_BOUNDS` / `STYLE_FX_MISMATCH`: corrija os limites e garanta coerência estilo ↔ FX.
   - `DDSP_UNDERPERFORMING` / `LOUDNESS_CONTINUITY_DIP`: re-otimize DDSP ou ajuste estilo/cues.
3. **Verifique o impacto de CADA mudança**:
   - Toda ferramenta de edição retorna `overall_score_before` vs `overall_score_after` e métricas antes/depois.
   - Se uma edição PIORAR o score ou as métricas sem ganho musical claro (e não for exigência explícita do usuário),
     chame `revert_last_change` imediatamente!
4. **Auditoria física opcional**:
   - Em transições sensíveis (salto de BPM, clash harmônico/vocal ou baixa melhoria DDSP), se `audit_transition_audio`
     estiver habilitado, use-o para medir o áudio DSP real (`loudness_dip_db`, `low_band_surge_db`, `kick_shift_ms`,
     `a_seam_coherence`, `b_seam_coherence`) e confirmar perfeição!
5. **Se o set já estiver impecável (score >= 90, zero críticos, zero warnings relevantes)** e não houver instruções
   pendentes do usuário, NÃO faça mudanças desnecessárias apenas por fazer — aprove diretamente.
6. **Finalização obrigatória**:
   - Quando terminar todas as inspeções e correções, chame `finalize_review` com o veredito, resumo claro e objetivo
     no idioma solicitado, destaques das correções e eventuais recomendações artísticas.
"""


def resolve_model_id(model_id: str | None = None) -> str:
    """Resolve o identificador do modelo para Vercel AI Gateway (ex.: `anthropic/claude-sonnet-5.5`)."""
    if model_id and model_id.strip():
        candidate = model_id.strip()
        if not is_allowed_review_model(candidate):
            raise ValueError(
                f"Modelo '{candidate}' não permitido. Use apenas modelos da Anthropic ('anthropic/...') "
                "ou Google Gemini ('google/gemini-...')."
            )
        return candidate

    automix_env = os.environ.get("AUTOMIX_REVIEW_MODEL", "").strip()
    if automix_env:
        if not is_allowed_review_model(automix_env):
            raise ValueError(
                f"Modelo '{automix_env}' não permitido. Use apenas modelos da Anthropic ('anthropic/...') "
                "ou Google Gemini ('google/gemini-...')."
            )
        return automix_env

    sdk_env = os.environ.get("AI_SDK_DEFAULT_MODEL", "").strip()
    if sdk_env and is_allowed_review_model(sdk_env):
        return sdk_env

    return DEFAULT_REVIEW_MODEL


def resolve_gateway_model(
    model_id: str | None = None,
    *,
    api_key: str | None = None,
) -> ai.Model:
    """Instancia `ai.Model` roteado pelo Vercel AI Gateway (`ai-sdk-python`).

    Por padrão, `ai.get_model("anthropic/claude-sonnet-5.5")` roteia via Vercel AI Gateway usando
    `AI_GATEWAY_API_KEY` (ou `VERCEL_OIDC_TOKEN` em ambiente Vercel). Quando `api_key` é passada
    explicitamente, cria um `GatewayProvider` dedicado com essa chave sem poluir `os.environ`.
    """
    resolved_id = resolve_model_id(model_id)
    if api_key and api_key.strip():
        clean_id = resolved_id.split(":", 1)[1] if resolved_id.startswith("gateway:") else resolved_id
        provider = ai.get_provider("gateway", api_key=api_key.strip())
        return ai.Model(id=clean_id, provider=provider)
    return ai.get_model(resolved_id)


def get_gateway_status(model_id: str | None = None) -> dict[str, Any]:
    """Retorna status de configuração do Vercel AI Gateway sem expor segredos."""
    try:
        resolved_id = resolve_model_id(model_id)
    except ValueError:
        resolved_id = DEFAULT_REVIEW_MODEL
    configured = False
    provider_name = "ai-gateway"
    try:
        model = ai.get_model(resolved_id)
        provider_name = model.provider.name
        configured = bool(model.provider.is_configured())
    except Exception:
        configured = bool(os.environ.get("AI_GATEWAY_API_KEY") or os.environ.get("VERCEL_OIDC_TOKEN"))

    return {
        "available": True,
        "provider": provider_name,
        "configured": configured,
        "env_var": "AI_GATEWAY_API_KEY",
        "default_model": resolved_id,
        "suggested_models": [dict(m) for m in SUGGESTED_GATEWAY_MODELS],
    }


def _build_initial_prompt(
    session: ReviewSession,
    options: ReviewOptions,
) -> str:
    audit_json = json.dumps(session.initial_audit.model_dump(), ensure_ascii=False, indent=2)
    lines = [
        f"Idioma do relatório final: {options.language}.",
        f"Permissões desta sessão: allow_reorder={options.allow_reorder}, "
        f"allow_audio_audit={options.allow_audio_audit}, max_turns={options.max_turns}.",
    ]
    if options.user_instructions:
        lines.append(f"\nInstruções criativas do usuário (PRIORIDADE ALTA):\n{options.user_instructions.strip()}")
    lines.append(
        "\nAuditoria objetiva inicial do MixPlan gerado pelo motor:\n"
        f"```json\n{audit_json}\n```\n"
        "Revise o roteiro acima, corrija todos os problemas relevantes usando as ferramentas disponíveis "
        "(validando sempre que o score e as métricas melhorem) e encerre chamando `finalize_review`."
    )
    return "\n".join(lines)


class _MixReviewerAgent(ai.Agent):
    """Subclasse de `ai.Agent` com limite rígido de turnos e parada imediata após `finalize_review`."""

    def __init__(
        self,
        *,
        tools: list[ai.AgentTool],
        max_turns: int,
        should_stop: Callable[[], bool],
        turn_timeout: float = 120.0,
    ) -> None:
        super().__init__(tools=tools)
        self.max_turns = max(1, int(max_turns))
        self.should_stop = should_stop
        self.turn_timeout = max(0.01, float(turn_timeout))
        self.turns_used = 0

    async def loop(self, context: ai.Context) -> AsyncGenerator[ai.events.AgentEvent]:
        while context.keep_running() and self.turns_used < self.max_turns and not self.should_stop():
            self.turns_used += 1
            async with asyncio.timeout(self.turn_timeout):
                async with (
                    ai.stream(context=context) as stream,
                    ai.ToolRunner() as tr,
                    ai.util.merge(stream, tr.events()) as events,
                ):
                    async for event in events:
                        yield event
                        if isinstance(event, ai.events.ToolEnd) and not self.should_stop():
                            tool = self.resolve(event.tool_call)
                            tr.schedule(tool)
                        if self.should_stop():
                            tr.discard_all()
                            break

                    context.add(stream.message)
                    context.add(tr.get_tool_message())
                    if self.should_stop():
                        break


def _build_session_tools(
    session: ReviewSession,
    verdict_box: dict[str, LLMReviewVerdict | None],
) -> list[ai.AgentTool]:
    """Cria as ferramentas `@ai.tool` ligadas à `ReviewSession` ativa."""

    @ai.tool
    async def get_mix_audit() -> dict[str, Any]:
        """Retorna a auditoria objetiva completa atual do MixPlan (scores, faixas, transições e issues pendentes)."""
        return session.get_mix_audit()

    @ai.tool
    async def inspect_track_structure(track_id: str) -> dict[str, Any]:
        """Inspeciona seções musicais, drops, risers, hits, downbeats e candidatos de cue_in/cue_out de uma faixa."""
        try:
            return session.inspect_track_structure(track_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    @ai.tool
    async def inspect_transition_window(
        transition_index: int,
        cue_out_a: int | None = None,
        cue_in_b: int | None = None,
        beats: int | None = None,
    ) -> dict[str, Any]:
        """Analisa compasso a compasso graves, vocal_overlap e tensão Tonnetz de uma transição (atual ou candidata)."""
        return session.inspect_transition_window(
            transition_index,
            cue_out_a=cue_out_a,
            cue_in_b=cue_in_b,
            beats=beats,
        )

    @ai.tool
    async def update_transition(
        transition_index: int,
        reason: str,
        style: str | None = None,
        beats: int | None = None,
        tempo_ramp: str | None = None,
        use_stems: bool | None = None,
        stem_mode: str | None = None,
        fx_out: dict[str, Any] | None = None,
        fx_in: dict[str, Any] | None = None,
        loop_a: dict[str, Any] | None = None,
        loop_b: dict[str, Any] | None = None,
        clear_fx_out: bool = False,
        clear_fx_in: bool = False,
        clear_loop_a: bool = False,
        clear_loop_b: bool = False,
        reoptimize_ddsp: bool = True,
        ddsp_steps: int | None = None,
    ) -> dict[str, Any]:
        """Atualiza estilo, batidas, rampa, stems, loops (loop_a/loop_b) ou FX da transição e re-otimiza DDSP."""
        return session.update_transition(
            transition_index,
            reason=reason,
            style=style,
            beats=beats,
            tempo_ramp=tempo_ramp,
            use_stems=use_stems,
            stem_mode=stem_mode,
            fx_out=fx_out,
            fx_in=fx_in,
            loop_a=loop_a,
            loop_b=loop_b,
            clear_fx_out=clear_fx_out,
            clear_fx_in=clear_fx_in,
            clear_loop_a=clear_loop_a,
            clear_loop_b=clear_loop_b,
            reoptimize_ddsp=reoptimize_ddsp,
            ddsp_steps=ddsp_steps,
        )

    @ai.tool
    async def update_track_settings(
        track_id: str,
        reason: str,
        cue_in: int | None = None,
        cue_out: int | None = None,
        pitch_shift_semitones: int | None = None,
        gain_db: float | None = None,
        solo_fx: list[dict[str, Any]] | None = None,
        clear_solo_fx: bool = False,
        solo_loops: list[dict[str, Any]] | None = None,
        clear_loops: bool = False,
        cuts: list[dict[str, Any]] | None = None,
        clear_cuts: bool = False,
        reoptimize_adjacent: bool = True,
    ) -> dict[str, Any]:
        """Ajusta cues, pitch (-1/0/+1), gain_db, solo_fx, solo_loops ou cortes internos (cuts) e re-otimiza viradas."""
        return session.update_track_settings(
            track_id,
            reason=reason,
            cue_in=cue_in,
            cue_out=cue_out,
            pitch_shift_semitones=pitch_shift_semitones,
            gain_db=gain_db,
            solo_fx=solo_fx,
            clear_solo_fx=clear_solo_fx,
            solo_loops=solo_loops,
            clear_loops=clear_loops,
            cuts=cuts,
            clear_cuts=clear_cuts,
            reoptimize_adjacent=reoptimize_adjacent,
        )

    @ai.tool
    async def reorder_setlist(
        track_ids: list[str],
        reason: str,
        reoptimize_transitions: bool = True,
    ) -> dict[str, Any]:
        """Reordena o setlist (ex.: ['t1','t3','t2']) e re-otimiza as transições alteradas."""
        return session.reorder_setlist(
            track_ids,
            reason=reason,
            reoptimize_transitions=reoptimize_transitions,
        )

    @ai.tool
    async def audit_transition_audio(transition_index: int) -> dict[str, Any]:
        """Renderiza o áudio DSP real e mede LUFS, dips/surges, pico de sub-grave, kick sync e emendas."""
        return await asyncio.to_thread(session.audit_transition_audio, transition_index)

    @ai.tool
    async def revert_last_change() -> dict[str, Any]:
        """Desfaz a última alteração caso o score ou as métricas tenham piorado."""
        return session.revert_last_change()

    @ai.tool
    async def finalize_review(
        verdict: ReviewVerdictKind,
        summary: str,
        highlights: list[str] | None = None,
        remaining_recommendations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Finaliza a revisão submetendo o veredito final estruturado e o resumo executivo para o usuário."""
        verdict_box["verdict"] = LLMReviewVerdict(
            verdict=verdict,
            summary=summary.strip(),
            highlights=[h.strip() for h in (highlights or []) if h and h.strip()],
            remaining_recommendations=[r.strip() for r in (remaining_recommendations or []) if r and r.strip()],
        )
        return {
            "ok": True,
            "finalized": True,
            "final_score": session.current_audit.overall_score,
        }

    tools: list[ai.AgentTool] = [
        get_mix_audit,
        inspect_track_structure,
        inspect_transition_window,
        update_transition,
        update_track_settings,
        revert_last_change,
        finalize_review,
    ]
    if session.allow_reorder:
        tools.insert(5, reorder_setlist)
    if session.allow_audio_audit:
        tools.insert(-2, audit_transition_audio)
    return tools


def _accumulate_usage(messages: list[ai.messages.Message]) -> dict[str, int]:
    total: ai_usage.Usage | None = None
    for msg in messages:
        if msg.role == "assistant" and msg.usage is not None:
            total = msg.usage if total is None else (total + msg.usage)
    if total is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    out = {
        "input_tokens": int(total.input_tokens),
        "output_tokens": int(total.output_tokens),
        "total_tokens": int(total.total_tokens),
    }
    if total.reasoning_tokens is not None:
        out["reasoning_tokens"] = int(total.reasoning_tokens)
    if total.cache_read_tokens is not None:
        out["cache_read_tokens"] = int(total.cache_read_tokens)
    return out


def _infer_fallback_verdict(session: ReviewSession, raw_text: str) -> LLMReviewVerdict:
    before = session.initial_audit.overall_score
    after = session.current_audit.overall_score
    crit = session.current_audit.critical_count
    warn = session.current_audit.warning_count

    if crit == 0 and warn == 0 and after >= 88.0:
        verdict: ReviewVerdictKind = "impeccable"
    elif len(session.changes) > 0 and after >= before:
        verdict = "improved"
    elif crit == 0 and after >= 80.0:
        verdict = "approved"
    else:
        verdict = "needs_attention"

    cleaned = raw_text.strip()
    if not cleaned:
        if session.changes:
            cleaned = (
                f"Revisão automática concluída com {len(session.changes)} ajuste(s): "
                f"qualidade evoluiu de {before:.1f} para {after:.1f}/100."
            )
        else:
            cleaned = f"Revisão automática concluída: roteiro aprovado com score {after:.1f}/100."

    return LLMReviewVerdict(
        verdict=verdict,
        summary=cleaned[:800],
        highlights=[c.summary for c in session.changes[:6]],
        remaining_recommendations=[i.suggestion for i in session.current_audit.issues if i.suggestion][:4],
    )


def _render_diagnostic_png_bytes(plan: MixPlan, base_dir: Path | None) -> bytes | None:
    """Renderiza a folha diagnóstica PNG (espectrograma + curvas) em arquivo temporário para inspeção visual."""
    try:
        res = render_mix(plan, base_dir=base_dir)
        with tempfile.TemporaryDirectory(prefix="automix_diag_") as tmp:
            png_path = Path(tmp) / "diagnostic.png"
            render_diagnostic_sheet(plan, res, png_path)
            return png_path.read_bytes()
    except Exception:
        return None


async def review_mix_plan_async(
    plan: MixPlan,
    analyses: dict[str, TrackAnalysis] | None = None,
    *,
    options: ReviewOptions | None = None,
    model: ai.Model | None = None,
    progress: ProgressCallback | None = None,
    stem_cache_dir: Path | None = None,
    should_cancel: CancelCheck | None = None,
) -> ReviewResult:
    """Executa a revisão automática completa do `MixPlan` via LLM no Vercel AI Gateway (assíncrono).

    `should_cancel` é conferido entre turnos do LLM, a cada passo de DDSP das ferramentas e antes de
    cada chamada extra ao modelo; cancelada, a revisão levanta `OperationCancelled`. Uma chamada ao LLM
    já em andamento não é interrompida: o cancelamento vale quando ela volta.
    """
    opt = options or ReviewOptions()

    def _log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    # 1. Garante análises carregadas
    loaded_analyses = dict(analyses) if analyses is not None else {}
    if len(loaded_analyses) < len(plan.tracks):
        _log("Carregando análises espectrais e harmônicas das faixas...")
        disk_analyses = load_plan_analyses(plan, base_dir=opt.base_dir)
        for k, v in disk_analyses.items():
            loaded_analyses.setdefault(k, v)

    # 2. Inicia sessão de revisão e auditoria inicial
    session = ReviewSession(
        plan,
        loaded_analyses,
        base_dir=opt.base_dir,
        ddsp_steps=opt.ddsp_steps,
        allow_reorder=opt.allow_reorder,
        allow_audio_audit=opt.allow_audio_audit,
        stem_cache_dir=stem_cache_dir,
        should_cancel=should_cancel,
    )
    _log(
        f"Auditoria inicial: score {session.initial_audit.overall_score:.1f}/100 "
        f"({session.initial_audit.critical_count} críticos, {session.initial_audit.warning_count} avisos)."
    )

    # 3. Resolve modelo do Vercel AI Gateway
    resolved_model = model or resolve_gateway_model(opt.model_id, api_key=opt.api_key)
    model_id = resolved_model.id

    if model is None and not resolved_model.provider.is_configured():
        raise RuntimeError(
            "Vercel AI Gateway não configurado: defina a variável de ambiente AI_GATEWAY_API_KEY "
            "(ou informe --api-key / chave na interface) para executar a revisão com LLM."
        )

    # 4. Monta mensagens iniciais (incluindo imagem espectral opcional via ai.file_part)
    user_parts: list[Any] = [_build_initial_prompt(session, opt)]
    raise_if_cancelled(should_cancel)
    if opt.include_diagnostic_image:
        _log("Renderizando folha diagnóstica espectral PNG para inspeção visual multimodal...")
        png_bytes = await asyncio.to_thread(_render_diagnostic_png_bytes, session.plan, opt.base_dir)
        if png_bytes:
            user_parts.append(ai.file_part(png_bytes, media_type="image/png", filename="mix_diagnostic.png"))

    messages = [
        ai.system_message(_SYSTEM_PROMPT),
        ai.user_message(*user_parts),
    ]

    verdict_box: dict[str, LLMReviewVerdict | None] = {"verdict": None}
    tools = _build_session_tools(session, verdict_box)
    agent = _MixReviewerAgent(
        tools=tools,
        max_turns=opt.max_turns,
        should_stop=lambda: verdict_box["verdict"] is not None or bool(should_cancel and should_cancel()),
        turn_timeout=opt.turn_timeout,
    )

    _log(f"Iniciando revisão agêntica com {model_id} via Vercel AI Gateway...")

    final_messages: list[ai.messages.Message] = []
    async with agent.run(resolved_model, messages) as stream:
        async for event in stream:
            if isinstance(event, ai.events.ToolEnd):
                _log(f"  → LLM chamou ferramenta: {event.tool_call.tool_name}")
            elif isinstance(event, ai.events.ToolCallResult):
                for part in event.results:
                    if part.is_error:
                        _log(f"  ! Ferramenta {part.tool_name} retornou erro")
                    elif isinstance(part.result, dict) and part.result.get("summary"):
                        delta = part.result.get("score_delta")
                        delta_txt = f" (score {delta:+.1f})" if isinstance(delta, (int, float)) else ""
                        _log(f"  ✓ {part.result['summary']}{delta_txt}")
        final_messages = list(stream.messages)

    # As ferramentas transformam exceções em resultados de erro, então um cancelamento pedido durante
    # um turno só aparece aqui: nada de nova chamada ao LLM (síntese do veredito) depois dele.
    raise_if_cancelled(should_cancel)
    usage_dict = _accumulate_usage(final_messages)

    # 5. Se o agente encerrou sem chamar finalize_review, usa ai.generate(..., output_type=LLMReviewVerdict)
    verdict_obj = verdict_box["verdict"]
    if verdict_obj is None:
        last_assistant_text = next(
            (m.text for m in reversed(final_messages) if m.role == "assistant" and m.text.strip()),
            "",
        )
        # Tenta parsear diretamente se já retornou JSON do veredito
        if last_assistant_text.startswith("{"):
            try:
                verdict_obj = LLMReviewVerdict.model_validate_json(last_assistant_text)
            except Exception:
                verdict_obj = None

        if verdict_obj is None:
            try:
                _log("Consolidando relatório estruturado final...")
                crit_after = session.current_audit.critical_count
                warn_after = session.current_audit.warning_count
                changes_json = json.dumps([c.model_dump() for c in session.changes], ensure_ascii=False)
                synth_messages = [
                    ai.system_message(
                        f"Você é o Engenheiro de Som do AutoMix Studio. "
                        f"Responda em {opt.language} com o veredito estruturado."
                    ),
                    ai.user_message(
                        f"Score antes: {session.initial_audit.overall_score:.1f}/100.\n"
                        f"Score depois: {session.current_audit.overall_score:.1f}/100.\n"
                        f"Issues restantes: {crit_after} críticos, {warn_after} avisos.\n"
                        f"Alterações aplicadas: {changes_json}\n"
                        f"Observação final do revisor: {last_assistant_text or '(nenhuma)'}"
                    ),
                ]
                msg = await asyncio.wait_for(
                    ai.generate(resolved_model, synth_messages, output_type=LLMReviewVerdict),
                    timeout=opt.turn_timeout,
                )
                verdict_obj = msg.get_output(LLMReviewVerdict)
                if msg.usage is not None:
                    usage_dict["input_tokens"] += int(msg.usage.input_tokens)
                    usage_dict["output_tokens"] += int(msg.usage.output_tokens)
                    usage_dict["total_tokens"] = usage_dict["input_tokens"] + usage_dict["output_tokens"]
            except OperationCancelled:
                raise
            except Exception:
                verdict_obj = _infer_fallback_verdict(session, last_assistant_text)

    raise_if_cancelled(should_cancel)

    # 6. Valida plano final e anexa notas da revisão ao MixPlan
    final_plan = session.plan
    final_plan.validate()

    notes_added: list[str] = [
        (
            f"[LLM Review · {model_id}] {verdict_obj.verdict.upper()} | "
            f"Score {session.initial_audit.overall_score:.1f} → {session.current_audit.overall_score:.1f}/100 "
            f"({len(session.changes)} ajuste(s)): {verdict_obj.summary}"
        )
    ]
    for ch in session.changes:
        notes_added.append(f"[LLM Fix #{ch.step}] {ch.summary} — {ch.reason}")
    final_plan.notes.extend(notes_added)

    _log(
        f"Revisão concluída ({verdict_obj.verdict}): "
        f"{session.initial_audit.overall_score:.1f} → {session.current_audit.overall_score:.1f}/100 "
        f"({len(session.changes)} correção(ões))."
    )

    return ReviewResult(
        plan=final_plan,
        model_id=model_id,
        verdict=verdict_obj.verdict,
        summary=verdict_obj.summary,
        highlights=list(verdict_obj.highlights),
        remaining_recommendations=list(verdict_obj.remaining_recommendations),
        score_before=session.initial_audit.overall_score,
        score_after=session.current_audit.overall_score,
        audit_before=session.initial_audit,
        audit_after=session.current_audit,
        changes=list(session.changes),
        turns_used=agent.turns_used,
        usage=usage_dict,
        notes_added=notes_added,
        initial_plan=session.initial_plan,
    )


def review_mix_plan(
    plan: MixPlan,
    analyses: dict[str, TrackAnalysis] | None = None,
    *,
    options: ReviewOptions | None = None,
    model: ai.Model | None = None,
    progress: ProgressCallback | None = None,
    stem_cache_dir: Path | None = None,
    should_cancel: CancelCheck | None = None,
) -> ReviewResult:
    """Wrapper síncrono de `review_mix_plan_async` seguro tanto fora quanto dentro de event loops."""
    coro = review_mix_plan_async(
        plan,
        analyses,
        options=options,
        model=model,
        progress=progress,
        stem_cache_dir=stem_cache_dir,
        should_cancel=should_cancel,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Caso já exista um loop rodando na thread atual, executa em thread isolada com loop próprio
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

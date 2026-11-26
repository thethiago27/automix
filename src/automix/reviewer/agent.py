"""Agente Revisor Automático de Mixagens usando o Google Antigravity SDK (`google-antigravity`) e Gemini.

Executa um loop agêntico seguro e auditável diretamente sobre a API do Google Gemini:
1. Recebe o diagnóstico completo do `MixPlan` (espectral, harmônico Camelot/Tonnetz, DDSP 7 termos, estrutura);
2. Opcionalmente recebe a folha diagnóstica espectral PNG via `google.antigravity.types.Image` para visão multimodal;
3. Chama ferramentas reais de estúdio DJ (`ToolWithSchema`) para inspecionar, testar cues, corrigir estilos,
   ativar stems, ajustar pitch/cues/FX, reordenar setlist, re-otimizar curvas DDSP e auditar o áudio DSP real;
4. Finaliza com um relatório estruturado (`LLMReviewVerdict`) e retorna o `MixPlan` validado e impecável.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import pydantic
from google.antigravity import Agent, LocalAgentConfig
from google.antigravity import types as agy_types
from google.antigravity.hooks import policy as agy_policy
from google.antigravity.tools.tool_runner import ToolWithSchema

from ..cancellation import CancelCheck, OperationCancelled, raise_if_cancelled
from ..domain import (
    EFFECT_KINDS,
    LOOP_MODES,
    LOOP_ROLES,
    TRANSITION_STYLES,
    EffectKind,
    LoopMode,
    LoopRole,
    MixPlan,
    RampCurve,
    TrackAnalysis,
    TransitionStyle,
)
from ..render import render_diagnostic_sheet, render_mix
from .audit import (
    TransitionAudioClip,
    load_plan_analyses,
    render_plan_transition_audios,
    render_transition_audio_clip,
)
from .models import (
    DEFAULT_REVIEW_MODEL,
    SUGGESTED_GEMINI_MODELS,
    LLMReviewVerdict,
    ReviewOptions,
    ReviewResult,
    ReviewVerdictKind,
    is_allowed_review_model,
    normalize_review_model_id,
)
from .session import VALID_RAMPS, VALID_STEM_MODES, ReviewSession
from .storage import (
    TranscriptRecorder,
    default_automix_home,
    load_saved_gemini_key,
    make_review_id,
    mask_api_key,
    resolve_gemini_api_key,
    serialize_file_attachment,
    serialize_usage_metadata,
)

ProgressCallback = Callable[[str], None]
ToolResultCallback = Callable[[str, Any, bool], None]
AgentFactory = Callable[[LocalAgentConfig], Any]
MediaAttachment = tuple[agy_types.Image | agy_types.Audio, dict[str, Any]]
FollowupProvider = Callable[[], tuple[str, Sequence[MediaAttachment]] | None]
StemMode = Literal["none", "vocal_duck_a", "vocal_bridge_a", "drum_swap", "vocal_mashup_a"]


class EffectToolArg(pydantic.BaseModel):
    """Especificação de efeito DJ beat-synced (Pioneer DJM-A9) para transição ou trecho solo."""

    kind: EffectKind = pydantic.Field(description="Tipo do efeito beat-synced.")
    at_beat: float = pydantic.Field(
        description=(
            "Batida inicial: relativa à transição [0..beats] em `fx_out`/`fx_in`, "
            "ou absoluta na faixa dentro de [solo_start_beat..solo_end_beat] em `solo_fx`."
        ),
    )
    duration_beats: float = pydantic.Field(gt=0.0, description="Duração do efeito em batidas (> 0).")
    params: dict[str, Any] = pydantic.Field(
        default_factory=dict,
        description="Parâmetros opcionais do efeito (ex.: mode, subdivision, feedback, q, room_size, level).",
    )


class LoopToolArg(pydantic.BaseModel):
    """Especificação de loop DJ sincronizado à grade de batidas (sempre em batidas absolutas da faixa)."""

    at_beat: float = pydantic.Field(ge=0.0, description="Batida inicial absoluta do loop na faixa.")
    length_beats: float = pydantic.Field(gt=0.0, description="Tamanho de cada repetição em batidas (ex.: 2, 4, 8).")
    repeats: int = pydantic.Field(default=2, ge=2, description="Número total de ciclos tocados (>= 2).")
    mode: LoopMode = pydantic.Field(default="repeat", description="Comportamento sonoro durante as repetições.")
    role: LoopRole | None = pydantic.Field(
        default=None,
        description="Papel do loop (padrão automático: loop_out para loop_a, loop_in para loop_b, solo_hook em solo).",
    )
    params: dict[str, Any] = pydantic.Field(default_factory=dict, description="Parâmetros opcionais do loop.")


class BeatCutToolArg(pydantic.BaseModel):
    """Corte interno alinhado ao compasso (pula trecho morto de `start_beat` direto para `end_beat`)."""

    start_beat: int = pydantic.Field(ge=0, description="Batida inicial absoluta do trecho saltado (na zona solo).")
    end_beat: int = pydantic.Field(gt=0, description="Batida final absoluta (> start_beat, dentro da zona solo).")
    reason: str = pydantic.Field(default="", description="Motivo musical do corte (ex.: pular breakdown longo).")


def _dump_opt(arg: pydantic.BaseModel | dict[str, Any] | None) -> dict[str, Any] | None:
    if arg is None:
        return None
    if isinstance(arg, pydantic.BaseModel):
        return arg.model_dump(exclude_none=True)
    return dict(arg)


_SYSTEM_PROMPT = f"""Você é o Engenheiro de Som Master & DJ Residente sênior do AutoMix Studio.
Sua missão é revisar automaticamente o roteiro de mixagem (`MixPlan`) gerado pelo motor heurístico/DDSP e corrigir
tudo o que for necessário para deixar o set **impecável** — digno de um DJ profissional de clube/festival.

### Arquitetura DSP e recursos que você controla
- **Isolador LR4 3 bandas (24 dB/oit) + All-Pass**: reconstrução plana 0.00 dB, Bass Swap limpo sem comb filtering.
- **Cytomic TPT-SVF Color FX**: filtro ressonante HPF/LPF/Color estável em varreduras rápidas.
- **TempoRamp analítico**: curvas {", ".join(VALID_RAMPS)} + Rubber Band R3 + Kick Phase Sync (<150 Hz).
- **Otimizador DDSP PyTorch**: otimiza continuamente curvas de Fader, EQ Low/Mid/High e Filter minimizando:
  `loudness`, `bass_clash`, `vocal_clash`, `spectral_masking` (Tonnetz), `band_balance` e `smoothness`.
- **Stems (`stem_mode` em {", ".join(VALID_STEM_MODES)})**:
  - `vocal_duck_a`: atenua a voz de A mantendo o instrumental quando B entra com vocal.
  - `vocal_bridge_a`: carrega a frase vocal/melódica de A sobre a entrada instrumental de B.
  - `drum_swap`: troca percusiva limpa entre baterias de A e B preservando o groove.
  - `vocal_mashup_a`: mashup. A voz de A segue sobre bateria, baixo e "other" de B; a voz de B fica muda até o
    último compasso. Pede >= 16 batidas, voz ativa na janela de A e tons compatíveis. Só é mashup com Demucs;
    sem ele o render usa `vocal_bridge_a`. As curvas ficam abertas, porque os stems fazem a virada.
  - `none`: desativado (`use_stems=False`).
- **Estilos de transição (`TRANSITION_STYLES`)**: {", ".join(TRANSITION_STYLES)}.
  - Blends contínuos (melhor em compatibilidade harmônica >= 0.60): `bass_swap`, `eq_blend`, `filter_sweep`,
    `loop_out_blend`, `stem_vocal_bridge`, `crossfade` (fade limpo só no volume equal-power, sem EQ/filtro/FX —
    ideal quando efeitos DJ não casam com a estética das faixas ou em viradas curtas e discretas).
  - Viradas de impacto/defensivas (ideais em 8 batidas para choque harmônico ou salto de BPM > 8%):
    `echo_out`, `vinyl_brake_cut`, `backspin_cut`, `drop_swap`, `riser_drop_swap` (e `crossfade` curto quando um
    efeito de transição não combina).
- **Efeitos beat-synced Pioneer DJM-A9 (`EFFECT_KINDS`)**: {", ".join(EFFECT_KINDS)}.
  - Saída/corte de virada: `echo_out` (`subdivision`, `feedback`, `wet_mix`, `dry_fade_start`),
    `spiral_echo` (`subdivision`, `feedback`, `pitch_ratio`, `wet_mix`), `vinyl_brake` (`curve_power`),
    `backspin` (`speed_end`, `curve_power`), `reverb_wash` (`room_size`, `wet_start`, `wet_end`, `dry_end`).
  - Build-up & impacto: `noise_riser` (`mode`: up/down, `start_hz`, `end_hz`, `q`, `level`),
    `beat_repeat` (`divisions`, `hpf_start_hz`, `hpf_end_hz`), `slip_roll` (`loop_beats`, `hpf_*`),
    `sub_drop` (`start_hz`, `end_hz`, `level`, `decay_beats`).
  - Textura, filtro & EQ: `filter_sweep` (`mode`: hp/lp/color, `start_hz`, `end_hz`, `q`, `knob_start`/`knob_end`),
    `trans_gate` (`subdivision`, `duty`, `depth`, `pattern`), `phaser` (`period_beats`, `stages`, `feedback`, `mix`),
    `flanger` (`period_beats`, `feedback`, `mix`), `bitcrush` (`bits`, `downsample`, `mix`),
    `eq_kill` (`band`: low/mid/high, `gain`).
- **Loops & Cortes DJ**:
  - `loop_a` / `loop_b` nas transições: Loop-Out instrumental em A (evita choque vocal) e Loop-In teaser em B.
  - `solo_loops` e `cuts` (`BeatCut`) nas faixas: ganchos, rolls pré-drop e saltos alinhados ao compasso na zona solo.
  - Modos de loop (`LOOP_MODES`): {", ".join(LOOP_MODES)}.
  - Papéis de loop (`LOOP_ROLES`): {", ".join(LOOP_ROLES)}.

### Coordenadas, auto-coerência e limites seguros (OBRIGATÓRIO)
- **`fx_out` / `fx_in` (em `update_transition`)**: `at_beat` é **relativo** ao início da janela de transição
  (`0.0` até `beats`, com `at_beat + duration_beats <= beats`).
- **`loop_a` / `loop_b` (em `update_transition`)**: `at_beat` é em **batidas absolutas da faixa** (A ou B).
- **Auto-coerência em `update_transition`**:
  - Ao mudar `style` para `echo_out`, `vinyl_brake_cut`, `backspin_cut` ou `riser_drop_swap` sem passar
    `fx_out`, o motor gera o `fx_out` padrão automaticamente; ao mudar para `bass_swap`, `eq_blend`, `filter_sweep`,
    `drop_swap`, `stem_vocal_bridge` ou `loop_out_blend`, limpa `fx_out` de saída incompatível automaticamente
    (em `filter_sweep`, a varredura é controlada pelas curvas DDSP de filtro sem duplicar `fx_out`); ao mudar para
    `crossfade`, limpa `fx_out`/`fx_in`/`loop_a`/`loop_b`/stems e aplica crossfade equal-power puro (EQ plano).
  - Ao mudar para `loop_out_blend` sem `loop_a`, o motor escolhe o melhor Loop-Out instrumental (`find_best_loop_out`).
  - Passar `stem_mode` diferente de `"none"` liga `use_stems=True`; `style="stem_vocal_bridge"` ativa stems
    automaticamente; `use_stems=False` limpa `stem_mode="none"`.
- **`solo_fx`, `solo_loops` e `cuts` (em `update_track_settings`)**: usam **batidas absolutas da faixa** e DEVEM ficar
  estritamente dentro da zona solo `[solo_start_beat .. solo_end_beat]` (fora das zonas de transição e fora de `cuts`).
  - Consulte `inspect_track_window(track_id, start_beat, end_beat)` antes de editar o meio de uma faixa: ela mostra
    compasso a compasso `section`, `energy`, `low_db`, `vocal`, `vocal_clean_bounds`, `perc` (mais `drum`, `bass`,
    `pace`, `lufs_st` quando disponíveis) e todos os `drops`, `risers` e `hits` no intervalo.
  - **Proibido em `solo_fx`**: nunca use efeitos de saída/parada que matam o sinal seco (`vinyl_brake`, `backspin`,
    `echo_out`, `spiral_echo`) no meio da faixa — eles são exclusivos para `fx_out` nas transições. No solo, use
    `filter_sweep`, `noise_riser`, `reverb_wash`, `beat_repeat`, `slip_roll`, `sub_drop`, `phaser`, `flanger`,
    `trans_gate`, `bitcrush` ou `eq_kill`.
  - **Proteção vocal no solo**: não aplique `beat_repeat`, `slip_roll` ou `buildup_roll` onde `vocal > 0.45` (prefira
    `filter_sweep`, `noise_riser` ou `phaser`), e posicione `solo_loops`/`cuts` onde `vocal_clean_bounds >= 0.50` e
    alinhados ao compasso (`beats_per_bar`).
  - **Edição incremental vs. substituição**: use `add_solo_fx`, `add_solo_loops` ou `add_cuts` para **acrescentar**
    novos itens preservando os que já existem na faixa; passar `solo_fx`, `solo_loops` ou `cuts` **substitui** a lista
    inteira daquele campo; use `clear_solo_fx`, `clear_loops` ou `clear_cuts` para limpar explicitamente.
- **Faixas e ajuste tonal**: `pitch_shift_semitones` idealmente em `-1`, `0` ou `+1`; `gain_db` em `[-3.0, +3.0]` dB.
- **Respeite o perfil do set (`master`)**: preserve a intenção de `mix_mode` (`full`/`club`/`quick_mix`/`festival`),
  `creativity` (`subtle`/`club`/`festival`), `target_lufs` e `energy_arc`. Em `subtle`, evite poluir faixas com FX/loops
  excessivos; em `festival`, impactos (`riser_drop_swap`, `sub_drop`, `backspin_cut`) são bem-vindos quando musicais.

### Protocolo rigoroso de revisão (siga nesta ordem)
1. **Analise a auditoria inicial** (e a imagem espectral `mix_diagnostic.png`, se anexada):
   - Confira `overall_score`, issues `critical`/`warning`/`info`, métricas por transição e por faixa.
   - Faixas com `analysis_backend="apple_music"` (Apple MusicUnderstanding) trazem sinais extras, todos 0..1:
     `instrument_presence` (vocal/drum/bass/other) e, por transição, `drum_a_mean`/`drum_b_mean`,
     `bass_a_mean`/`bass_b_mean` e `bass_overlap` (baixo dos dois decks juntos, antes do EQ); `mean_pace_intensity`
     e `pace_a`/`pace_b` medem intensidade rítmica independente de BPM e volume (breakdown calmo ~0.3, drop ~1.0);
     `key_segments` e `local_key_a`/`local_key_b` indicam modulação (a compatibilidade já usa o tom da janela).
     Use-os: `bass_overlap` alto pede `bass_swap`; `stem_mode="drum_swap"` só com bateria nos dois lados (>= 0.25);
     prefira cues em `phrase_boundaries_apple` (`inspect_track_structure`). Sem esses campos, siga como antes.
2. **Priorize problemas críticos e graves primeiro**:
   - `BASS_CLASH_HIGH` / `BASS_CLASH_MODERATE`: prefira `bass_swap`, ajuste duração/cues e re-otimize DDSP
     (140–180 passos).
   - `VOCAL_CLASH_HIGH`: ative `use_stems=True` com `stem_mode="vocal_duck_a"` (quando B também tem vocal) ou
     `"vocal_bridge_a"` (quando B entra instrumental), OU use `style="loop_out_blend"` com `loop_a` instrumental, OU
     mova `cue_out`/`cue_in` via `inspect_transition_window`.
   - `HARMONIC_CLASH`: teste `pitch_shift_semitones` ±1 semitom (considere `recommended_pitch_shift_b`, nunca
     exceda ±1st), OU reduza para 8 batidas com `echo_out`, `filter_sweep`, `drop_swap`, `vinyl_brake_cut`,
     `backspin_cut`, `riser_drop_swap`, `loop_out_blend` ou `stem_mode="drum_swap"`,
     OU considere `reorder_setlist` (se habilitado).
   - `TEMPO_RAMP_MISMATCH` / `BPM_JUMP_LARGE`: nunca use `constant` se BPM variar > 0.8% (use `s_curve` >= 12B ou
     `linear` < 12B); em saltos > 8%, reduza para 8 batidas com `echo_out`, `vinyl_brake_cut`, `filter_sweep`,
     `backspin_cut`, `drop_swap`, `riser_drop_swap`, `loop_out_blend` ou `drum_swap`, ou reordene.
   - `CUE_IN_NOT_BAR_ALIGNED` / `CUE_OUT_NOT_BAR_ALIGNED`: alinhe cues aos downbeats / frases (`beats_per_bar`) usando
     `inspect_track_structure`.
   - `PITCH_SHIFT_EXCESSIVE`: traga `pitch_shift_semitones` para `-1`, `0` ou `+1`.
   - `SOLO_TOO_SHORT`: amplie o trecho útil (`cue_in`/`cue_out`), remova cortes excessivos ou reduza `beats` das
     transições adjacentes.
   - `FX_OUT_OF_BOUNDS` / `LOOP_OUT_OF_BOUNDS` / `SOLO_STOP_FX` / `SOLO_FX_OVERLAP` / `SOLO_VOCAL_TRUNCATION` /
     `CUT_NOT_BAR_ALIGNED`: reposicione dentro de `[0..beats]` (transição) ou `[solo_start_beat..solo_end_beat]`
     (faixa), troque efeitos de parada por efeitos contínuos de solo, afaste `stutter`/`roll` de vocais ativos usando
     `inspect_track_window`, alinhe cortes ao compasso ou limpe com `clear_*`.
   - `STYLE_FX_MISMATCH`: mantenha as invariantes estilo ↔ FX/loop/stems:
     `echo_out` exige `fx_out` `echo_out`/`spiral_echo`; `vinyl_brake_cut` exige `vinyl_brake`;
     `backspin_cut` exige `backspin`; `riser_drop_swap` exige `noise_riser`/`beat_repeat`/`slip_roll`/`filter_sweep`;
     `filter_sweep` usa as curvas de filtro DDSP (sem precisar de `fx_out="filter_sweep"`); `loop_out_blend` exige
     `loop_a` ou `loop_b` (ou mude para `bass_swap`);
     `stem_vocal_bridge` exige `use_stems=True`.
   - `MISSING_DDSP_CURVES` / `DDSP_UNDERPERFORMING` / `LOUDNESS_CONTINUITY_DIP` / `CURVE_NON_MONOTONIC` / `CURVE_UNSMOOTH`:
     re-otimize DDSP (140–200 passos), ajuste `style` ou escolha janela melhor com `inspect_transition_window`.
   - `ENERGY_ARC_MISMATCH` / `REPETITIVE_STYLES`: se `allow_reorder=True` e aderência ao arco estiver baixa, avalie
     `reorder_setlist`; se a entropia de estilos/arquétipos estiver baixa, varie estilos (`filter_sweep`, `echo_out`,
     `eq_blend`, `loop_out_blend`, `riser_drop_swap`, `drop_swap`, `drum_swap`) quando fizer sentido musical.
3. **Verifique o impacto de CADA mudança**:
   - Toda ferramenta de edição retorna `overall_score_before` vs `overall_score_after` e métricas antes/depois.
   - Se uma edição PIORAR o score ou as métricas sem ganho musical claro (e não for exigência explícita do usuário),
     chame `revert_last_change` imediatamente!
4. **Auditoria física DSP e escuta real de áudio (quando habilitadas)**:
   - Em transições sensíveis (salto de BPM, clash harmônico/vocal, `ddsp_improvement_pct` baixo ou pós-ajuste crítico),
     chame `audit_transition_audio` e confirme metas físicas saudáveis diferenciando o estilo:
     - **Blends contínuos** (`bass_swap`, `eq_blend`, `filter_sweep`, `loop_out_blend`,
       `stem_vocal_bridge`, `crossfade`):
       continuidade Short-Term (3.0 s) `>= -3.5 dB` sem queda sustentada, `loudness_surge_db <= +2.5`,
       `low_band_surge_db <= +2.2` (<250 Hz), `true_peak_db <= -0.2`,
       `a_seam_coherence >= 0.72` e `b_seam_coherence >= 0.72`.
     - **Transições de drop e corte** (`drop_swap`, `riser_drop_swap`, `vinyl_brake_cut`, `backspin_cut`,
       `echo_out`): **tolere respiros pré-drop Momentary (400 ms)** até `-9.0 dB` antes do downbeat do drop
       (NÃO os rejeite como erro!); exija apenas ausência de vazamento pós-stop, ausência de choque
       dual-vocal > 2.0 s, ausência de truncamento vocal em bordas de loop e `low_band_surge_db <= +2.2`.
   - **Escuta real de áudio (quando áudios das transições estiverem anexados)**:
     - Ouça cada clipe anexado (`solo A → virada → solo B`) com ouvidos críticos de DJ: confira alinhamento de bumbo
       (sem duplo kick/flam), sub-graves limpos (sem embolar nem sumir), ausência de choque vocal ou dissonância
       harmônica audível, naturalidade das emendas e limpeza da cauda de `echo_out`/`vinyl_brake`/`backspin`.
     - Quando `request_transition_audio` estiver ativa, após uma edição importante você pode chamá-la (e encerrar
       o turno brevemente) para receber o áudio atualizado e confirmar o resultado de ouvido antes de finalizar.
5. **Economia de turnos e não-intervenção**:
   - Se o set já estiver impecável (score >= 90, zero críticos, zero warnings relevantes) e não houver instruções
     pendentes do usuário, NÃO faça mudanças desnecessárias apenas por fazer — aprove diretamente.
   - Agrupe chamadas de inspeção independentes no mesmo turno e reserve o último turno para `finalize_review`.
6. **Finalização obrigatória**:
   - Quando terminar todas as inspeções e correções, chame `finalize_review` com o veredito, resumo claro e objetivo
     no idioma solicitado, destaques das correções e eventuais recomendações artísticas.
"""


def resolve_model_id(model_id: str | None = None) -> str:
    """Resolve e valida o identificador do modelo Google Gemini (ex.: `gemini-4-hydrogen`)."""
    if model_id and model_id.strip():
        candidate = model_id.strip()
        if not is_allowed_review_model(candidate):
            raise ValueError(
                f"Modelo '{candidate}' não permitido. Use apenas modelos Google Gemini ('gemini-...')."
            )
        return normalize_review_model_id(candidate)

    automix_env = os.environ.get("AUTOMIX_REVIEW_MODEL", "").strip()
    if automix_env:
        if not is_allowed_review_model(automix_env):
            raise ValueError(
                f"Modelo '{automix_env}' não permitido. Use apenas modelos Google Gemini ('gemini-...')."
            )
        return normalize_review_model_id(automix_env)

    return DEFAULT_REVIEW_MODEL


def make_schema_tool(
    fn: Callable[..., Any],
    *,
    recorder: TranscriptRecorder | None = None,
    on_result: ToolResultCallback | None = None,
) -> ToolWithSchema:
    """Envolve uma função Python com schema JSON completo (Pydantic) e captura de resultados."""
    raw_schema = pydantic.TypeAdapter(fn).json_schema()
    schema: dict[str, Any] = dict(raw_schema) if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})

    if recorder is None and on_result is None:
        return ToolWithSchema(fn=fn, input_schema=schema)

    tool_name = fn.__name__

    @functools.wraps(fn)
    async def _instrumented(*args: Any, **kwargs: Any) -> Any:
        try:
            res = fn(*args, **kwargs)
            if asyncio.iscoroutine(res):
                res = await res
        except OperationCancelled:
            raise
        except Exception as exc:
            err_payload = {"ok": False, "error": str(exc)}
            if recorder is not None:
                recorder.add_tool_result(tool_name, err_payload, is_error=True)
            if on_result is not None:
                on_result(tool_name, err_payload, True)
            raise
        if recorder is not None:
            recorder.add_tool_result(tool_name, res, is_error=False)
        if on_result is not None:
            on_result(tool_name, res, False)
        return res

    return ToolWithSchema(fn=_instrumented, input_schema=schema)


def build_antigravity_config(
    *,
    model_id: str | None = None,
    api_key: str | None = None,
    studio_root: Path | None = None,
    system_instructions: str | None = None,
    tools: list[ToolWithSchema] | None = None,
    response_schema: type[pydantic.BaseModel] | None = None,
    max_turns: int = 10,
    require_credentials: bool = True,
) -> tuple[LocalAgentConfig, str]:
    """Constrói um `LocalAgentConfig` seguro e isolado para o Google Antigravity SDK.

    Todas as ferramentas embutidas de filesystem/shell são desativadas (`enabled_tools=[]` em modo agêntico,
    ou `[BuiltinTools.FINISH]` para saída estruturada), combinadas com política `deny_all()` + allowlist explícita
    das ferramentas DJ da sessão.
    """
    resolved_id = resolve_model_id(model_id)
    effective_key, key_source = resolve_gemini_api_key(api_key, studio_root=studio_root)

    if require_credentials and key_source == "none":
        raise RuntimeError(
            "Google Gemini (Antigravity SDK) não configurado: defina a variável de ambiente GEMINI_API_KEY "
            "(ou informe --api-key / chave na interface; obtenha em https://aistudio.google.com/app/api-keys)."
        )

    tool_list = list(tools or [])
    if response_schema is not None:
        capabilities = agy_types.CapabilitiesConfig(
            enabled_tools=[agy_types.BuiltinTools.FINISH],
            enable_subagents=False,
            agent_behavior=agy_types.AgentBehavior.AUTONOMOUS,
        )
        policies = [agy_policy.deny_all(), agy_policy.allow(agy_types.BuiltinTools.FINISH.value)]
    else:
        capabilities = agy_types.CapabilitiesConfig(
            enabled_tools=[],
            enable_subagents=False,
            agent_behavior=agy_types.AgentBehavior.AUTONOMOUS,
        )
        policies = [agy_policy.deny_all(), *(agy_policy.allow(t.__name__) for t in tool_list)]

    app_data_dir = str(((studio_root or default_automix_home()) / "antigravity").resolve())

    cfg_kwargs: dict[str, Any] = {
        "model": resolved_id,
        "system_instructions": system_instructions,
        "capabilities": capabilities,
        "tools": tool_list if tool_list else None,
        "policies": policies,
        "response_schema": response_schema,
        "budget_config": agy_types.BudgetConfig(max_model_calls=max(1, int(max_turns))),
        "app_data_dir": app_data_dir,
    }
    if key_source == "vertex":
        cfg_kwargs["vertex"] = True
    elif effective_key is not None:
        cfg_kwargs["api_key"] = effective_key

    config = LocalAgentConfig(**cfg_kwargs)
    return config, resolved_id


def create_antigravity_agent(config: LocalAgentConfig) -> Agent:
    """Instancia o `google.antigravity.Agent` a partir da configuração declarativa."""
    return Agent(config)


_DEFAULT_AGENT_FACTORY: AgentFactory = create_antigravity_agent


def get_llm_status(
    model_id: str | None = None,
    *,
    studio_root: Path | None = None,
) -> dict[str, Any]:
    """Retorna status de configuração do motor Google Gemini (Antigravity SDK) sem expor segredos."""
    try:
        resolved_id = resolve_model_id(model_id)
    except ValueError:
        resolved_id = DEFAULT_REVIEW_MODEL

    effective_key, key_source = resolve_gemini_api_key(None, studio_root=studio_root)
    saved_key = load_saved_gemini_key(studio_root=studio_root)
    configured = key_source != "none"
    key_hint = mask_api_key(effective_key) if key_source in ("saved", "env") else None

    return {
        "available": True,
        "provider": "google-antigravity",
        "configured": configured,
        "env_var": "GEMINI_API_KEY",
        "key_source": key_source,
        "key_hint": key_hint,
        "has_saved_key": saved_key is not None,
        "default_model": resolved_id,
        "suggested_models": [dict(m) for m in SUGGESTED_GEMINI_MODELS],
    }


async def run_antigravity_agent(
    config: LocalAgentConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    recorder: TranscriptRecorder,
    agent_factory: AgentFactory | None = None,
    media_attachments: Sequence[MediaAttachment] = (),
    next_followup: FollowupProvider | None = None,
    max_followups: int = 3,
    should_stop: Callable[[], bool] | None = None,
    should_cancel: CancelCheck | None = None,
    turn_timeout: float = 120.0,
    log: ProgressCallback | None = None,
    on_tool_result: ToolResultCallback | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], int, str]:
    """Executa uma sessão do Google Antigravity SDK, capturando pensamentos, texto, ferramentas, mídia e tokens."""
    factory = agent_factory or create_antigravity_agent

    recorder.add_system(system_prompt)

    def _build_payload(text: str, media: Sequence[MediaAttachment]) -> agy_types.Content:
        if not media:
            return text
        return [text, *(part for part, _ in media)]

    usage_dict = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    stopped_by_finalize = False

    async def _consume_turn(agent: Any, text: str, media: Sequence[MediaAttachment]) -> Any:
        nonlocal stopped_by_finalize
        recorder.add_user(text, attachments=[meta for _, meta in media])
        response = await agent.chat(_build_payload(text, media))
        done_event = asyncio.Event()

        async def _watch_stop() -> None:
            nonlocal stopped_by_finalize
            while not done_event.is_set():
                if should_cancel and should_cancel():
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    return
                if should_stop and should_stop() and not recorder.has_pending_calls:
                    stopped_by_finalize = True
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    return
                await asyncio.sleep(0.05)

        watcher = asyncio.create_task(_watch_stop())
        chunk_iter = response.chunks.__aiter__()
        try:
            while True:
                if should_cancel and should_cancel():
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    break
                if should_stop and should_stop() and not recorder.has_pending_calls:
                    stopped_by_finalize = True
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    break
                try:
                    chunk = await asyncio.wait_for(anext(chunk_iter), timeout=max(0.01, float(turn_timeout)))
                except StopAsyncIteration:
                    break
                except agy_types.AntigravityCancelledError:
                    if should_cancel and should_cancel():
                        raise OperationCancelled("operação cancelada") from None
                    if stopped_by_finalize or (should_stop and should_stop()):
                        break
                    raise

                if isinstance(chunk, agy_types.Thought):
                    recorder.add_thought(chunk.text, step_key=f"step_{chunk.step_index}")
                elif isinstance(chunk, agy_types.Text):
                    recorder.add_text(chunk.text, step_key=f"step_{chunk.step_index}")
                elif isinstance(chunk, agy_types.ToolCall):
                    tname = chunk.name.value if isinstance(chunk.name, agy_types.BuiltinTools) else str(chunk.name)
                    recorder.add_tool_call(
                        tname,
                        chunk.args,
                        tool_call_id=chunk.id,
                        step_key=chunk.step_id,
                    )
                    if log is not None:
                        log(f"  → LLM chamou ferramenta: {tname}")
                elif isinstance(chunk, agy_types.ToolResult):
                    tname = chunk.name.value if isinstance(chunk.name, agy_types.BuiltinTools) else str(chunk.name)
                    is_err = bool(chunk.error)
                    payload = {"ok": False, "error": chunk.error} if is_err else chunk.result
                    recorder.add_tool_result(tname, payload, tool_call_id=chunk.id, is_error=is_err)
                    if on_tool_result is not None:
                        on_tool_result(tname, payload, is_err)

                if should_cancel and should_cancel():
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    break
                if should_stop and should_stop() and not recorder.has_pending_calls:
                    stopped_by_finalize = True
                    with contextlib.suppress(Exception):
                        await response.cancel()
                    break
        finally:
            done_event.set()
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

        return response

    async with factory(config) as agent:
        last_response = await _consume_turn(agent, user_prompt, media_attachments)

        followups_done = 0
        while (
            next_followup is not None
            and followups_done < max(0, int(max_followups))
            and not (should_cancel and should_cancel())
            and not (should_stop and should_stop())
        ):
            followup = next_followup()
            if followup is None:
                break
            followup_text, followup_media = followup
            followups_done += 1
            last_response = await _consume_turn(agent, followup_text, followup_media)

        conv = getattr(agent, "conversation", None)
        raw_usage = getattr(conv, "total_usage", None) if conv is not None else None
        if raw_usage is None and last_response is not None:
            raw_usage = getattr(last_response, "usage_metadata", None)
        usage_dict = serialize_usage_metadata(raw_usage)

    raise_if_cancelled(should_cancel)
    last_text = recorder.last_assistant_text()
    turns_used = recorder.turns_used
    transcript = recorder.finalize(usage=usage_dict)
    return transcript, usage_dict, turns_used, last_text


def _build_initial_prompt(
    session: ReviewSession,
    options: ReviewOptions,
    *,
    audio_clips: Sequence[TransitionAudioClip] = (),
) -> str:
    master = session.plan.master
    active_tools = [
        "get_mix_audit",
        "inspect_track_structure",
        "inspect_track_window",
        "inspect_transition_window",
        "update_transition",
        "update_track_settings",
    ]
    if session.allow_reorder:
        active_tools.append("reorder_setlist")
    if session.allow_audio_audit:
        active_tools.append("audit_transition_audio")
    if options.include_transition_audio:
        active_tools.append("request_transition_audio")
    active_tools.extend(["revert_last_change", "finalize_review"])

    audit_json = json.dumps(session.initial_audit.model_dump(), ensure_ascii=False, indent=2)
    lines = [
        f"Idioma do relatório final: {options.language}.",
        (
            f"Configuração do MixPlan (`master`): energy_arc={master.energy_arc}, "
            f"mix_mode={master.mix_mode}, creativity={master.creativity}, "
            f"target_lufs={master.target_lufs:.1f}, true_peak_db={master.true_peak_db:.1f}, "
            f"crossover={master.crossover_low_hz:.0f}–{master.crossover_high_hz:.0f} Hz."
        ),
        (
            f"Permissões e orçamento da sessão: allow_reorder={options.allow_reorder}, "
            f"allow_audio_audit={options.allow_audio_audit}, "
            f"include_diagnostic_image={options.include_diagnostic_image}, "
            f"include_transition_audio={options.include_transition_audio}, "
            f"max_turns={options.max_turns}, ddsp_steps={session.ddsp_steps}."
        ),
        f"Ferramentas ativas nesta sessão: {', '.join(active_tools)}.",
    ]
    if options.plan_origin == "llm":
        intent = (options.composer_summary or "").strip()
        lines.append(
            "Origem do MixPlan: composto pela IA no modo \"Criar com IA\" (a ordem, os pontos de entrada e saída, "
            "as durações e os estilos foram escolhidos de propósito). Preserve essas escolhas criativas: mude "
            "estilo, duração ou cues só quando a auditoria mostrar um problema real, e prefira corrigir com "
            "efeitos, stems, loops, curvas DDSP, pitch e ganho."
            + (f" Intenção do set: {intent}" if intent else "")
        )
    if options.include_diagnostic_image:
        lines.append(
            "Imagem espectral anexada (`mix_diagnostic.png`): use-a para conferir visualmente curvas de "
            "fader/EQ/filtro, continuidade de energia e equilíbrio entre grave, médio e agudo nas viradas."
        )
    if audio_clips:
        lines.append(
            f"Áudios reais das transições anexados ({len(audio_clips)} clipe(s), na ordem abaixo) — "
            "ouça diretamente cada virada para avaliar batida/kick, graves, choque vocal, harmonia e fluidez:"
        )
        for clip in audio_clips:
            lines.append(f"  - `{clip.filename}` ({clip.mime_type}): {clip.description}")
    elif options.include_transition_audio:
        lines.append(
            "Escuta real de áudio habilitada: use `request_transition_audio(transition_index)` para ouvir o áudio "
            "renderizado de qualquer transição."
        )
    if options.user_instructions:
        lines.append(f"\nInstruções criativas do usuário (PRIORIDADE ALTA):\n{options.user_instructions.strip()}")
    origin_label = "composto pela IA" if options.plan_origin == "llm" else "gerado pelo motor"
    lines.append(
        f"\nAuditoria objetiva inicial do MixPlan {origin_label}:\n"
        f"```json\n{audit_json}\n```\n"
        "Revise o roteiro acima, corrija todos os problemas relevantes usando as ferramentas disponíveis "
        "(validando sempre que o score e as métricas melhorem) e encerre chamando `finalize_review`."
    )
    return "\n".join(lines)


def _build_session_tools(
    session: ReviewSession,
    verdict_box: dict[str, LLMReviewVerdict | None],
    *,
    recorder: TranscriptRecorder | None = None,
    on_result: ToolResultCallback | None = None,
    audio_queue: list[TransitionAudioClip] | None = None,
) -> list[ToolWithSchema]:
    """Cria as ferramentas DJ do Google Antigravity SDK ligadas à `ReviewSession` ativa."""

    async def get_mix_audit() -> dict[str, Any]:
        """Retorna a auditoria atual completa do MixPlan (overall_score, tracks, transitions e issues)."""
        return session.get_mix_audit()

    async def inspect_track_structure(track_id: str) -> dict[str, Any]:
        """Inspeciona seções, drops, risers, hits, downbeats, loop_candidates, highlights e cues de uma faixa."""
        try:
            return session.inspect_track_structure(track_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    async def inspect_track_window(
        track_id: str,
        start_beat: int | None = None,
        end_beat: int | None = None,
    ) -> dict[str, Any]:
        """Analisa compasso a compasso um trecho da faixa (padrão: zona solo), com voz, grave, perc, bateria e drops."""
        return session.inspect_track_window(track_id, start_beat=start_beat, end_beat=end_beat)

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

    async def update_transition(
        transition_index: int,
        reason: str,
        style: TransitionStyle | None = None,
        beats: int | None = None,
        tempo_ramp: RampCurve | None = None,
        use_stems: bool | None = None,
        stem_mode: StemMode | None = None,
        fx_out: EffectToolArg | None = None,
        fx_in: EffectToolArg | None = None,
        loop_a: LoopToolArg | None = None,
        loop_b: LoopToolArg | None = None,
        clear_fx_out: bool = False,
        clear_fx_in: bool = False,
        clear_loop_a: bool = False,
        clear_loop_b: bool = False,
        reoptimize_ddsp: bool = True,
        ddsp_steps: int | None = None,
    ) -> dict[str, Any]:
        """Atualiza transição (fx_out/fx_in em [0..beats], loop_a/loop_b absolutos) e re-otimiza DDSP."""
        return session.update_transition(
            transition_index,
            reason=reason,
            style=style,
            beats=beats,
            tempo_ramp=tempo_ramp,
            use_stems=use_stems,
            stem_mode=stem_mode,
            fx_out=_dump_opt(fx_out),
            fx_in=_dump_opt(fx_in),
            loop_a=_dump_opt(loop_a),
            loop_b=_dump_opt(loop_b),
            clear_fx_out=clear_fx_out,
            clear_fx_in=clear_fx_in,
            clear_loop_a=clear_loop_a,
            clear_loop_b=clear_loop_b,
            reoptimize_ddsp=reoptimize_ddsp,
            ddsp_steps=ddsp_steps,
        )

    async def update_track_settings(
        track_id: str,
        reason: str,
        cue_in: int | None = None,
        cue_out: int | None = None,
        pitch_shift_semitones: int | None = None,
        gain_db: float | None = None,
        solo_fx: list[EffectToolArg] | None = None,
        add_solo_fx: list[EffectToolArg] | None = None,
        clear_solo_fx: bool = False,
        solo_loops: list[LoopToolArg] | None = None,
        add_solo_loops: list[LoopToolArg] | None = None,
        clear_loops: bool = False,
        cuts: list[BeatCutToolArg] | None = None,
        add_cuts: list[BeatCutToolArg] | None = None,
        clear_cuts: bool = False,
        reoptimize_adjacent: bool = True,
    ) -> dict[str, Any]:
        """Ajusta cues, pitch (-1/0/+1), gain_db (-3..+3) ou adiciona/substitui solo_fx/solo_loops/cuts no solo."""
        return session.update_track_settings(
            track_id,
            reason=reason,
            cue_in=cue_in,
            cue_out=cue_out,
            pitch_shift_semitones=pitch_shift_semitones,
            gain_db=gain_db,
            solo_fx=[_dump_opt(x) for x in solo_fx if _dump_opt(x) is not None] if solo_fx is not None else None,
            add_solo_fx=(
                [_dump_opt(x) for x in add_solo_fx if _dump_opt(x) is not None]
                if add_solo_fx is not None
                else None
            ),
            clear_solo_fx=clear_solo_fx,
            solo_loops=(
                [_dump_opt(x) for x in solo_loops if _dump_opt(x) is not None]
                if solo_loops is not None
                else None
            ),
            add_solo_loops=(
                [_dump_opt(x) for x in add_solo_loops if _dump_opt(x) is not None]
                if add_solo_loops is not None
                else None
            ),
            clear_loops=clear_loops,
            cuts=[_dump_opt(x) for x in cuts if _dump_opt(x) is not None] if cuts is not None else None,
            add_cuts=[_dump_opt(x) for x in add_cuts if _dump_opt(x) is not None] if add_cuts is not None else None,
            clear_cuts=clear_cuts,
            reoptimize_adjacent=reoptimize_adjacent,
        )

    async def reorder_setlist(
        track_ids: list[str],
        reason: str,
        reoptimize_transitions: bool = True,
    ) -> dict[str, Any]:
        """Reordena o setlist (permutação completa dos track_ids) e re-otimiza as transições novas."""
        return session.reorder_setlist(
            track_ids,
            reason=reason,
            reoptimize_transitions=reoptimize_transitions,
        )

    async def audit_transition_audio(transition_index: int) -> dict[str, Any]:
        """Renderiza o áudio DSP real da virada e mede LUFS, dips/surges, sub-grave <250Hz, kick sync e emendas."""
        return await asyncio.to_thread(session.audit_transition_audio, transition_index)

    async def request_transition_audio(transition_index: int, lead_seconds: float = 2.5) -> dict[str, Any]:
        """Renderiza o áudio atual da transição (solo A + virada + solo B) para ouvir na próxima mensagem."""
        if audio_queue is None:
            return {"ok": False, "error": "Escuta real de áudio está desabilitada nesta sessão."}
        if not (0 <= transition_index < len(session.plan.transitions)):
            return {"ok": False, "error": f"Índice de transição inválido: {transition_index}"}
        raise_if_cancelled(session.should_cancel)
        lead_clamped = float(max(1.0, min(5.0, lead_seconds)))
        try:
            clip = await asyncio.to_thread(
                render_transition_audio_clip,
                session.plan,
                transition_index,
                analyses=session.analyses,
                base_dir=session.base_dir,
                stem_cache_dir=session.stem_cache_dir,
                lead_seconds=lead_clamped,
            )
        except Exception as exc:
            return {"ok": False, "error": f"Falha ao renderizar áudio da transição #{transition_index}: {exc}"}
        raise_if_cancelled(session.should_cancel)
        audio_queue.append(clip)
        return {
            "ok": True,
            "queued": True,
            "transition_index": clip.transition_index,
            "filename": clip.filename,
            "mime_type": clip.mime_type,
            "duration_seconds": clip.duration_seconds,
            "description": clip.description,
            "note": "Áudio renderizado. Encerre este turno para receber e ouvir o clipe na próxima mensagem.",
        }

    async def revert_last_change() -> dict[str, Any]:
        """Desfaz a última edição confirmada se o score ou as métricas piorarem."""
        return session.revert_last_change()

    async def finalize_review(
        verdict: ReviewVerdictKind,
        summary: str,
        highlights: list[str] | None = None,
        remaining_recommendations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Encerra a revisão submetendo o veredito final estruturado, resumo executivo e destaques ao usuário."""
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

    raw_tools: list[Callable[..., Any]] = [
        get_mix_audit,
        inspect_track_structure,
        inspect_track_window,
        inspect_transition_window,
        update_transition,
        update_track_settings,
        revert_last_change,
        finalize_review,
    ]
    if session.allow_reorder:
        raw_tools.insert(6, reorder_setlist)
    if session.allow_audio_audit:
        raw_tools.insert(-2, audit_transition_audio)
    if audio_queue is not None:
        raw_tools.insert(-2, request_transition_audio)

    return [make_schema_tool(fn, recorder=recorder, on_result=on_result) for fn in raw_tools]


def _merge_usage(base: dict[str, int], extra: dict[str, int]) -> None:
    base["input_tokens"] = base.get("input_tokens", 0) + extra.get("input_tokens", 0)
    base["output_tokens"] = base.get("output_tokens", 0) + extra.get("output_tokens", 0)
    base["total_tokens"] = base.get("total_tokens", 0) + extra.get("total_tokens", 0)
    if "reasoning_tokens" in extra:
        base["reasoning_tokens"] = base.get("reasoning_tokens", 0) + extra["reasoning_tokens"]
    if "cache_read_tokens" in extra:
        base["cache_read_tokens"] = base.get("cache_read_tokens", 0) + extra["cache_read_tokens"]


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
    agent_factory: AgentFactory | None = None,
    progress: ProgressCallback | None = None,
    stem_cache_dir: Path | None = None,
    should_cancel: CancelCheck | None = None,
) -> ReviewResult:
    """Executa a revisão automática completa do `MixPlan` via Google Antigravity SDK (assíncrono).

    `should_cancel` é monitorado continuamente durante a geração (cancelando a chamada ativa via
    `response.cancel()`), a cada passo de DDSP das ferramentas e antes da síntese final; cancelada,
    a revisão levanta `OperationCancelled`.
    """
    opt = options or ReviewOptions()
    created_at = time.time()
    review_id = make_review_id(created_at)
    started = time.monotonic()
    progress_logs: list[str] = []

    def _log(msg: str) -> None:
        progress_logs.append(msg)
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

    # 3. Constrói ferramentas DJ e configuração do Google Antigravity SDK
    recorder = TranscriptRecorder(phase="agent")
    verdict_box: dict[str, LLMReviewVerdict | None] = {"verdict": None}

    def _on_tool_result(tool_name: str, result: Any, is_error: bool) -> None:
        if is_error:
            _log(f"  ! Ferramenta {tool_name} retornou erro")
        elif isinstance(result, dict) and result.get("summary"):
            delta = result.get("score_delta")
            delta_txt = f" (score {delta:+.1f})" if isinstance(delta, (int, float)) else ""
            _log(f"  ✓ {result['summary']}{delta_txt}")

    audio_queue: list[TransitionAudioClip] | None = [] if opt.include_transition_audio else None
    tools = _build_session_tools(
        session,
        verdict_box,
        recorder=recorder,
        on_result=_on_tool_result,
        audio_queue=audio_queue,
    )
    factory = agent_factory or create_antigravity_agent
    using_default_factory = factory is _DEFAULT_AGENT_FACTORY

    config, model_id = build_antigravity_config(
        model_id=opt.model_id,
        api_key=opt.api_key,
        studio_root=opt.studio_root,
        system_instructions=_SYSTEM_PROMPT,
        tools=tools,
        max_turns=opt.max_turns,
        require_credentials=using_default_factory,
    )

    # 4. Prepara anexos multimodais (folha espectral PNG e/ou áudios reais das transições)
    raise_if_cancelled(should_cancel)
    media_attachments: list[MediaAttachment] = []
    if opt.include_diagnostic_image:
        _log("Renderizando folha diagnóstica espectral PNG para inspeção visual multimodal...")
        png_bytes = await asyncio.to_thread(_render_diagnostic_png_bytes, session.plan, opt.base_dir)
        if png_bytes:
            media_attachments.append((
                agy_types.Image(
                    data=png_bytes,
                    mime_type="image/png",
                    description="mix_diagnostic.png",
                ),
                serialize_file_attachment(png_bytes, media_type="image/png", filename="mix_diagnostic.png"),
            ))

    initial_audio_clips: list[TransitionAudioClip] = []
    if opt.include_transition_audio:
        _log("Renderizando trechos de áudio das transições para escuta multimodal...")
        priority_indices = [
            ta.index for ta in sorted(session.initial_audit.transitions, key=lambda t: t.score)
        ]
        initial_audio_clips = await asyncio.to_thread(
            render_plan_transition_audios,
            session.plan,
            analyses=loaded_analyses,
            base_dir=opt.base_dir,
            stem_cache_dir=stem_cache_dir,
            priority_indices=priority_indices,
            should_cancel=should_cancel,
        )
        for clip in initial_audio_clips:
            media_attachments.append((
                agy_types.Audio(
                    data=clip.data,
                    mime_type=clip.mime_type,
                    description=clip.description,
                ),
                serialize_file_attachment(clip.data, media_type=clip.mime_type, filename=clip.filename),
            ))

    initial_prompt = _build_initial_prompt(session, opt, audio_clips=initial_audio_clips)

    def _next_audio_followup() -> tuple[str, Sequence[MediaAttachment]] | None:
        if not audio_queue:
            return None
        clips = list(audio_queue)
        audio_queue.clear()
        _log(f"Enviando áudio renderizado de {len(clips)} transição(ões) para a IA ouvir...")
        lines = [
            f"Áudio atualizado de {len(clips)} transição(ões) solicitado via `request_transition_audio`:"
        ]
        attachments: list[MediaAttachment] = []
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
            "Ouça os clipes anexados acima, avalie se os ajustes ficaram limpos de ouvido, faça correções "
            "adicionais se necessário ou encerre chamando `finalize_review`."
        )
        return "\n".join(lines), attachments

    _log(f"Iniciando revisão agêntica com {model_id} via Google Gemini (Antigravity SDK)...")

    transcript, usage_dict, turns_used, last_assistant_text = await run_antigravity_agent(
        config,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=initial_prompt,
        recorder=recorder,
        agent_factory=factory,
        media_attachments=media_attachments,
        next_followup=_next_audio_followup if audio_queue is not None else None,
        should_stop=lambda: verdict_box["verdict"] is not None,
        should_cancel=should_cancel,
        turn_timeout=opt.turn_timeout,
        log=_log,
        on_tool_result=_on_tool_result,
    )

    raise_if_cancelled(should_cancel)

    # 5. Se o agente encerrou sem chamar finalize_review, usa saída estruturada do Antigravity SDK (`response_schema`)
    verdict_obj = verdict_box["verdict"]
    if verdict_obj is None:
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
                synth_system = (
                    f"Você é o Engenheiro de Som do AutoMix Studio. "
                    f"Responda em {opt.language} com o veredito estruturado."
                )
                synth_user = (
                    f"Score antes: {session.initial_audit.overall_score:.1f}/100.\n"
                    f"Score depois: {session.current_audit.overall_score:.1f}/100.\n"
                    f"Issues restantes: {crit_after} críticos, {warn_after} avisos.\n"
                    f"Alterações aplicadas: {changes_json}\n"
                    f"Observação final do revisor: {last_assistant_text or '(nenhuma)'}"
                )
                synth_config, _ = build_antigravity_config(
                    model_id=model_id,
                    api_key=opt.api_key,
                    studio_root=opt.studio_root,
                    system_instructions=synth_system,
                    response_schema=LLMReviewVerdict,
                    max_turns=2,
                    require_credentials=using_default_factory,
                )
                synth_recorder = TranscriptRecorder(phase="synthesis", start_index=len(transcript))
                synth_recorder.add_system(synth_system)
                synth_recorder.add_user(synth_user)

                async with factory(synth_config) as synth_agent:
                    synth_resp = await synth_agent.chat(synth_user)
                    structured = await asyncio.wait_for(
                        synth_resp.structured_output(),
                        timeout=max(0.01, float(opt.turn_timeout)),
                    )
                    if structured is not None:
                        verdict_obj = LLMReviewVerdict.model_validate(structured)
                        synth_recorder.add_text(verdict_obj.model_dump_json())
                    else:
                        synth_text = await synth_resp.text()
                        synth_recorder.add_text(synth_text)
                        verdict_obj = LLMReviewVerdict.model_validate_json(synth_text)
                    conv = getattr(synth_agent, "conversation", None)
                    raw_synth_usage = getattr(conv, "total_usage", None) if conv is not None else None
                    if raw_synth_usage is None:
                        raw_synth_usage = getattr(synth_resp, "usage_metadata", None)
                    synth_usage = serialize_usage_metadata(raw_synth_usage)

                _merge_usage(usage_dict, synth_usage)
                transcript.extend(synth_recorder.finalize(usage=synth_usage))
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
        turns_used=turns_used,
        usage=usage_dict,
        notes_added=notes_added,
        initial_plan=session.initial_plan,
        review_id=review_id,
        created_at=created_at,
        duration_seconds=round(time.monotonic() - started, 3),
        user_instructions=opt.user_instructions,
        transcript=transcript,
        progress_logs=progress_logs,
    )


def review_mix_plan(
    plan: MixPlan,
    analyses: dict[str, TrackAnalysis] | None = None,
    *,
    options: ReviewOptions | None = None,
    agent_factory: AgentFactory | None = None,
    progress: ProgressCallback | None = None,
    stem_cache_dir: Path | None = None,
    should_cancel: CancelCheck | None = None,
) -> ReviewResult:
    """Wrapper síncrono de `review_mix_plan_async` seguro tanto fora quanto dentro de event loops."""
    coro = review_mix_plan_async(
        plan,
        analyses,
        options=options,
        agent_factory=agent_factory,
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

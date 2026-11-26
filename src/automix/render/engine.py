"""Motor de renderização de áudio studio-grade a partir de `MixPlan`.

Executa:
- Carregamento estéreo 32-bit float + normalização EBU R128 por faixa;
- Pitch-shift harmônico opcional (Rubber Band com preservação de formantes);
- Efeitos DJ sincronizados em regiões solo (`beat_repeat`, `filter_sweep`, `flanger`, etc.);
- Transições com `TempoRamp` contínua + alinhamento sub-ms de kick + stems opcionais +
  Isolador LR4 3-bandas + Cytomic TPT-SVF Color Filter + FX de saída/entrada;
- Master Bus com loudness EBU R128 + Limiter True-Peak 4× oversampled;
- Exportação WAV / FLAC / MP3 / M4A.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from ..analysis import (
    AnalysisBackend,
    analysis_backend_satisfied,
    analysis_matches_audio,
    analyze_track,
    comb_phase_offset,
    kick_onset_envelope,
    load_audio,
    refine_beat_grid,
    separate_stems,
)
from ..domain import (
    AutomationCurves,
    BeatCut,
    BeatGrid,
    EffectSpec,
    LoopSpec,
    MixPlan,
    TempoRamp,
    TrackAnalysis,
    TrackEntry,
    TransitionSpec,
)
from ..dsp import (
    LR4ThreeBandFilter,
    apply_3band_isolator,
    apply_effect_clip,
    apply_isolator_allpass,
    apply_track_effects,
    design_lr4_3band,
    dj_color_filter,
    effect_echo_out,
    ensure_stereo,
    estimate_alignment_lag,
    fit_length,
    measure_lufs,
    measure_true_peak_db,
    normalize_loudness,
    render_loop_clip,
    take_samples,
    tempo_ramp_source_times,
    time_stretch_constant,
    true_peak_limiter,
    warp_to_tempo_ramp,
)
from ..io import find_sidecar_analysis, load_analysis, save_analysis, sidecar_analysis_path

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], None]

POST_FADER_FX_KINDS: frozenset[str] = frozenset({"echo_out", "spiral_echo", "reverb_wash"})
STOP_DECK_FX_KINDS: frozenset[str] = frozenset({"vinyl_brake", "backspin"})

# Contexto extra renderizado antes/depois de cada transição (aquecer filtros, deslocar fase, casar emendas)
_PAD_SECONDS = 0.6
# Após o fim oficial da virada, B segue mais um pouco pelo stretcher em razão 1.0: depois de uma rampa
# o phase vocoder sai com as parciais fora de fase em relação ao original (chega a contrafase) e leva
# de dezenas a centenas de ms em 1.0 para re-travar. O ponto de troca para o solo de B é escolhido
# nessa janela onde a coerência entre as duas versões é máxima.
_RELOCK_MIN_SECONDS = 0.06
_RELOCK_MAX_SECONDS = 0.35
# Aquecimento de estado dos filtros IIR (isolador LR4 / SVF) antes do 1º sample útil
_WARMUP_SECONDS = 0.06
# Janela (meia-largura) e busca máxima da correlação de conteúdo nas emendas solo <-> transição
_MATCH_HALF_SECONDS = 0.12
_MATCH_MAX_LAG_SECONDS = 0.025
_MATCH_MIN_CORRELATION = 0.6
# Crossfade das emendas: mesmo conteúdo dos dois lados; o ganho é compensado pela coerência medida
_SEAM_XFADE_SECONDS = 0.015
# Alinhamento de fase local (pente nos ataques) de cada faixa na janela da transição. Só é aplicado
# quando o pico do pente é inequívoco; em trechos sem kick claro vale a ancoragem global da grade.
_ANCHOR_MAX_OFFSET_SECONDS = 0.035
_ANCHOR_CONTEXT_BEATS = 8
_ANCHOR_MIN_CONFIDENCE = 0.4


@dataclass
class RenderedTransition:
    from_id: str
    to_id: str
    style: str
    audio: np.ndarray            # (2, N) float32
    ramp: TempoRamp
    curves: AutomationCurves
    kick_shift_samples: int
    kick_confidence: float
    # Instante exato (s) na faixa A onde o solo de A deve terminar (conteúdo do 1º sample da transição)
    a_handoff_seconds: float | None = None
    # Instante exato (s) na faixa B onde o solo de B deve recomeçar (conteúdo logo após o último sample)
    b_resume_seconds: float | None = None
    # Amostras finais de `audio` que já são só B em razão 1.0 (depois do fim oficial da virada)
    tail_samples: int = 0
    # Coerência (correlação normalizada) entre as duas versões do áudio em cada emenda
    a_seam_coherence: float = 1.0
    b_seam_coherence: float = 1.0


@dataclass
class TimelinePart:
    """Bloco da linha do tempo final.

    `lead`/`tail` são amostras extras (antes/depois do trecho nominal) com o MESMO conteúdo que o bloco
    vizinho toca naquele instante; a emenda faz crossfade sobre elas sem pular nem repetir áudio.
    """

    audio: np.ndarray
    lead: int = 0
    tail: int = 0
    lead_coherence: float = 1.0
    tail_coherence: float = 1.0

    @property
    def nominal_length(self) -> int:
        return self.audio.shape[1] - self.lead - self.tail


@dataclass
class RenderResult:
    audio: np.ndarray            # (2, N) float32 masterizado
    sr: int
    lufs: float
    true_peak_db: float
    duration_seconds: float
    transitions: list[RenderedTransition]
    transition_offsets: list[tuple[int, int]]  # (sample_start, sample_end) no áudio final
    track_offsets: list[int] = field(default_factory=list)  # amostra inicial de cada faixa no master


def _resolve(path_str: str, base_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p
    return (base_dir / p).resolve()


def _load_track_grid(entry: TrackEntry, audio: np.ndarray, sr: int, base_dir: Path | None) -> BeatGrid:
    """Carrega o BeatGrid salvo no `.analysis.json` se existir; caso contrário, reconstrói ou analisa."""
    if entry.analysis:
        ap = _resolve(entry.analysis, base_dir)
        if ap.exists():
            ana: TrackAnalysis = load_analysis(ap)
            return ana.grid

    # Sem analysis JSON no plano, usa o cache ao lado do áudio (só se for mesmo deste áudio) ou grade regular
    hit = find_sidecar_analysis(_resolve(entry.file, base_dir), verify_legacy=analysis_matches_audio)
    if hit is not None:
        return hit[0].grid

    # Reconstrói grade regular compatível com o BPM do plano se a análise não foi fornecida
    dur = audio.shape[1] / float(sr)
    count = max(entry.cue_out + 8, int(dur * entry.bpm / 60.0) + 4)
    return BeatGrid.regular(bpm=entry.bpm, count=count)


def prepare_deck(
    audio: np.ndarray,
    sr: int,
    entry: TrackEntry,
    grid: BeatGrid,
    region: tuple[float, float] | None = None,
) -> tuple[np.ndarray, BeatGrid]:
    """Prepara uma faixa como "deck": tom transposto uma única vez + grade pronta para beatmatching.

    - O pitch-shift harmônico é aplicado de uma vez só (latência constante e idêntica no solo e nas
      transições, sem emendas entre trechos processados separadamente). Com `region=(t0, t1)` só esse
      intervalo (s) é transposto — útil para audições rápidas de uma única virada;
    - A grade é regularizada e ancorada nos ataques reais do áudio (`refine_beat_grid`).
    """
    deck = ensure_stereo(audio)
    if abs(entry.pitch_shift_semitones) > 1e-4:
        semitones = float(entry.pitch_shift_semitones)
        if region is None:
            deck = time_stretch_constant(deck, sr, speed_ratio=1.0, pitch_shift_semitones=semitones)
        else:
            i0 = max(0, int(np.floor(region[0] * sr)))
            i1 = min(deck.shape[1], int(np.ceil(region[1] * sr)))
            if i1 > i0:
                deck = deck.copy()
                deck[:, i0:i1] = time_stretch_constant(
                    deck[:, i0:i1], sr, speed_ratio=1.0, pitch_shift_semitones=semitones,
                )
    return deck, refine_beat_grid(deck.mean(axis=0), sr, grid)


def _raised_cosine(n: int) -> np.ndarray:
    u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return (0.5 - 0.5 * np.cos(np.pi * u)).astype(np.float32)


def _xfade_pair(n: int, coherence: float) -> tuple[np.ndarray, np.ndarray]:
    """Pesos `(sai, entra)` de crossfade com potência constante para a correlação `coherence` medida.

    coerência 1.0 -> soma de amplitudes 1.0 (mesmo sinal, sem "barriga" de +3 dB);
    coerência 0.0 -> potência constante (versões com fases diferentes, sem buraco de -3 dB).
    """
    fade_in = _raised_cosine(n).astype(np.float64)
    fade_out = 1.0 - fade_in
    c = float(np.clip(coherence, 0.0, 1.0))
    gain = 1.0 / np.sqrt(fade_in**2 + fade_out**2 + 2.0 * c * fade_in * fade_out)
    return (fade_out * gain).astype(np.float32), (fade_in * gain).astype(np.float32)


def _coherence(x: np.ndarray, y: np.ndarray) -> float:
    a = ensure_stereo(x).mean(axis=0).astype(np.float64)
    b = ensure_stereo(y).mean(axis=0).astype(np.float64)
    m = min(len(a), len(b))
    if m < 16:
        return 1.0
    a, b = a[:m] - a[:m].mean(), b[:m] - b[:m].mean()
    den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / den) if den > 1e-12 else 1.0


def assemble_timeline(
    parts: list[TimelinePart],
    sr: int,
    hard_seam_ms: float = 3.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Monta a linha do tempo final a partir de blocos contíguos com emendas sem perda de conteúdo.

    Onde um bloco traz `lead`/`tail`, o crossfade ocorre entre duas versões do mesmo trecho musical
    (nada é pulado ou repetido), com ganho compensado pela coerência medida entre elas. Emendas sem
    sobreposição disponível (caso raro de duas transições coladas) recebem um micro-crossfade
    equal-power de `hard_seam_ms`.
    Retorna `(áudio, spans)` com o intervalo nominal `(início, fim)` de cada bloco no áudio final.
    """
    if not parts:
        return np.zeros((2, 0), dtype=np.float32), []

    hard = max(8, int(round(hard_seam_ms * 1e-3 * sr)))
    nominal = [max(0, p.nominal_length) for p in parts]
    overlaps = [0] * len(parts)
    for k in range(1, len(parts)):
        if parts[k - 1].tail == 0 and parts[k].lead == 0:
            overlaps[k] = min(hard, nominal[k - 1] // 4, nominal[k] // 4)

    starts: list[int] = []
    cursor = 0
    for k in range(len(parts)):
        cursor -= overlaps[k]
        starts.append(cursor)
        cursor += nominal[k]
    total = cursor

    out = np.zeros((2, total), dtype=np.float32)
    spans: list[tuple[int, int]] = []
    for k, part in enumerate(parts):
        x = ensure_stereo(part.audio).astype(np.float32, copy=True)
        n_x = x.shape[1]
        w = np.ones(n_x, dtype=np.float32)
        body_end = n_x - part.tail

        if part.lead > 0:
            w[: part.lead] *= _xfade_pair(part.lead, part.lead_coherence)[1]
        if part.tail > 0:
            w[body_end:] *= _xfade_pair(part.tail, part.tail_coherence)[0]
        if k > 0 and parts[k - 1].tail > 0:
            t = min(parts[k - 1].tail, nominal[k])
            w[part.lead : part.lead + t] *= _xfade_pair(t, parts[k - 1].tail_coherence)[1]
        if k + 1 < len(parts) and parts[k + 1].lead > 0:
            ld = min(parts[k + 1].lead, nominal[k])
            w[body_end - ld : body_end] *= _xfade_pair(ld, parts[k + 1].lead_coherence)[0]
        if overlaps[k] > 1:
            u = np.linspace(0.0, 1.0, overlaps[k], dtype=np.float32)
            w[part.lead : part.lead + overlaps[k]] *= np.sin(0.5 * np.pi * u)
        if k + 1 < len(parts) and overlaps[k + 1] > 1:
            ov = overlaps[k + 1]
            u = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            w[body_end - ov : body_end] *= np.cos(0.5 * np.pi * u)

        dst0 = starts[k] - part.lead
        src0 = max(0, -dst0)
        src1 = min(n_x, total - dst0)
        if src1 > src0:
            out[:, dst0 + src0 : dst0 + src1] += x[:, src0:src1] * w[None, src0:src1]
        spans.append((starts[k], starts[k] + nominal[k]))

    return out, spans


def _apply_solo_loops_to_segment(
    seg: np.ndarray,
    sr: int,
    grid: BeatGrid,
    loops: tuple[LoopSpec, ...] | list[LoopSpec],
    offset_seconds: float,
    protect_lead: int = 0,
    protect_tail: int = 0,
) -> tuple[np.ndarray, list[tuple[float, float, float, float, int]]]:
    """Expande loops solo (`LoopSpec`) dentro de um trecho renderizado, sem cliques e preservando lead/tail.

    Retorna `(áudio_expandido, loops_aplicados)` onde cada item de `loops_aplicados` é
    `(at_beat, end_beat, t0_rel_s, t1_rel_s, extra_samples)` para remapear efeitos solo posteriores.
    """
    if not loops:
        return seg, []
    out = ensure_stereo(seg)
    ordered = sorted(loops, key=lambda lp: lp.at_beat)
    extra_shift = 0
    xfade = max(16, int(round(0.008 * sr)))
    applied: list[tuple[float, float, float, float, int]] = []

    for lp in ordered:
        b0 = float(lp.at_beat)
        b1 = float(lp.at_beat + lp.length_beats)
        t0 = grid.time(b0) - offset_seconds
        t1 = grid.time(b1) - offset_seconds
        i0 = int(round(t0 * sr)) + extra_shift
        i1 = int(round(t1 * sr)) + extra_shift
        n = out.shape[1]
        if i0 < protect_lead or i1 > n - protect_tail or i1 - i0 < 64:
            continue

        slice_audio = out[:, i0:i1].copy()
        looped = render_loop_clip(slice_audio, sr=sr, bpm=grid.bpm, spec=lp)
        head = out[:, :i0]
        tail = out[:, i1:]

        f = min(xfade, head.shape[1] // 2, looped.shape[1] // 4, tail.shape[1] // 2)
        if f > 1:
            w = _raised_cosine(f)[None, :]
            looped[:, :f] = slice_audio[:, :f] * (1.0 - w) + looped[:, :f] * w
            looped[:, -f:] = looped[:, -f:] * (1.0 - w) + slice_audio[:, -f:] * w

        out = np.concatenate([head, looped, tail], axis=1).astype(np.float32)
        delta_samples = looped.shape[1] - (i1 - i0)
        extra_shift += delta_samples
        applied.append((b0, b1, t0, t1, delta_samples))

    return out, applied


def _apply_solo_effects_mapped(
    audio: np.ndarray,
    sr: int,
    grid: BeatGrid,
    effects: tuple[EffectSpec, ...] | list[EffectSpec],
    offset_seconds: float,
    applied_loops: list[tuple[float, float, float, float, int]],
) -> np.ndarray:
    """Aplica efeitos solo após a expansão dos loops, remapeando batidas com precisão de amostra.

    - Um FX sobreposto à subida de um `buildup_roll` (ex.: `noise_riser` terminando em `b1`) estica-se
      continuamente sobre todo o roll expandido, sem ser fatiado nem repetido pelo loop;
    - Um FX que começa no fim do loop (`at_beat >= b1`, ex.: `sub_drop` no downbeat do drop) desloca-se
      por `+extra_samples` e cai cravado na saída do roll.
    """
    if not applied_loops:
        return apply_track_effects(audio, sr, grid, effects, offset_seconds=offset_seconds)

    out = ensure_stereo(audio).copy()
    n = out.shape[1]
    xfade = max(16, int(round(0.010 * sr)))

    for spec in effects:
        b_start = float(spec.at_beat)
        b_end = float(spec.at_beat + spec.duration_beats)
        t0_rel = grid.time(b_start) - offset_seconds
        t1_rel = grid.time(b_end) - offset_seconds

        shift0 = 0.0
        shift1 = 0.0
        for lb0, lb1, lt0, lt1, extra_n in applied_loops:
            span_s = max(1e-9, lt1 - lt0)
            if b_start >= lb1 - 1e-6:
                shift0 += float(extra_n)
            elif b_start > lb0 + 1e-6:
                shift0 += float(extra_n) * float(np.clip((t0_rel - lt0) / span_s, 0.0, 1.0))

            if b_end >= lb1 - 1e-6:
                shift1 += float(extra_n)
            elif b_end > lb0 + 1e-6:
                shift1 += float(extra_n) * float(np.clip((t1_rel - lt0) / span_s, 0.0, 1.0))

        i0 = max(0, int(round(t0_rel * sr + shift0)))
        i1 = min(n, int(round(t1_rel * sr + shift1)))
        if i1 - i0 < 64:
            continue

        seg = out[:, i0:i1].copy()
        processed = apply_effect_clip(seg, sr, grid.bpm, spec)
        proc_len = processed.shape[1]
        main_len = i1 - i0
        main_part = processed[:, :main_len]

        f = min(xfade, main_len // 4)
        if f > 1:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)
            main_part[:, :f] = seg[:, :f] * (1.0 - w[None, :]) + main_part[:, :f] * w[None, :]
            if proc_len == main_len:
                main_part[:, -f:] = main_part[:, -f:] * (1.0 - w[None, :]) + seg[:, -f:] * w[None, :]

        out[:, i0:i1] = main_part
        if proc_len > main_len and i1 < n:
            tail = processed[:, main_len:]
            take = min(tail.shape[1], n - i1)
            out[:, i1 : i1 + take] += tail[:, :take]

    return out


def _stitch_with_xfade(chunks: list[np.ndarray], xfade_samples: int) -> np.ndarray:
    """Concatena blocos de áudio com crossfade equal-power curto nas emendas (cortes internos no compasso)."""
    if not chunks:
        return np.zeros((2, 0), dtype=np.float32)
    cur = ensure_stereo(chunks[0]).copy()
    for nxt_raw in chunks[1:]:
        nxt = ensure_stereo(nxt_raw)
        ov = min(xfade_samples, cur.shape[1] // 4, nxt.shape[1] // 4)
        if ov < 4:
            cur = np.concatenate([cur, nxt], axis=1)
            continue
        u = np.linspace(0.0, 1.0, ov, dtype=np.float32)
        w_out = np.cos(0.5 * np.pi * u)[None, :]
        w_in = np.sin(0.5 * np.pi * u)[None, :]
        blended = cur[:, -ov:] * w_out + nxt[:, :ov] * w_in
        cur = np.concatenate([cur[:, :-ov], blended, nxt[:, ov:]], axis=1)
    return cur.astype(np.float32)


def _render_raw_solo_span(
    deck: np.ndarray,
    sr: int,
    grid: BeatGrid,
    t0: float,
    t1: float,
    crossover: LR4ThreeBandFilter,
    lead: int = 0,
    tail: int = 0,
    fx: tuple | list | None = None,
    loops: tuple[LoopSpec, ...] | list[LoopSpec] | None = None,
) -> np.ndarray:
    warm = int(round(_WARMUP_SECONDS * sr))
    i0 = int(round(t0 * sr)) - lead
    i1 = int(round(t1 * sr)) + tail
    seg = take_samples(deck, i0 - warm, max(0, i1 - i0) + warm)
    seg = apply_isolator_allpass(seg, crossover)[:, warm:]
    offset_s = i0 / float(sr)
    applied_loops: list[tuple[float, float, float, float, int]] = []
    if loops:
        seg, applied_loops = _apply_solo_loops_to_segment(
            seg, sr, grid, loops, offset_seconds=offset_s,
            protect_lead=lead, protect_tail=tail,
        )
    if fx:
        seg = _apply_solo_effects_mapped(seg, sr, grid, fx, offset_seconds=offset_s, applied_loops=applied_loops)
    return seg


def render_solo_part(
    deck: np.ndarray,
    sr: int,
    grid: BeatGrid,
    t0: float,
    t1: float,
    crossover: LR4ThreeBandFilter,
    lead: int = 0,
    tail: int = 0,
    fx: tuple | list | None = None,
    loops: tuple[LoopSpec, ...] | list[LoopSpec] | None = None,
    cuts: tuple[BeatCut, ...] | list[BeatCut] | None = None,
    lead_coherence: float = 1.0,
    tail_coherence: float = 1.0,
) -> TimelinePart:
    """Trecho solo `[t0, t1]` (s) do deck + `lead`/`tail` amostras de contexto para as emendas.

    Suporta efeitos sincronizados (`fx`), repetições criativas (`loops`) e saltos internos no compasso (`cuts`).
    Passa pela mesma resposta de fase do isolador em 1.0 (com estado aquecido), garantindo continuidade
    de fase com a transição vizinha.
    """
    active_cuts: list[BeatCut] = []
    if cuts:
        b_lo = grid.beat(t0)
        b_hi = grid.beat(t1)
        for c in sorted(cuts, key=lambda x: x.start_beat):
            if c.start_beat > b_lo + 0.5 and c.end_beat < b_hi - 0.5:
                active_cuts.append(c)

    if not active_cuts:
        seg = _render_raw_solo_span(deck, sr, grid, t0, t1, crossover, lead=lead, tail=tail, fx=fx, loops=loops)
        return TimelinePart(
            audio=seg, lead=lead, tail=tail, lead_coherence=lead_coherence, tail_coherence=tail_coherence,
        )

    # Divide `[t0, t1]` em sub-trechos mantidos ao redor de cada corte interno
    spans: list[tuple[float, float]] = []
    cur_t = t0
    for c in active_cuts:
        cut_t0 = grid.time(c.start_beat)
        cut_t1 = grid.time(c.end_beat)
        if cut_t0 > cur_t + 0.05:
            spans.append((cur_t, cut_t0))
        cur_t = max(cur_t, cut_t1)
    if t1 > cur_t + 0.05:
        spans.append((cur_t, t1))

    if not spans:
        seg = _render_raw_solo_span(deck, sr, grid, t0, t1, crossover, lead=lead, tail=tail, fx=fx, loops=loops)
        return TimelinePart(
            audio=seg, lead=lead, tail=tail, lead_coherence=lead_coherence, tail_coherence=tail_coherence,
        )

    cut_xf = int(round(0.014 * sr))
    half_xf_s = (cut_xf / 2.0) / float(sr)
    rendered_chunks: list[np.ndarray] = []
    for k, (s0, s1) in enumerate(spans):
        is_first = k == 0
        is_last = k == len(spans) - 1
        # Cada lado do corte inclui meia janela de crossfade para manter o pulso exato no compasso!
        seg_t0 = s0 if is_first else s0 - half_xf_s
        seg_t1 = s1 if is_last else s1 + half_xf_s
        b0, b1 = grid.beat(s0), grid.beat(s1)
        sub_fx = [f for f in (fx or ()) if f.at_beat >= b0 - 0.25 and f.at_beat + f.duration_beats <= b1 + 0.25]
        sub_loops = [
            lp for lp in (loops or ()) if lp.at_beat >= b0 - 0.25 and lp.at_beat + lp.length_beats <= b1 + 0.25
        ]
        chunk = _render_raw_solo_span(
            deck, sr, grid, seg_t0, seg_t1, crossover,
            lead=lead if is_first else 0,
            tail=tail if is_last else 0,
            fx=sub_fx,
            loops=sub_loops,
        )
        rendered_chunks.append(chunk)

    combined = _stitch_with_xfade(rendered_chunks, cut_xf)
    return TimelinePart(
        audio=combined, lead=lead, tail=tail, lead_coherence=lead_coherence, tail_coherence=tail_coherence,
    )


def _local_phase_offset(deck: np.ndarray, sr: int, grid: BeatGrid, b0: float, b1: float) -> float:
    """Desvio de fase (s) da grade nos ataques reais ao redor da janela de batidas `[b0, b1]`."""
    b0 = max(0.0, b0 - _ANCHOR_CONTEXT_BEATS)
    b1 = b1 + _ANCHOR_CONTEXT_BEATS
    margin = 0.5
    t_lo = grid.time(b0) - margin
    t_hi = grid.time(b1) + margin
    seg = take_samples(deck, int(round(t_lo * sr)), int(round((t_hi - t_lo) * sr)))
    env, frame_dt = kick_onset_envelope(seg.mean(axis=0), sr)
    beat_times = grid.times_array(np.arange(int(np.ceil(b0)), int(np.floor(b1)) + 1, dtype=np.float64)) - t_lo
    offset, confidence = comb_phase_offset(env, frame_dt, beat_times, max_offset=_ANCHOR_MAX_OFFSET_SECONDS)
    return offset if confidence >= _ANCHOR_MIN_CONFIDENCE else 0.0


def _warped_phase_offset(warped: np.ndarray, pad: int, ramp: TempoRamp, sr: int) -> tuple[float, float]:
    """Desvio (s) dos ataques do áudio esticado em relação às batidas `ramp.time(k)` da transição."""
    env, frame_dt = kick_onset_envelope(warped.mean(axis=0), sr)
    beat_times = np.asarray(ramp.time(np.arange(0.0, np.floor(ramp.beats) + 1.0)), dtype=np.float64) + pad / float(sr)
    return comb_phase_offset(env, frame_dt, beat_times, max_offset=0.03)


def _stretcher_timing_error(
    grid: BeatGrid, start_beat: float, ramp: TempoRamp, sr: int, pad: int,
) -> tuple[float, float]:
    """Erro de timing (s) que o time-stretcher introduz nesta rampa, medido com um piloto sintético.

    Kicks sintéticos são posicionados exatamente nas batidas da grade e passam pelo MESMO warp
    (mesma curva de velocidade). A diferença entre onde caem na saída e `ramp.time(k)` é a latência
    residual do stretcher para essa trajetória de razão — determinística e independente do conteúdo
    musical (que pode não ter kick claro para medir).
    """
    t_lo = grid.time(start_beat - 4.0) - 1.0
    t_hi = grid.time(start_beat + ramp.beats + 4.0) + 1.0
    i0 = int(np.floor(t_lo * sr))
    pilot = np.zeros((2, int(np.ceil((t_hi - t_lo) * sr)) + 1), dtype=np.float32)
    kt = np.arange(int(0.08 * sr), dtype=np.float64) / sr
    kick = (np.sin(2.0 * np.pi * (60.0 + 120.0 * np.exp(-kt * 60.0)) * kt) * np.exp(-kt * 45.0)).astype(np.float32)
    first, last = int(np.floor(start_beat)) - 4, int(np.ceil(start_beat + ramp.beats)) + 4
    for k in range(first, last + 1):
        j = int(round(grid.time(float(k)) * sr)) - i0
        if 0 <= j and j + len(kick) <= pilot.shape[1]:
            pilot[:, j : j + len(kick)] += kick
    local = grid.shifted(-i0 / float(sr))
    warped = warp_to_tempo_ramp(pilot, sr, local, start_beat=start_beat, ramp=ramp, pad_before=pad, pad_after=pad)
    off_out, conf_out = _warped_phase_offset(warped, pad, ramp, sr)
    env_src, frame_dt = kick_onset_envelope(pilot.mean(axis=0), sr)
    src_beats = local.times_array(start_beat + np.arange(0.0, np.floor(ramp.beats) + 1.0))
    off_src, conf_src = comb_phase_offset(env_src, frame_dt, src_beats, max_offset=0.03)
    confidence = min(conf_out, conf_src)
    if confidence < 0.5:
        return 0.0, confidence
    return off_out - off_src, confidence


def _match_source_position(
    warped: np.ndarray,
    center_idx: int,
    deck: np.ndarray,
    nominal_seconds: float,
    sr: int,
) -> float:
    """Posição exata (s) no deck do conteúdo que está em `warped[center_idx]`.

    O Rubber Band pode deixar alguns ms de latência residual em trechos com razão ≠ 1; a correlação
    de conteúdo ao redor da emenda garante que o solo continue exatamente de onde a transição parou.
    """
    half = int(round(_MATCH_HALF_SECONDS * sr))
    max_lag = int(round(_MATCH_MAX_LAG_SECONDS * sr))
    if center_idx - half < 0 or center_idx + half > warped.shape[1]:
        return nominal_seconds
    reference = warped[:, center_idx - half : center_idx + half]
    i_nom = int(round(nominal_seconds * sr))
    search = take_samples(deck, i_nom - half - max_lag, 2 * half + 2 * max_lag)
    lag, ncc = estimate_alignment_lag(reference, search, max_lag, sr)
    if ncc < _MATCH_MIN_CORRELATION:
        return nominal_seconds
    return (i_nom + lag) / float(sr)


def _choose_b_switch(
    b_full: np.ndarray,
    end_idx: int,
    deck_b: np.ndarray,
    grid_b: BeatGrid,
    start_b: float,
    ramp: TempoRamp,
    end_out_samples: int,
    sr: int,
    xfade: int,
    source_time_offset_s: float = 0.0,
) -> tuple[int, float, float]:
    """Escolhe onde a virada devolve B ao solo: `(amostras_após_o_fim, retomada_s, coerência)`.

    `b_full[end_idx]` é o conteúdo de B no fim oficial da virada (`end_out_samples` na saída da rampa).
    Após o fim, B segue em razão 1.0. Splice no estilo WSOLA: para cada ponto candidato em
    `[_RELOCK_MIN, _RELOCK_MAX]` busca, dentro de ±4 ms do alinhamento de conteúdo, o deslocamento cuja
    forma de onda mais se parece com a de B esticado na janela do crossfade; fica com o melhor par.
    O erro rítmico máximo é a tolerância (inaudível) e a emenda acontece entre formas de onda coerentes.
    """
    lo = int(round(_RELOCK_MIN_SECONDS * sr))
    hi = int(round(_RELOCK_MAX_SECONDS * sr))
    half = int(round(_MATCH_HALF_SECONDS * sr))
    hi = max(lo, min(hi, b_full.shape[1] - end_idx - half - 1))
    # Alinhamento de conteúdo (lag) medido no meio da janela de busca, onde B já está em razão 1.0
    mid = (lo + hi) // 2
    nominal_virt = float(tempo_ramp_source_times(grid_b, start_b, ramp, np.array([(end_out_samples + mid) / sr]))[0])
    nominal = nominal_virt - float(source_time_offset_s)
    mid_src = int(round(_match_source_position(b_full, end_idx + mid, deck_b, nominal, sr) * sr))

    tol = int(round(0.004 * sr))
    win = max(xfade, int(round(0.02 * sr)))
    step = max(1, int(round(0.002 * sr)))
    deck_mono = deck_b.mean(axis=0).astype(np.float64)
    warped_mono = b_full.mean(axis=0).astype(np.float64)
    best_off, best_d, best_c = lo, 0, -2.0
    for off in range(lo, hi + 1, step):
        j = end_idx + off
        ref = warped_mono[j - win : j]
        ref = ref - ref.mean()
        base = mid_src + (off - mid)
        if base - win - tol < 0 or base + tol > len(deck_mono):
            continue
        search = deck_mono[base - win - tol : base + tol]
        corr = signal.correlate(search, ref, mode="valid")
        csum = np.concatenate([[0.0], np.cumsum(search)])
        csq = np.concatenate([[0.0], np.cumsum(search * search)])
        mean_s = (csum[win:] - csum[:-win]) / win
        var_s = (csq[win:] - csq[:-win]) - win * mean_s**2
        den = np.sqrt(np.maximum(var_s, 1e-18) * max(float(np.dot(ref, ref)), 1e-18))
        ncc = corr / den
        k = int(np.argmax(ncc))
        if ncc[k] > best_c + 1e-6:
            best_off, best_d, best_c = off, k - tol, float(ncc[k])
        if best_c >= 0.98:
            break
    resume = (mid_src + (best_off - mid) + best_d) / float(sr)
    return best_off, resume, best_c


def _pad_curve(curve: np.ndarray, warm: int) -> np.ndarray:
    if warm <= 0:
        return curve
    return np.concatenate([np.full(warm, curve[0], dtype=curve.dtype), curve])


def _hold_curve(curve: np.ndarray, extra: int) -> np.ndarray:
    if extra <= 0:
        return curve
    return np.concatenate([curve, np.full(extra, curve[-1], dtype=curve.dtype)])


def _detect_active_vocal_mask(
    vocals: np.ndarray,
    sr: int,
    threshold_db: float = -40.0,
    min_active_s: float = 0.4,
    bridge_gap_s: float = 0.25,
) -> np.ndarray:
    """Detecta segmentos vocais ativos (> -40 dBFS, >= 400 ms) à la Mosaikbox (Sowula & Knees 2024)."""
    n = vocals.shape[1]
    if n < 32:
        return np.zeros(n, dtype=bool)

    hop = max(1, int(round(0.010 * sr)))
    win = max(hop, int(round(0.025 * sr)))
    n_frames = max(1, (n + hop - 1) // hop)
    mono_sq = np.mean(vocals.astype(np.float64) ** 2, axis=0)
    csum = np.concatenate(([0.0], np.cumsum(mono_sq)))
    active_f = np.zeros(n_frames, dtype=bool)
    thresh_lin = 10.0 ** (float(threshold_db) / 10.0)
    for fi in range(n_frames):
        s0 = fi * hop
        s1 = min(n, s0 + win)
        if s1 > s0 and (csum[s1] - csum[s0]) / float(s1 - s0) > thresh_lin:
            active_f[fi] = True

    # Fecha micro-pausas entre sílabas (< bridge_gap_s)
    max_gap = max(0, int(round(bridge_gap_s / 0.010)))
    if max_gap > 0:
        idx = 0
        while idx < n_frames:
            if not active_f[idx]:
                end = idx
                while end < n_frames and not active_f[end]:
                    end += 1
                if idx > 0 and end < n_frames and (end - idx) <= max_gap:
                    active_f[idx:end] = True
                idx = end
            else:
                idx += 1

    # Descarta fragmentos vocais curtos (< min_active_s)
    min_run = max(1, int(round(min_active_s / 0.010)))
    idx = 0
    while idx < n_frames:
        if active_f[idx]:
            end = idx
            while end < n_frames and active_f[end]:
                end += 1
            if (end - idx) < min_run:
                active_f[idx:end] = False
            idx = end
        else:
            idx += 1

    mask = np.zeros(n, dtype=bool)
    for fi in range(n_frames):
        if active_f[fi]:
            mask[fi * hop : min(n, (fi + 1) * hop)] = True
    return mask


def _smooth_gain_envelope(env: np.ndarray, sr: int, smooth_ms: float = 120.0) -> np.ndarray:
    win = max(1, int(round(smooth_ms * 1e-3 * sr)))
    if win <= 1 or len(env) < win:
        return env.astype(np.float32)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(env.astype(np.float64), (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _apply_stem_transition_shaping(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    sr: int,
    stem_mode: str,
    cache_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica modelagem multi-deck por stems (Mosaikbox 2024 / Yeh et al. 2026) com guarda vocal e sem flamming."""
    if stem_mode not in ("vocal_duck_a", "vocal_bridge_a", "drum_swap"):
        return seg_a, seg_b

    n = min(seg_a.shape[1], seg_b.shape[1])
    if n < 32:
        return seg_a, seg_b
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)

    stems_a = separate_stems(seg_a[:, :n], sr=sr, cache_dir=cache_dir)
    stems_b = separate_stems(seg_b[:, :n], sr=sr, cache_dir=cache_dir)

    if stem_mode in ("vocal_duck_a", "vocal_bridge_a"):
        active_a = _detect_active_vocal_mask(stems_a.vocals, sr)
        active_b = _detect_active_vocal_mask(stems_b.vocals, sr)
        overlap_samples = int(np.sum(active_a & active_b))
        max_overlap_samples = int(round(2.0 * sr))

        if stem_mode == "vocal_duck_a":
            voc_a_g = (np.clip(1.0 - u / 0.40, 0.0, 1.0) ** 1.5).astype(np.float32)
            voc_b_g = np.ones(n, dtype=np.float32)
            if overlap_samples > max_overlap_samples or np.any(active_b & (voc_a_g > 0.15)):
                # Atenua o vocal de A assim que o vocal ativo de B entra (sem sobreposição > 2.0 s)
                suppress_a = active_b.astype(np.float32)
                duck_mask = _smooth_gain_envelope(1.0 - suppress_a, sr, smooth_ms=160.0)
                voc_a_g = np.minimum(voc_a_g, duck_mask)
            a_out = stems_a.mix(drums=1.0, bass=1.0, vocals=voc_a_g, other=1.0)
            b_out = stems_b.mix(drums=1.0, bass=1.0, vocals=voc_b_g, other=1.0)
            return a_out, b_out

        # vocal_bridge_a: mantém o vocal principal de A contínuo enquanto instrumentos trocam; evita choque > 2.0 s
        inst_a_g = np.clip(1.0 - u / 0.45, 0.0, 1.0)
        voc_a_g = np.clip(1.0 - np.maximum(0.0, u - 0.35) / 0.50, 0.0, 1.0)
        voc_b_g = np.ones(n, dtype=np.float32)
        if overlap_samples > 0:
            # Enquanto o vocal de A está ativo e audível na ponte, segura o vocal de B e cruza no final
            bridge_active = active_a & (voc_a_g > 0.15)
            if int(np.sum(bridge_active & active_b)) > int(round(0.4 * sr)):
                suppress_b = (bridge_active & (u < 0.78)).astype(np.float32)
                voc_b_g = _smooth_gain_envelope(1.0 - suppress_b, sr, smooth_ms=200.0)
                # Garante que se ainda restasse choque > 1.5s, A cede para B no trecho final
                rem_overlap = active_a & active_b & (voc_a_g > 0.15) & (voc_b_g > 0.15)
                if int(np.sum(rem_overlap)) > int(round(1.5 * sr)):
                    voc_a_g = np.minimum(voc_a_g, _smooth_gain_envelope((u < 0.65).astype(np.float32), sr, 180.0))
        a_out = stems_a.mix(drums=inst_a_g, bass=inst_a_g, vocals=voc_a_g, other=inst_a_g)
        b_out = stems_b.mix(drums=1.0, bass=1.0, vocals=voc_b_g, other=1.0)
        return a_out, b_out

    # drum_swap: entrada escalonada canônica (drums -> bass -> other -> vocals, Yeh et al. 2026) sem flamming
    def _sig(center: float, width_s: float = 0.08) -> np.ndarray:
        dur_s = max(0.25, n / float(sr))
        sharp = float(np.clip(4.4 * dur_s / max(0.02, width_s), 24.0, 120.0))
        arg = np.clip(-sharp * (u.astype(np.float64) - center), -60.0, 60.0)
        return (1.0 / (1.0 + np.exp(arg))).astype(np.float32)

    g_drums_b = _sig(0.25, width_s=0.06)
    g_bass_b = _sig(0.45, width_s=0.06)
    g_other_b = _sig(0.65, width_s=0.20)
    g_voc_b = _sig(0.80, width_s=0.20)

    g_drums_a = 1.0 - g_drums_b
    g_bass_a = 1.0 - g_bass_b
    g_other_a = 1.0 - _sig(0.60, width_s=0.25)
    g_voc_a = 1.0 - _sig(0.68, width_s=0.20)

    # Evita flamming de bumbo duplo (< 140 Hz) enquanto bass_a ainda está presente antes de u=0.45
    drums_b_shaped = stems_b.drums
    if n > 64:
        sos_b2 = signal.butter(2, min(140.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
        drums_b_hp = signal.sosfilt(np.vstack([sos_b2, sos_b2]), stems_b.drums, axis=1).astype(np.float32)
        sub_open = g_bass_b[None, :]
        drums_b_shaped = (drums_b_hp * (1.0 - sub_open) + stems_b.drums * sub_open).astype(np.float32)

    a_out = stems_a.mix(drums=g_drums_a, bass=g_bass_a, vocals=g_voc_a, other=g_other_a)
    b_out = (
        drums_b_shaped * g_drums_b[None, :]
        + stems_b.mix(drums=0.0, bass=g_bass_b, vocals=g_voc_b, other=g_other_b)
    ).astype(np.float32)
    return a_out, b_out


# Mashup (`vocal_mashup_a`): a voz de A por cima do instrumental de B. Base em
# docs/research/2026-11-23-mashups-em-transicoes.md; o que não tem fonte é provisório e deve ser calibrado de ouvido.
# Wierstorf et al. 2017: subir a voz separada em até 6 dB trouxe degradação pequena mas perceptível; 12 dB degradou
# quase sempre. Por isso o ganho da voz não passa de ±6 dB.
_MASHUP_VOCAL_GAIN_LIMIT_DB = 6.0
# De Man et al. 2014: voz principal fica ~−2.7 ± 1.6 LU frente à mix inteira (~−1.0 LU frente só ao instrumental)
_MASHUP_VOCAL_TARGET_OVER_INST_DB = -1.0
_MASHUP_SWAP_RAMP_S = 0.03  # rampa da troca de grave e do fim da voz (provisório: só evita clique)
_MASHUP_SEAM_BLEND_S = 0.03  # crossfade curto na saída do stem de B de volta ao sinal bruto (evita degrau de timbre)
_MASHUP_VOCAL_HPF_HZ = 110.0  # limpa vazamento de bumbo/sub-grave no stem de voz do Demucs
_MASHUP_OTHER_DUCK_DB = 2.5  # abre espaço de 1–3.5 kHz em `other` de B quando a voz de A canta
_MASHUP_VOCAL_ECHO_WET = 0.25  # cauda sutil de eco na saída da voz de A (evita corte seco)


def _hpf_mashup_vocal(vocals: np.ndarray, sr: int, cutoff_hz: float = _MASHUP_VOCAL_HPF_HZ) -> np.ndarray:
    """Passa-altas LR4 fase-zero (24 dB/oit) no stem de voz para remover vazamento de sub-grave/bumbo."""
    if vocals.shape[1] < 32 or cutoff_hz <= 0.0:
        return vocals.astype(np.float32)
    wn = min(max(20.0, float(cutoff_hz)) / (0.5 * float(sr)), 0.45)
    sos = signal.butter(2, wn, btype="highpass", output="sos")
    padlen = 3 * (2 * sos.shape[0] + 1)
    x64 = vocals.astype(np.float64)
    out = signal.sosfiltfilt(sos, x64, axis=-1) if x64.shape[1] > padlen else signal.sosfilt(sos, x64, axis=-1)
    return out.astype(np.float32)


def _duck_presence_band(
    audio: np.ndarray,
    active_env: np.ndarray,
    sr: int,
    duck_db: float = _MASHUP_OTHER_DUCK_DB,
) -> np.ndarray:
    """Atenua suavemente a faixa de presença vocal (1–3.5 kHz) em `other` de B enquanto a voz de A canta."""
    if audio.shape[1] < 64 or duck_db <= 0.0 or not np.any(active_env > 1e-3):
        return audio
    nyq = 0.5 * float(sr)
    lo, hi = 1000.0 / nyq, min(3500.0 / nyq, 0.46)
    if lo >= hi:
        return audio
    sos = signal.butter(2, [lo, hi], btype="bandpass", output="sos")
    padlen = 3 * (2 * sos.shape[0] + 1)
    x64 = audio.astype(np.float64)
    band = signal.sosfiltfilt(sos, x64, axis=-1) if x64.shape[1] > padlen else signal.sosfilt(sos, x64, axis=-1)
    cut_lin = 1.0 - 10.0 ** (-float(duck_db) / 20.0)
    out = x64 - band * (cut_lin * active_env.astype(np.float64))[None, :]
    return out.astype(np.float32)


def _vocal_mashup_gains(
    beat_samples: np.ndarray,
    n: int,
    beats_per_bar: int,
    sr: int,
    voc_gain: float = 1.0,
    *,
    swap_beat: int | None = None,
    active_a: np.ndarray | None = None,
    active_b: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Ganhos por amostra do mashup, posicionados nas batidas (a rampa de andamento já está em `beat_samples`).

    - Compasso de entrada (`[swap_beat - bpb, swap_beat)`): bateria e "other" de A saem e os de B entram
      (equal-power); o grave troca seco em `swap_beat` (1º tempo do 2º compasso, ou o drop de B em viradas
      longas entregando drop), para os dois baixos não soarem juntos;
    - Miolo (`[swap_beat, total_beats - bpb)`): voz de A (com ganho `voc_gain`) sobre bateria, baixo e
      "other" de B; a voz de B fica muda (a menos que A termine de cantar antes e libere o espaço);
    - Último compasso: a voz de A sai e a de B volta antes da emenda com o solo de B. Quando `active_a` e
      `active_b` indicam canto nos dois decks no último compasso, a saída de A fecha antes da subida de B
      para evitar choque dual-vocal.

    `beat_samples[k]` é a amostra da batida `k`, de 0 até o fim da virada. Devolve None quando não cabem
    entrada, miolo e saída.
    """
    total_beats = len(beat_samples) - 1
    bpb = int(beats_per_bar)
    swap_b = bpb if swap_beat is None else int(swap_beat)
    if bpb < 1 or swap_b < bpb or total_beats < swap_b + 2 * bpb or n < 64:
        return None
    s_entry_start = int(np.clip(beat_samples[swap_b - bpb], 0, n - 3))
    s_entry = int(np.clip(beat_samples[swap_b], max(1, s_entry_start + 1), n - 2))
    s_exit = int(np.clip(beat_samples[total_beats - bpb], s_entry + 1, n - 1))
    ramp = max(1, min(int(round(_MASHUP_SWAP_RAMP_S * sr)), max(1, (s_entry - s_entry_start) // 4), (n - s_exit) // 4))
    idx = np.arange(n, dtype=np.float64)

    def _rise(i0: int, i1: int) -> np.ndarray:
        return np.clip((idx - i0) / float(max(1, i1 - i0)), 0.0, 1.0)

    entry = _rise(s_entry_start, s_entry)
    bass_b = _rise(s_entry - ramp, s_entry)

    # Janelas padrão de saída da voz de A e volta da voz de B (último compasso)
    va0, va1 = s_exit, n - ramp
    vb0, vb1 = s_exit, n - ramp

    has_act_a = active_a is not None and len(active_a) == n
    has_act_b = active_b is not None and len(active_b) == n
    a_body_nz = np.flatnonzero(active_a[s_entry : n - ramp]) if has_act_a else np.empty(0, dtype=np.int64)
    if has_act_a and len(a_body_nz) > 0:
        last_a = int(s_entry + a_body_nz[-1])
        # Se a voz de A termina naturalmente antes do fim (pausa >= 250 ms), encerra o fade ali em vez de
        # esperar pelo compasso ou cortar no meio de outra frase
        if last_a < n - ramp - int(round(0.25 * sr)) and last_a >= s_entry + (s_exit - s_entry) // 2:
            va1 = min(n - ramp, last_a + ramp)
            va0 = max(s_entry, last_a - min(int(round(0.15 * sr)), max(ramp, (va1 - s_entry) // 4)))

    a_sings_exit = has_act_a and bool(np.any(active_a[s_exit : min(va1, n - ramp)]))
    b_sings_exit = has_act_b and bool(np.any(active_b[s_exit : n - ramp]))
    if a_sings_exit and b_sings_exit:
        # Evita choque dual-vocal no último compasso: A fecha primeiro, B sobe em seguida
        b_exit_nz = np.flatnonzero(active_b[s_exit : n - ramp])
        b_first = int(s_exit + b_exit_nz[0])
        s_mid = (s_exit + (n - ramp)) // 2
        if s_exit + 4 * ramp <= b_first <= n - ramp - 4 * ramp:
            split = max(s_exit + 2 * ramp, min(b_first, s_mid))
        else:
            split = s_mid
        va0 = s_exit
        va1 = min(va1, split)
        vb0 = max(s_exit, va1)
        vb1 = n - ramp
    elif has_act_a and len(a_body_nz) > 0 and va1 < s_exit:
        # A calou antes do último compasso: libera a voz de B logo depois para evitar vazio
        vb0 = min(s_exit, va1 + ramp)
        vb1 = min(n - ramp, vb0 + max(4 * ramp, (n - s_exit) // 2))

    va1 = max(va0 + 1, min(va1, n - ramp))
    vb1 = max(vb0 + 1, min(vb1, n - ramp))

    exit_a = _rise(va0, va1)
    voc_a = (1.0 + (float(voc_gain) - 1.0) * entry) * np.cos(0.5 * np.pi * exit_a)
    voc_a[idx >= va1] = 0.0
    voc_b = np.sin(0.5 * np.pi * _rise(vb0, vb1))
    voc_b[idx >= vb1] = 1.0
    gains = {
        "inst_a": np.cos(0.5 * np.pi * entry),
        "bass_a": 1.0 - bass_b,
        "inst_b": np.sin(0.5 * np.pi * entry),
        "bass_b": bass_b,
        "voc_a": voc_a,
        "voc_b": voc_b,
    }
    return {name: arr.astype(np.float32) for name, arr in gains.items()}


def _apply_vocal_mashup_shaping(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    sr: int,
    beat_samples: np.ndarray,
    beats_per_bar: int,
    cache_dir: Path | None,
    *,
    n: int | None = None,
    pad_before_a: int = 0,
    pad_before_b: int = 0,
    warm: int = 0,
    bpm: float = 120.0,
    swap_beat: int | None = None,
    vocal_echo_tail: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Mashup por stems: a voz de A sobre o instrumental de B, com a voz de B muda até a saída.

    Aceita trechos com margem (`pad_before_*` antes da batida 0 e sobra depois de `n`) para o Demucs
    não sofrer artefatos de borda nas emendas, e devolve `(deck_a, deck_b, voz_a)` com comprimento
    `warm + n` (incluindo o aquecimento `[:warm]` já separado, sem degrau na entrada do isolador LR4).
    A voz de A sai separada para o render passar pelo mesmo All-Pass do isolador e somá-la depois dos
    faders. Devolve None (fallback para `vocal_bridge_a`) quando a virada não comporta entrada/miolo/saída
    ou quando algum stem veio do separador DSP.
    """
    core_n = int(n) if n is not None else min(seg_a.shape[1] - pad_before_a, seg_b.shape[1] - pad_before_b)
    if core_n < 64:
        return None
    if _vocal_mashup_gains(beat_samples, core_n, beats_per_bar, sr, swap_beat=swap_beat) is None:
        return None

    stems_a = separate_stems(seg_a, sr=sr, cache_dir=cache_dir)
    stems_b = separate_stems(seg_b, sr=sr, cache_dir=cache_dir)
    if stems_a.backend == "dsp" or stems_b.backend == "dsp":
        logger.warning("Mashup sem separação neural (Demucs); a virada usa a ponte vocal.")
        return None

    # Limpa vazamento sub-grave (< 110 Hz) no stem de voz de A ainda com a margem inteira
    voc_a_clean = _hpf_mashup_vocal(stems_a.vocals, sr)

    a0, a1 = int(pad_before_a), int(pad_before_a) + core_n
    b0, b1 = int(pad_before_b), int(pad_before_b) + core_n
    drums_a, bass_a, other_a = stems_a.drums[:, a0:a1], stems_a.bass[:, a0:a1], stems_a.other[:, a0:a1]
    voc_a_seg = voc_a_clean[:, a0:a1]
    drums_b, bass_b, other_b = stems_b.drums[:, b0:b1], stems_b.bass[:, b0:b1], stems_b.other[:, b0:b1]
    voc_b_seg = stems_b.vocals[:, b0:b1]

    active_a = _detect_active_vocal_mask(voc_a_seg, sr)
    active_b = _detect_active_vocal_mask(voc_b_seg, sr)

    # Nivelamento direto da voz ativa de A contra o instrumental de B no miolo:
    # evita estourar a voz quando a saída de A é um breakdown quase a cappella (instrumental de A muito baixo)
    # e mantém o teto de ±6 dB (Wierstorf et al. 2017).
    total_beats = len(beat_samples) - 1
    bpb = int(beats_per_bar)
    swap_b = bpb if swap_beat is None else int(swap_beat)
    s_entry = int(np.clip(beat_samples[swap_b], 0, core_n))
    s_exit = int(np.clip(beat_samples[total_beats - bpb], s_entry, core_n))
    inst_b_body = (drums_b + bass_b + other_b)[:, s_entry:s_exit]
    voc_a_body = voc_a_seg[:, s_entry:s_exit]
    act_body = active_a[s_entry:s_exit]
    if int(np.sum(act_body)) >= int(round(0.45 * sr)):
        lufs_voc_a = measure_lufs(voc_a_body[:, act_body], sr)
    else:
        lufs_voc_a = measure_lufs(voc_a_body, sr)
    lufs_inst_b = measure_lufs(inst_b_body, sr)
    gain_db = 0.0
    if lufs_voc_a > -70.0 and lufs_inst_b > -70.0:
        gain_db = float(
            np.clip(
                (lufs_inst_b + _MASHUP_VOCAL_TARGET_OVER_INST_DB) - lufs_voc_a,
                -_MASHUP_VOCAL_GAIN_LIMIT_DB,
                _MASHUP_VOCAL_GAIN_LIMIT_DB,
            )
        )

    g = _vocal_mashup_gains(
        beat_samples,
        core_n,
        bpb,
        sr,
        voc_gain=10.0 ** (gain_db / 20.0),
        swap_beat=swap_beat,
        active_a=active_a,
        active_b=active_b,
    )
    assert g is not None

    # Abre um leve espaço espectral (1–3.5 kHz, −2.5 dB) apenas em `other` de B enquanto a voz de A canta
    voc_a_audible = (active_a & (g["voc_a"] > 0.15)).astype(np.float32)
    duck_env = _smooth_gain_envelope(voc_a_audible, sr, smooth_ms=140.0) * g["inst_b"]
    other_b_shaped = _duck_presence_band(other_b, duck_env, sr)

    a_core = (
        drums_a * g["inst_a"][None, :] + bass_a * g["bass_a"][None, :] + other_a * g["inst_a"][None, :]
    ).astype(np.float32)
    b_core = (
        drums_b * g["inst_b"][None, :]
        + bass_b * g["bass_b"][None, :]
        + voc_b_seg * g["voc_b"][None, :]
        + other_b_shaped * g["inst_b"][None, :]
    ).astype(np.float32)

    # Emenda suave dos stems recombinados de B de volta ao áudio bruto no fim da transição (evita degrau em `n`)
    blend = min(int(round(_MASHUP_SEAM_BLEND_S * sr)), max(1, (core_n - s_exit) // 4))
    if blend > 1:
        w = np.linspace(0.0, 1.0, blend, dtype=np.float32)[None, :]
        raw_b_tail = ensure_stereo(seg_b)[:, b1 - blend : b1]
        b_core[:, -blend:] = (b_core[:, -blend:] * (1.0 - w) + raw_b_tail * w).astype(np.float32)

    voc_a_core = (voc_a_seg * g["voc_a"][None, :]).astype(np.float32)

    # Cauda sutil de eco ping-pong na saída da voz de A (desaparece antes da emenda com o solo de B)
    if vocal_echo_tail:
        nz_va = np.flatnonzero(g["voc_a"] > 1e-4)
        exit_end = int(nz_va[-1]) + 1 if len(nz_va) > 0 else 0
        beat_s = 60.0 / max(40.0, float(bpm))
        echo_len = min(max(0, exit_end - s_entry), int(round(2.0 * beat_s * sr)))
        echo_start = exit_end - echo_len
        echo_limit = max(exit_end, core_n - int(round(0.15 * sr)))
        if echo_len >= int(round(0.15 * sr)) and echo_limit > echo_start + 32:
            wet = effect_echo_out(
                voc_a_core[:, echo_start:exit_end],
                sr,
                bpm=float(bpm),
                subdivision=0.5,
                feedback=0.32,
                wet_mix=_MASHUP_VOCAL_ECHO_WET,
                dry_fade_start=0.5,
                tone_low_hz=380.0,
                tone_high_hz=3600.0,
                tail_beats=2.0,
                wet_only=True,
            )
            avail = min(wet.shape[1], echo_limit - echo_start)
            if avail > 16:
                tail_seg = wet[:, :avail].copy()
                # Mantém a cauda discreta se a voz de B já estiver voltando
                vb_slice = g["voc_b"][echo_start : echo_start + avail]
                tail_seg *= (1.0 - 0.55 * vb_slice)[None, :]
                fo = min(avail // 2, int(round(0.25 * sr)))
                if fo > 1:
                    tail_seg[:, -fo:] *= np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32))[None, :]
                voc_a_core[:, echo_start : echo_start + avail] += tail_seg

    w_len = max(0, int(warm))
    if w_len == 0:
        return a_core, b_core, voc_a_core

    # Aquecimento `[:warm]` já separado: `a_warm` leva só o instrumental de A (sem degrau de voz no sample `warm`),
    # `voc_a_warm` leva a voz de A contínua para o All-Pass, e `b_warm` é zero para o áudio pré-cue_in de B não
    # vazar pelo isolador LR4 quando `gain_b[0] == 1.0`.
    aw0 = max(0, a0 - w_len)
    a_warm_inst = (stems_a.drums[:, aw0:a0] + stems_a.bass[:, aw0:a0] + stems_a.other[:, aw0:a0]).astype(np.float32)
    voc_a_warm = voc_a_clean[:, aw0:a0].astype(np.float32)
    if a_warm_inst.shape[1] < w_len:
        miss = w_len - a_warm_inst.shape[1]
        a_warm_inst = np.concatenate([np.zeros((2, miss), dtype=np.float32), a_warm_inst], axis=1)
        voc_a_warm = np.concatenate([np.zeros((2, miss), dtype=np.float32), voc_a_warm], axis=1)
    b_warm = np.zeros((2, w_len), dtype=np.float32)
    return (
        np.concatenate([a_warm_inst, a_core], axis=1),
        np.concatenate([b_warm, b_core], axis=1),
        np.concatenate([voc_a_warm, voc_a_core], axis=1),
    )


def _align_loop_slice_to_beat_duration(
    loop_slice: np.ndarray,
    sr: int,
    src_beat_s: float,
    target_beat_s: float,
    length_beats: float,
) -> np.ndarray:
    """Re-alinha o recorte do loop à duração média de batida do trecho alvo para evitar deriva na grade."""
    if src_beat_s <= 1e-6 or target_beat_s <= 1e-6:
        return loop_slice
    rel_diff = abs(src_beat_s - target_beat_s) / target_beat_s
    if rel_diff <= 1e-4:
        return loop_slice
    target_samples = max(64, int(round(length_beats * target_beat_s * sr)))
    if target_samples == loop_slice.shape[1]:
        return loop_slice
    if rel_diff > 0.002:
        speed_ratio = float(np.clip(loop_slice.shape[1] / float(target_samples), 0.5, 2.0))
        stretched = time_stretch_constant(loop_slice, sr, speed_ratio=speed_ratio, high_quality=True)
        return fit_length(stretched, target_samples)
    t_orig = np.linspace(0.0, 1.0, loop_slice.shape[1], dtype=np.float64)
    t_new = np.linspace(0.0, 1.0, target_samples, dtype=np.float64)
    out = np.empty((2, target_samples), dtype=np.float32)
    for ch in range(2):
        out[ch] = np.interp(t_new, t_orig, loop_slice[ch].astype(np.float64)).astype(np.float32)
    return out


def _build_looped_deck_a(
    audio_a: np.ndarray,
    grid_a: BeatGrid,
    start_a: float,
    beats: float,
    loop_spec: LoopSpec,
    sr: int,
) -> np.ndarray:
    """Monta uma cópia virtual do Deck A onde `[start_a, start_a + beats + margem]` repete o loop limpo."""
    src = ensure_stereo(audio_a)
    s_t0 = grid_a.time(loop_spec.at_beat)
    s_t1 = grid_a.time(loop_spec.at_beat + loop_spec.length_beats)
    s_i0 = max(0, int(round(s_t0 * sr)))
    s_i1 = max(s_i0 + 64, int(round(s_t1 * sr)))
    loop_slice = take_samples(src, s_i0, s_i1 - s_i0)

    t_dst0 = grid_a.time(start_a)
    t_dst1 = grid_a.time(start_a + beats)
    dst_i0 = max(0, int(round(t_dst0 * sr)))
    # Estende além do fim da transição (+8 batidas) para alimentar o pad_after do Rubber Band sem silêncio
    dst_i1 = int(round(grid_a.time(start_a + beats + 8.0) * sr))
    needed = max(64, dst_i1 - dst_i0)

    src_beat_s = (s_t1 - s_t0) / max(1e-6, float(loop_spec.length_beats))
    target_beat_s = (t_dst1 - t_dst0) / max(1e-6, float(beats))
    aligned_slice = _align_loop_slice_to_beat_duration(
        loop_slice, sr, src_beat_s, target_beat_s, float(loop_spec.length_beats),
    )
    target_bpm = 60.0 / max(1e-4, target_beat_s)
    looped = render_loop_clip(aligned_slice, sr=sr, bpm=target_bpm, spec=loop_spec, target_samples=needed)

    out_len = max(src.shape[1], dst_i0 + needed)
    out = np.zeros((2, out_len), dtype=np.float32)
    out[:, : src.shape[1]] = src

    xf = min(int(round(0.010 * sr)), dst_i0, needed // 4)
    orig_head = out[:, dst_i0 : dst_i0 + xf].copy() if xf > 1 else None
    out[:, dst_i0 : dst_i0 + needed] = looped[:, :needed]
    if orig_head is not None and xf > 1:
        coh = max(0.0, _coherence(orig_head, out[:, dst_i0 : dst_i0 + xf]))
        w_out, w_in = _xfade_pair(xf, coh)
        out[:, dst_i0 : dst_i0 + xf] = orig_head * w_out[None, :] + out[:, dst_i0 : dst_i0 + xf] * w_in[None, :]
    return out


def _build_looped_deck_b_with_shift(
    audio_b: np.ndarray,
    grid_b: BeatGrid,
    start_b: float,
    beats: float,
    loop_spec: LoopSpec,
    sr: int,
) -> tuple[np.ndarray, float, float, float]:
    """Insere Loop-In Tease no Deck B ANTES da continuação em `start_b + length_beats` sem engolir compassos.

    Retorna `(deck_b_virtual, teaser_beats, extra_beats, delta_seconds)`.
    """
    src = ensure_stereo(audio_b)
    s_t0 = grid_b.time(loop_spec.at_beat)
    s_t1 = grid_b.time(loop_spec.at_beat + loop_spec.length_beats)
    s_i0 = max(0, int(round(s_t0 * sr)))
    s_i1 = max(s_i0 + 64, int(round(s_t1 * sr)))
    loop_slice = take_samples(src, s_i0, s_i1 - s_i0)

    # Libera sempre antes do final da virada para re-travar a fase no áudio real de B
    max_teaser = max(float(loop_spec.length_beats), float(beats) - min(4.0, float(beats) * 0.25))
    teaser_beats = min(float(loop_spec.total_beats), max_teaser)
    extra_beats = max(0.0, teaser_beats - float(loop_spec.length_beats))

    t_dst0 = grid_b.time(start_b)
    t_dst1 = grid_b.time(start_b + teaser_beats)
    t_cont = grid_b.time(start_b + float(loop_spec.length_beats))
    dst_i0 = max(0, int(round(t_dst0 * sr)))
    dst_i1 = max(dst_i0 + 64, int(round(t_dst1 * sr)))
    cont_i0 = max(dst_i0 + 64, int(round(t_cont * sr)))
    needed = max(cont_i0 - dst_i0, dst_i1 - dst_i0)

    src_beat_s = (s_t1 - s_t0) / max(1e-6, float(loop_spec.length_beats))
    target_beat_s = (t_dst1 - t_dst0) / max(1e-6, teaser_beats)
    aligned_slice = _align_loop_slice_to_beat_duration(
        loop_slice, sr, src_beat_s, target_beat_s, float(loop_spec.length_beats),
    )
    target_bpm = 60.0 / max(1e-4, target_beat_s)
    looped = fit_length(
        render_loop_clip(aligned_slice, sr=sr, bpm=target_bpm, spec=loop_spec, target_samples=needed),
        needed,
    ).copy()

    head = src[:, :dst_i0]
    tail_src = src[:, cont_i0:] if cont_i0 < src.shape[1] else np.zeros((2, 0), dtype=np.float32)

    xf = min(int(round(0.010 * sr)), needed // 4)
    if xf > 1 and dst_i0 + xf <= src.shape[1]:
        entry_ref = src[:, dst_i0 : dst_i0 + xf]
        coh_in = max(0.0, _coherence(entry_ref, looped[:, :xf]))
        w_out, w_in = _xfade_pair(xf, coh_in)
        looped[:, :xf] = (entry_ref * w_out[None, :] + looped[:, :xf] * w_in[None, :]).astype(np.float32)

    if xf > 1 and cont_i0 >= xf:
        pre_cont = src[:, cont_i0 - xf : cont_i0]
        coh_exit = max(0.0, _coherence(looped[:, -xf:], pre_cont))
        w_out, w_in = _xfade_pair(xf, coh_exit)
        looped[:, -xf:] = (looped[:, -xf:] * w_out[None, :] + pre_cont * w_in[None, :]).astype(np.float32)
    elif xf > 1 and tail_src.shape[1] >= xf:
        coh_exit = max(0.0, _coherence(looped[:, -xf:], tail_src[:, :xf]))
        w_out, w_in = _xfade_pair(xf, coh_exit)
        looped[:, -xf:] = (looped[:, -xf:] * w_out[None, :] + tail_src[:, :xf] * w_in[None, :]).astype(np.float32)

    out = np.concatenate([head, looped, tail_src], axis=1).astype(np.float32)
    delta_seconds = float((dst_i0 + needed) - cont_i0) / float(sr)
    return out, teaser_beats, extra_beats, delta_seconds


def _build_looped_deck_b(
    audio_b: np.ndarray,
    grid_b: BeatGrid,
    start_b: float,
    beats: float,
    loop_spec: LoopSpec,
    sr: int,
) -> np.ndarray:
    """Monta uma cópia virtual do Deck B com Loop-In Teaser no início da transição sem engolir compassos."""
    out, _, _, _ = _build_looped_deck_b_with_shift(audio_b, grid_b, start_b, beats, loop_spec, sr)
    return out


def _shift_grid_after_loop_b(
    grid_b: BeatGrid,
    start_b: float,
    teaser_beats: float,
    extra_beats: float,
    delta_seconds: float,
) -> BeatGrid:
    """Atualiza os timestamps de `grid_b` após o exit do teaser para acompanhar `tail_src` deslocado."""
    if extra_beats <= 1e-6:
        return grid_b
    b_cut = start_b + teaser_beats
    period = grid_b.period
    n_beats = max(len(grid_b), int(math.ceil(len(grid_b) + extra_beats)) + 4)
    new_times: list[float] = []
    for k in range(n_beats):
        if k < b_cut - 1e-6:
            t = grid_b.time(float(k))
        else:
            t = grid_b.time(float(k) - extra_beats) + delta_seconds
        if new_times and t <= new_times[-1] + 0.1 * period:
            t = new_times[-1] + 0.25 * period
        new_times.append(float(t))
    return BeatGrid(
        times=tuple(new_times),
        downbeats=grid_b.downbeats,
        beats_per_bar=grid_b.beats_per_bar,
    )


def resolve_tempo_scale(bpm_a: float, bpm_b: float) -> float:
    """Fator para alinhar B a A em half-time/double-time sem esticar 2x/0.5x.

    Retorna 0.5 quando B está em dobro do BPM de A (1 batida de A = 2 de B),
    2.0 quando B está na metade do BPM de A (2 batidas de A = 1 de B), ou 1.0.
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return 1.0
    ratio = bpm_b / bpm_a
    if ratio > 1.45:
        return 0.5
    if ratio < 0.68:
        return 2.0
    return 1.0


def _musical_xfade_samples(sr: int, bpm: float, beats: float, max_samples: int) -> int:
    """Duração de envelope musical (1/8 a 1/4 de batida) em amostras com limites seguros."""
    beat_sec = 60.0 / max(20.0, float(bpm))
    sec = float(np.clip(float(beats) * beat_sec, 0.025, 0.300))
    return min(max(16, int(round(sec * sr))), max(0, int(max_samples)))


def _cosine_fade_ramp(n: int) -> np.ndarray:
    """Rampa cosseno levantado (0.0 -> 1.0) com derivada nula nas pontas."""
    return (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32)))).astype(np.float32)


def _apply_insert_fx(
    buf: np.ndarray,
    sr: int,
    avg_bpm: float,
    ramp: TempoRamp,
    fx_spec: EffectSpec,
    n: int,
    n_ext: int,
    stop_deck_after: bool = False,
    return_to_dry_at_end: bool = True,
) -> None:
    """Aplica FX pré-fader (Insert) com envelopes musicais (1/8 a 1/4 de batida) e trava pós-stop."""
    i0 = max(0, min(n - 32, int(round(ramp.time(fx_spec.at_beat) * sr))))
    i1 = max(i0 + 32, min(n, int(round(ramp.time(fx_spec.at_beat + fx_spec.duration_beats) * sr))))
    dry_seg = buf[:, i0:i1].copy()
    fx_chunk = apply_effect_clip(dry_seg, sr, bpm=avg_bpm, spec=fx_spec)
    take = min(fx_chunk.shape[1], n - i0)
    if take <= 0:
        return

    if stop_deck_after:
        # Entrada suave (1/8 batida) e parada definitiva do deck (o próprio efeito já faz o brake/spin fade)
        xf_in = _musical_xfade_samples(sr, avg_bpm, beats=0.125, max_samples=take // 4)
        xf_out = min(int(round(0.012 * sr)), max(2, take // 8))
        buf[:, i0 : i0 + take] = fx_chunk[:, :take]
        if xf_in > 1:
            w_in = _cosine_fade_ramp(xf_in)[None, :]
            buf[:, i0 : i0 + xf_in] = dry_seg[:, :xf_in] * (1.0 - w_in) + buf[:, i0 : i0 + xf_in] * w_in
        if xf_out > 1:
            w_out = (1.0 - _cosine_fade_ramp(xf_out))[None, :]
            buf[:, i0 + take - xf_out : i0 + take] *= w_out
        buf[:, i0 + take : n_ext] = 0.0
        return

    xf_in = _musical_xfade_samples(sr, avg_bpm, beats=0.125, max_samples=take // 4)
    exit_beats = 0.125 if fx_spec.kind == "noise_riser" else 0.25
    xf_out = _musical_xfade_samples(sr, avg_bpm, beats=exit_beats, max_samples=take // 4)
    should_blend_out = return_to_dry_at_end or (i0 + take < n)
    dry_tail = buf[:, i0 + take - xf_out : i0 + take].copy() if (should_blend_out and xf_out > 1) else None
    buf[:, i0 : i0 + take] = fx_chunk[:, :take]
    if xf_in > 1:
        w_in = _cosine_fade_ramp(xf_in)[None, :]
        buf[:, i0 : i0 + xf_in] = dry_seg[:, :xf_in] * (1.0 - w_in) + buf[:, i0 : i0 + xf_in] * w_in
    if dry_tail is not None:
        w_out = _cosine_fade_ramp(xf_out)[None, :]
        buf[:, i0 + take - xf_out : i0 + take] = (
            buf[:, i0 + take - xf_out : i0 + take] * (1.0 - w_out) + dry_tail * w_out
        )


def _accumulate_post_fader_wet(
    post_fader_bus: np.ndarray,
    dry_buf: np.ndarray,
    wet_curve: np.ndarray | None,
    sr: int,
    avg_bpm: float,
    ramp: TempoRamp,
    fx_spec: EffectSpec,
    n: int,
    n_ext: int,
) -> None:
    """Processa send pré-fader isolado em MID+HI (>= 200 Hz) e soma cauda wet no barramento pós-fader.

    Quando `wet_curve` é fornecida, o ganho de envio segue a curva continuamente em `[0, 1]` sem degrau
    de limiar; passe `wet_curve=None` apenas para envio integral não-automatizado.
    """
    i0 = max(0, min(n - 32, int(round(ramp.time(fx_spec.at_beat) * sr))))
    i1 = max(i0 + 32, min(n, int(round(ramp.time(fx_spec.at_beat + fx_spec.duration_beats) * sr))))
    feed = dry_buf[:, i0:i1].copy()
    if wet_curve is not None:
        send_gain = np.clip(wet_curve[i0:i1], 0.0, 1.0).astype(np.float32)
        if float(np.max(send_gain)) <= 0.0:
            return
        feed = (feed * send_gain[None, :]).astype(np.float32)

    raw_tb = float(fx_spec.params.get("tail_beats", 0.0))
    tail_beats = 2.0 if raw_tb <= 0.0 else raw_tb
    fx_params = dict(fx_spec.params)
    fx_params["tail_beats"] = tail_beats
    if fx_spec.kind == "reverb_wash" and float(fx_params.get("tail_seconds", 0.0)) <= 0.0:
        fx_params["tail_seconds"] = tail_beats * (60.0 / max(20.0, float(avg_bpm)))

    wet_spec = EffectSpec(
        kind=fx_spec.kind,
        at_beat=fx_spec.at_beat,
        duration_beats=fx_spec.duration_beats,
        params=fx_params,
    )
    wet = apply_effect_clip(feed, sr, bpm=avg_bpm, spec=wet_spec, wet_only=True)
    take = min(wet.shape[1], n_ext - i0)
    if take <= 0:
        return
    wet_seg = wet[:, :take].copy()
    xf_in = _musical_xfade_samples(sr, avg_bpm, beats=0.125, max_samples=take // 6)
    if xf_in > 1:
        wet_seg[:, :xf_in] *= _cosine_fade_ramp(xf_in)[None, :]
    if i0 + take < n_ext:
        xf_out = _musical_xfade_samples(sr, avg_bpm, beats=0.25, max_samples=take // 4)
        if xf_out > 1:
            wet_seg[:, -xf_out:] *= (1.0 - _cosine_fade_ramp(xf_out))[None, :]
    post_fader_bus[:, i0 : i0 + take] += wet_seg


def _inject_sub_drop_post_fader(
    post_fader_bus: np.ndarray,
    ref_buf: np.ndarray,
    sr: int,
    avg_bpm: float,
    ramp: TempoRamp,
    fx_spec: EffectSpec,
    n: int,
    n_ext: int,
) -> None:
    """Injeta `sub_drop` diretamente no barramento pós-fader com fade-in de 5 ms (sem atenuação de gb)."""
    i0 = max(0, min(n - 32, int(round(ramp.time(fx_spec.at_beat) * sr))))
    i1 = max(i0 + 32, min(n, int(round(ramp.time(fx_spec.at_beat + fx_spec.duration_beats) * sr))))
    sub_wet = apply_effect_clip(ref_buf[:, i0:i1], sr, bpm=avg_bpm, spec=fx_spec, wet_only=True)
    take = min(sub_wet.shape[1], n_ext - i0)
    if take <= 0:
        return
    seg = sub_wet[:, :take].copy()
    xf_in = min(int(round(0.005 * sr)), max(2, take // 8))
    if xf_in > 1:
        seg[:, :xf_in] *= np.linspace(0.0, 1.0, xf_in, dtype=np.float32)[None, :]
    post_fader_bus[:, i0 : i0 + take] += seg


def render_transition(
    audio_a: np.ndarray,
    grid_a: BeatGrid,
    entry_a: TrackEntry,
    audio_b: np.ndarray,
    grid_b: BeatGrid,
    entry_b: TrackEntry,
    spec: TransitionSpec,
    sr: int,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
    stem_cache_dir: Path | None = None,
) -> RenderedTransition:
    """Renderiza uma transição completa entre A e B com beatmatching, loops, EQ LR4, SVF e FX.

    `audio_a`/`audio_b` são decks prontos (`prepare_deck`: tom já transposto) e as grades já devem
    estar regularizadas. A transição começa com A exatamente no andamento original e termina com B
    exatamente no andamento original, e informa onde os solos vizinhos devem cortar
    (`a_handoff_seconds`/`b_resume_seconds`) para emendas sem salto de conteúdo.
    """
    start_a = float(entry_a.cue_out - spec.beats)
    start_b = float(entry_b.cue_in)
    beats = float(spec.beats)

    b_scale = resolve_tempo_scale(grid_a.local_bpm(start_a), grid_b.local_bpm(start_b))
    if b_scale == 0.5 and (len(grid_b) < 4 or start_b + 2.0 * beats > float(entry_b.cue_out) + 1e-6):
        b_scale = 1.0
    b_span_beats = beats / b_scale

    # 1. Fase local de cada faixa ancorada nos ataques reais da janela da virada (kicks de A e B juntos)
    grid_a = grid_a.shifted(_local_phase_offset(audio_a, sr, grid_a, start_a, start_a + beats))
    grid_b = grid_b.shifted(_local_phase_offset(audio_b, sr, grid_b, start_b, start_b + b_span_beats))

    # 1b. Loops de transição (Loop-Out no Deck A / Loop-In Teaser no Deck B) construídos antes do warp
    deck_a_src = (
        _build_looped_deck_a(audio_a, grid_a, start_a, beats, spec.loop_a, sr)
        if spec.loop_a is not None
        else audio_a
    )
    loop_b_delta_s = 0.0
    if spec.loop_b is not None:
        deck_b_src, loop_b_teaser_beats, loop_b_extra_beats, loop_b_delta_s = _build_looped_deck_b_with_shift(
            audio_b, grid_b, start_b, b_span_beats, spec.loop_b, sr,
        )
        grid_b_src = _shift_grid_after_loop_b(
            grid_b, start_b, loop_b_teaser_beats, loop_b_extra_beats, loop_b_delta_s,
        )
    else:
        deck_b_src = audio_b
        grid_b_src = grid_b

    # Re-escala grade efetiva de B quando half-time/double-time está ativo
    if b_scale == 0.5:
        phase = int(round(start_b)) % 2
        grid_b_eff = grid_b_src.half_tempo(phase=phase)
        start_b_eff = (start_b - phase) / 2.0
    elif b_scale == 2.0:
        grid_b_eff = grid_b_src.double_tempo()
        start_b_eff = start_b * 2.0
    else:
        grid_b_eff = grid_b_src
        start_b_eff = start_b

    # 2. Rampa de BPM ancorada no andamento LOCAL real das duas pontas (velocidade 1.0 nas emendas)
    ramp = TempoRamp(
        bpm_start=grid_a.local_bpm(start_a),
        bpm_end=grid_b_eff.local_bpm(start_b_eff + beats - 1.0),
        beats=beats,
        curve=spec.tempo_ramp,
    )
    n = max(1, int(round(ramp.duration * sr)))
    pad = int(round(_PAD_SECONDS * sr))
    warm = int(round(_WARMUP_SECONDS * sr))

    # 3. Beatmatching: warp com contexto antes/depois (sem bordas silenciosas do stretcher)
    a_full = warp_to_tempo_ramp(deck_a_src, sr, grid_a, start_beat=start_a, ramp=ramp, pad_before=pad, pad_after=pad)
    b_full = warp_to_tempo_ramp(
        deck_b_src, sr, grid_b_eff, start_beat=start_b_eff, ramp=ramp, pad_before=pad, pad_after=pad,
    )

    # 4. Compensa a latência residual do time-stretcher, que varia com a razão de velocidade
    max_shift = max(0, min(int(round(0.030 * sr)), pad - warm))
    lat_a, conf_a = _stretcher_timing_error(grid_a, start_a, ramp, sr, pad)
    lat_b, conf_b = _stretcher_timing_error(grid_b_eff, start_b_eff, ramp, sr, pad)
    kick_conf = min(conf_a, conf_b)
    kick_shift = int(np.clip(int(round((lat_a - lat_b) * sr)), -max_shift, max_shift))

    # 5. Pontos exatos de emenda com os solos (conteúdo de A no 1º sample; de B logo após o último).
    xf = int(round(_SEAM_XFADE_SECONDS * sr))
    if spec.loop_a is not None:
        a_handoff = _match_source_position(a_full, pad, deck_a_src, grid_a.time(start_a), sr)
        a_coherence = _coherence(
            a_full[:, pad - xf : pad],
            take_samples(audio_a, int(round(a_handoff * sr)) - xf, xf),
        )
    else:
        a_handoff = _match_source_position(a_full, pad, audio_a, grid_a.time(start_a), sr)
        a_coherence = _coherence(
            a_full[:, pad : pad + xf], take_samples(audio_a, int(round(a_handoff * sr)), xf),
        )
    relock, b_resume, b_coherence = _choose_b_switch(
        b_full,
        pad - kick_shift + n,
        audio_b,
        grid_b_eff,
        start_b_eff,
        ramp,
        n - kick_shift,
        sr,
        xf,
        source_time_offset_s=loop_b_delta_s,
    )
    n_ext = n + relock

    a_sel = a_full[:, pad - warm : pad + n_ext]
    b_sel = b_full[:, pad - kick_shift - warm : pad - kick_shift + n_ext]

    # 6. Modelagem por stems (quando ativado).
    # No mashup passamos margem antes/depois para o Demucs (sem artefatos de borda) e devolvemos `warm + n`
    # já separado; a voz de A (`mashup_vocal_w`) passa pelo mesmo All-Pass do isolador e entra depois dos faders.
    mashup_vocal_w: np.ndarray | None = None
    if spec.use_stems and spec.stem_mode != "none":
        seg_a, seg_b = a_sel[:, warm : warm + n], b_sel[:, warm : warm + n]
        mashup = None
        # Vinil e backspin param o deck A inteiro; a voz do mashup passa por fora dele e continuaria tocando
        stops_deck_a = spec.fx_out is not None and spec.fx_out.kind in STOP_DECK_FX_KINDS
        if spec.stem_mode == "vocal_mashup_a" and not stops_deck_a:
            beat_samples = np.round(
                np.asarray(ramp.time(np.arange(spec.beats + 1, dtype=np.float64))) * sr
            ).astype(np.int64)
            b_origin = pad - kick_shift
            a_ctx0, a_ctx1 = 0, min(a_full.shape[1], pad + n + pad)
            b_ctx0, b_ctx1 = 0, min(b_full.shape[1], b_origin + n + pad)
            raw_swap = spec.metrics.get("mashup_swap_beat")
            swap_b = int(round(raw_swap)) if raw_swap is not None else None
            mashup = _apply_vocal_mashup_shaping(
                a_full[:, a_ctx0:a_ctx1],
                b_full[:, b_ctx0:b_ctx1],
                sr,
                beat_samples,
                max(1, grid_a.beats_per_bar),
                stem_cache_dir,
                n=n,
                pad_before_a=pad - a_ctx0,
                pad_before_b=b_origin - b_ctx0,
                warm=warm,
                bpm=0.5 * (ramp.bpm_start + ramp.bpm_end),
                swap_beat=swap_b,
            )
        if mashup is not None:
            core_a_w, core_b_w, mashup_vocal_w = mashup
            a_sel = np.concatenate([ensure_stereo(core_a_w)[:, : warm + n], a_sel[:, warm + n :]], axis=1)
            b_sel = np.concatenate([ensure_stereo(core_b_w)[:, : warm + n], b_sel[:, warm + n :]], axis=1)
        else:
            mode = "vocal_bridge_a" if spec.stem_mode == "vocal_mashup_a" else spec.stem_mode
            core_a, core_b = _apply_stem_transition_shaping(seg_a, seg_b, sr, mode, stem_cache_dir)
            a_sel = np.concatenate([a_sel[:, :warm], ensure_stereo(core_a)[:, :n], a_sel[:, warm + n :]], axis=1)
            b_sel = np.concatenate([b_sel[:, :warm], ensure_stereo(core_b)[:, :n], b_sel[:, warm + n :]], axis=1)

    # 7. Curvas de automação (DDSP / ML ou template equal-power)
    curves = spec.curves or AutomationCurves.equal_power(33)
    crossover = design_lr4_3band(sr, low_hz=low_hz, high_hz=high_hz)

    def _curve(name: str) -> np.ndarray:
        return _pad_curve(_hold_curve(curves.sample_curve(name, n), relock), warm)

    # Isolador EQ de 3 bandas LR4 + All-Pass, com estado aquecido pelo áudio anterior à virada
    a_eq = apply_3band_isolator(
        a_sel, sr, g_low=_curve("eq_a_low"), g_mid=_curve("eq_a_mid"), g_high=_curve("eq_a_high"), crossover=crossover,
    )
    b_eq = apply_3band_isolator(
        b_sel, sr, g_low=_curve("eq_b_low"), g_mid=_curve("eq_b_mid"), g_high=_curve("eq_b_high"), crossover=crossover,
    )
    # Voz do mashup alinhada em fase com o isolador (e com o solo de A) via All-Pass idêntico
    mashup_vocal = (
        apply_isolator_allpass(ensure_stereo(mashup_vocal_w), crossover)[:, warm : warm + n]
        if mashup_vocal_w is not None
        else None
    )

    # Filtro ressonante DJ Color FX (Cytomic TPT-SVF) — ignora knob DDSP no deck se já houver insert filter_sweep
    has_insert_flt_a = spec.fx_out is not None and spec.fx_out.kind == "filter_sweep"
    has_insert_flt_b = spec.fx_in is not None and spec.fx_in.kind == "filter_sweep"
    a_flt = (
        a_eq[:, warm:].copy()
        if has_insert_flt_a
        else dj_color_filter(a_eq, sr, _curve("filter_a_knob"))[:, warm:]
    )
    b_flt = (
        b_eq[:, warm:].copy()
        if has_insert_flt_b
        else dj_color_filter(b_eq, sr, _curve("filter_b_knob"))[:, warm:]
    )

    # 8. Roteamento estrito Pré-Fader (Insert / Stop-Deck) vs Pós-Fader (Caudas Echo/Reverb/Spiral e Sub-Drop)
    avg_bpm = 0.5 * (ramp.bpm_start + ramp.bpm_end)
    fx_a_wet = _hold_curve(curves.sample_curve("fx_a_wet", n), relock)
    fx_b_wet = _hold_curve(curves.sample_curve("fx_b_wet", n), relock)
    # Sem degrau lógico em 0.05: usa a curva continuamente quando existir automação wet;
    # somente quando o plano não traz curva wet (ex.: curves=None ou curva toda zerada de template) usa envio 1.0.
    wet_send_a = fx_a_wet if (spec.curves is not None and float(np.max(fx_a_wet)) > 0.0) else None
    wet_send_b = fx_b_wet if (spec.curves is not None and float(np.max(fx_b_wet)) > 0.0) else None
    post_fader_bus = np.zeros((2, n_ext), dtype=np.float32)

    if spec.fx_out is not None:
        if spec.fx_out.kind in POST_FADER_FX_KINDS:
            _accumulate_post_fader_wet(
                post_fader_bus, a_flt, wet_send_a, sr, avg_bpm, ramp, spec.fx_out, n, n_ext,
            )
        else:
            # Deck A sai para gain_a=0 ao fim da virada: não puxa seco de volta se fx_out termina na borda final
            _apply_insert_fx(
                a_flt, sr, avg_bpm, ramp, spec.fx_out, n, n_ext,
                stop_deck_after=(spec.fx_out.kind in STOP_DECK_FX_KINDS),
                return_to_dry_at_end=(spec.fx_out.at_beat + spec.fx_out.duration_beats < float(spec.beats) - 0.05),
            )

    if spec.fx_in is not None:
        if spec.fx_in.kind in POST_FADER_FX_KINDS:
            _accumulate_post_fader_wet(
                post_fader_bus, b_flt, wet_send_b, sr, avg_bpm, ramp, spec.fx_in, n, n_ext,
            )
        elif spec.fx_in.kind == "sub_drop":
            _inject_sub_drop_post_fader(
                post_fader_bus, b_flt, sr, avg_bpm, ramp, spec.fx_in, n, n_ext,
            )
        else:
            _apply_insert_fx(
                b_flt, sr, avg_bpm, ramp, spec.fx_in, n, n_ext,
                stop_deck_after=False,
                return_to_dry_at_end=True,
            )

    # 9. Faders finais sample-accurate + soma do barramento Pós-Fader (caudas intactas mesmo com ga == 0.0)
    ga = _hold_curve(curves.sample_curve("gain_a", n), relock)[None, :]
    gb = _hold_curve(curves.sample_curve("gain_b", n), relock)[None, :]
    mixed = (a_flt * ga + b_flt * gb + post_fader_bus).astype(np.float32)
    if mashup_vocal is not None:
        mixed[:, : mashup_vocal.shape[1]] += mashup_vocal

    return RenderedTransition(
        from_id=spec.from_id,
        to_id=spec.to_id,
        style=spec.style,
        audio=mixed,
        ramp=ramp,
        curves=curves,
        kick_shift_samples=kick_shift,
        kick_confidence=kick_conf,
        a_handoff_seconds=a_handoff,
        b_resume_seconds=b_resume,
        tail_samples=relock,
        a_seam_coherence=a_coherence,
        b_seam_coherence=b_coherence,
    )


def render_mix(
    plan: MixPlan,
    base_dir: Path | None = None,
    stem_cache_dir: Path | None = Path(".automix-cache/stems"),
    progress: ProgressCallback | None = None,
) -> RenderResult:
    """Renderiza um `MixPlan` completo em áudio estéreo masterizado."""
    plan.validate()
    sr = plan.master.sample_rate
    target_lufs = plan.master.target_lufs
    n_tracks = len(plan.tracks)

    def _log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    # Carrega, normaliza loudness, aplica ganho/pitch-shift global e prepara a grade de cada deck
    loaded_audio: list[np.ndarray] = []
    loaded_grids: list[BeatGrid] = []

    for idx, entry in enumerate(plan.tracks):
        _log(f"[{idx + 1}/{n_tracks}] Carregando e normalizando {Path(entry.file).name}...")
        audio, _ = load_audio(_resolve(entry.file, base_dir), sr=sr)
        grid = _load_track_grid(entry, audio, sr, base_dir)
        audio, _ = normalize_loudness(audio, sr, target_lufs=target_lufs)
        if abs(entry.gain_db) > 1e-4:
            audio = (audio * np.float32(10.0 ** (entry.gain_db / 20.0))).astype(np.float32)
        audio, grid = prepare_deck(audio, sr, entry, grid)
        loaded_audio.append(audio)
        loaded_grids.append(grid)

    # Transições primeiro: elas definem os pontos exatos de corte dos solos vizinhos
    rendered_transitions: list[RenderedTransition] = []
    for i, tr in enumerate(plan.transitions):
        _log(f"Mixando transição {tr.from_id} -> {tr.to_id} ({tr.style}, {tr.beats} batidas)...")
        rendered_transitions.append(
            render_transition(
                audio_a=loaded_audio[i],
                grid_a=loaded_grids[i],
                entry_a=plan.tracks[i],
                audio_b=loaded_audio[i + 1],
                grid_b=loaded_grids[i + 1],
                entry_b=plan.tracks[i + 1],
                spec=tr,
                sr=sr,
                low_hz=plan.master.crossover_low_hz,
                high_hz=plan.master.crossover_high_hz,
                stem_cache_dir=stem_cache_dir,
            )
        )

    crossover = design_lr4_3band(sr, low_hz=plan.master.crossover_low_hz, high_hz=plan.master.crossover_high_hz)
    xf = int(round(_SEAM_XFADE_SECONDS * sr))
    parts: list[TimelinePart] = []
    part_is_transition: list[bool] = []

    for i, entry in enumerate(plan.tracks):
        grid = loaded_grids[i]
        prev_tr = rendered_transitions[i - 1] if i > 0 else None
        next_tr = rendered_transitions[i] if i < n_tracks - 1 else None

        t0 = grid.time(entry.cue_in)
        if prev_tr is not None and prev_tr.b_resume_seconds is not None:
            t0 = prev_tr.b_resume_seconds
        t1 = grid.time(entry.cue_out)
        if next_tr is not None and next_tr.a_handoff_seconds is not None:
            t1 = next_tr.a_handoff_seconds

        if t1 - t0 > 4.0 * _SEAM_XFADE_SECONDS:
            parts.append(
                render_solo_part(
                    loaded_audio[i], sr, grid, t0, t1, crossover,
                    lead=xf if prev_tr is not None else 0,
                    tail=xf if next_tr is not None else 0,
                    fx=entry.fx,
                    loops=entry.loops,
                    cuts=entry.cuts,
                    lead_coherence=prev_tr.b_seam_coherence if prev_tr is not None else 1.0,
                    tail_coherence=next_tr.a_seam_coherence if next_tr is not None else 1.0,
                )
            )
            part_is_transition.append(False)

        if next_tr is not None:
            parts.append(TimelinePart(audio=next_tr.audio))
            part_is_transition.append(True)

    full_audio, spans = assemble_timeline(parts, sr)
    tr_spans = [span for span, is_tr in zip(spans, part_is_transition) if is_tr]
    # Span oficial da virada (sem o trecho final de B em razão 1.0 usado para re-travar a fase)
    tr_offsets = [(s0, max(s0, s1 - rtr.tail_samples)) for (s0, s1), rtr in zip(tr_spans, rendered_transitions)]
    track_offsets = [0] + [int(s0) for s0, _ in tr_offsets]

    # Fade-in curto no início (30 ms) e fade-out musical no encerramento do set (1.2 s)
    n_tot = full_audio.shape[1]
    fi = min(int(0.03 * sr), n_tot // 8)
    fo = min(int(1.2 * sr), n_tot // 6)
    if fi > 1:
        full_audio[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[None, :]
    if fo > 1:
        full_audio[:, -fo:] *= np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32))[None, :]

    # Master Bus: ajuste fino de loudness + True-Peak Limiter 4× oversampled
    _log("Masterizando saída (EBU R128 + True-Peak Limiter 4x)...")
    full_audio, _ = normalize_loudness(full_audio, sr, target_lufs=target_lufs, max_gain_db=6.0)
    full_audio = true_peak_limiter(full_audio, sr, ceiling_db=plan.master.true_peak_db)

    final_lufs = measure_lufs(full_audio, sr)
    final_tp = measure_true_peak_db(full_audio, sr)

    return RenderResult(
        audio=full_audio,
        sr=sr,
        lufs=final_lufs,
        true_peak_db=final_tp,
        duration_seconds=full_audio.shape[1] / float(sr),
        transitions=rendered_transitions,
        transition_offsets=tr_offsets,
        track_offsets=track_offsets,
    )


def _format_human_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _format_cue_timestamp(seconds: float) -> str:
    total_frames = max(0, int(round(seconds * 75.0)))
    frames = total_frames % 75
    total_sec = total_frames // 75
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}:{frames:02d}"


def _clean_cue_text(text: str) -> str:
    return text.replace('"', "'").replace("\r", " ").replace("\n", " ").strip() or "Untitled"


def build_tracklist_and_cue(
    plan: MixPlan,
    res: RenderResult,
    audio_filename: str,
    *,
    title: str = "AutoMix Set",
) -> tuple[list[dict[str, Any]], str]:
    """Gera a tracklist com timestamps e o conteúdo de CUE sheet para o master renderizado."""
    offsets = list(res.track_offsets) if res.track_offsets else ([0] + [int(s0) for s0, _ in res.transition_offsets])
    while len(offsets) < len(plan.tracks):
        offsets.append(offsets[-1] if offsets else 0)

    sr = max(1, int(res.sr))
    ext = Path(audio_filename).suffix.lower()
    file_type = "MP3" if ext == ".mp3" else "WAVE"
    lines = [
        'REM COMMENT "AutoMix Studio"',
        'PERFORMER "AutoMix"',
        f'TITLE "{_clean_cue_text(title)}"',
        f'FILE "{_clean_cue_text(audio_filename)}" {file_type}',
    ]
    tracklist: list[dict[str, Any]] = []
    for idx, entry in enumerate(plan.tracks):
        start_sec = max(0.0, float(offsets[idx]) / float(sr))
        name = Path(entry.file).stem
        ts = _format_human_timestamp(start_sec)
        cue_ts = _format_cue_timestamp(start_sec)
        tracklist.append({
            "index": idx + 1,
            "id": entry.id,
            "name": name,
            "start_sec": round(start_sec, 2),
            "timestamp": ts,
            "bpm": round(float(entry.bpm), 1),
            "key": entry.key,
        })
        lines.extend([
            f"  TRACK {idx + 1:02d} AUDIO",
            f'    TITLE "{_clean_cue_text(name)}"',
            f"    REM BPM {entry.bpm:.2f}",
            f"    REM KEY {entry.key}",
            f"    INDEX 01 {cue_ts}",
        ])
    return tracklist, "\n".join(lines) + "\n"


def save_audio(audio: np.ndarray, sr: int, path: str | Path) -> Path:
    """Exporta áudio estéreo `(2, N)` para WAV, FLAC, OGG, MP3 ou M4A."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    x = ensure_stereo(audio)
    ext = dest.suffix.lower()

    if ext in (".wav", ".flac", ".ogg", ".aiff"):
        subtype = "PCM_24" if ext in (".wav", ".flac") else None
        sf.write(str(dest), x.T, sr, subtype=subtype)
        return dest

    # MP3 / M4A: tenta Pedalboard AudioFile ou ffmpeg
    if ext == ".mp3":
        try:
            import pedalboard.io as pbio

            with pbio.AudioFile(str(dest), "w", sr, num_channels=2, quality="320k") as f:
                f.write(x)
            return dest
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"formato {ext!r} requer ffmpeg instalado no sistema (ou use .wav/.flac)")

    tmp_wav = dest.with_suffix(".tmp_render.wav")
    try:
        sf.write(str(tmp_wav), x.T, sr, subtype="PCM_24")
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(tmp_wav)]
        if ext == ".mp3":
            cmd += ["-b:a", "320k"]
        elif ext in (".m4a", ".aac"):
            cmd += ["-c:a", "aac", "-b:a", "256k"]
        cmd.append(str(dest))
        subprocess.run(cmd, check=True)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()
    return dest


def analyze_or_load(
    audio_path: str | Path,
    cache_json: bool = True,
    prefer_neural_beats: bool = True,
    use_stems: bool = False,
    analysis_backend: AnalysisBackend = "auto",
) -> tuple[TrackAnalysis, Path]:
    """Carrega o `.analysis.json` ao lado do áudio ou executa `analyze_track` e salva em cache.

    O cache só vale se foi gerado para este áudio no estado atual do arquivo: cache de outro arquivo de
    mesmo nome-base, desatualizado ou corrompido conta como ausente e é refeito. Cache antigo, sem
    impressão digital, é conferido uma vez pelo conteúdo do áudio (`analysis_matches_audio`).
    """
    p = Path(audio_path)
    hit = find_sidecar_analysis(p, verify_legacy=analysis_matches_audio) if cache_json else None
    if hit is not None and analysis_backend_satisfied(hit[0].analysis_backend, analysis_backend):
        return hit
    ana = analyze_track(
        p,
        prefer_neural_beats=prefer_neural_beats,
        use_stems=use_stems,
        analysis_backend=analysis_backend,
    )
    jpath = hit[1] if hit is not None else sidecar_analysis_path(p)
    if cache_json:
        try:
            save_analysis(ana, jpath, source=p)
        except OSError as exc:
            # Pasta somente leitura, disco cheio: a análise vale mesmo sem ficar em cache
            logger.warning("Não foi possível gravar o cache de análise em %s: %s", jpath, exc)
    return ana, jpath

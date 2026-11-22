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
    ensure_stereo,
    estimate_alignment_lag,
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
from ..io import load_analysis

ProgressCallback = Callable[[str], None]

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

    # Se não houver analysis JSON salvo, detecta batidas rapidamente ou usa grade regular
    audio_path = _resolve(entry.file, base_dir)
    sidecar = audio_path.with_suffix(".analysis.json")
    if sidecar.exists():
        return load_analysis(sidecar).grid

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
) -> np.ndarray:
    """Expande loops solo (`LoopSpec`) dentro de um trecho renderizado, sem cliques e preservando lead/tail."""
    if not loops:
        return seg
    out = ensure_stereo(seg)
    ordered = sorted(loops, key=lambda lp: lp.at_beat)
    extra_shift = 0
    xfade = max(16, int(round(0.008 * sr)))

    for lp in ordered:
        t0 = grid.time(lp.at_beat) - offset_seconds
        t1 = grid.time(lp.at_beat + lp.length_beats) - offset_seconds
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
        extra_shift += looped.shape[1] - (i1 - i0)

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
    if fx:
        seg = apply_track_effects(seg, sr, grid, fx, offset_seconds=i0 / float(sr))
    if loops:
        seg = _apply_solo_loops_to_segment(
            seg, sr, grid, loops, offset_seconds=i0 / float(sr),
            protect_lead=lead, protect_tail=tail,
        )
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
    nominal = float(tempo_ramp_source_times(grid_b, start_b, ramp, np.array([(end_out_samples + mid) / sr]))[0])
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


def _apply_stem_transition_shaping(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    sr: int,
    stem_mode: str,
    cache_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica modelagem por stems (HTDemucs / DSP fallback) para eliminar choques vocais ou trocar baterias."""
    if stem_mode == "none":
        return seg_a, seg_b

    n = min(seg_a.shape[1], seg_b.shape[1])
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)

    stems_a = separate_stems(seg_a[:, :n], sr=sr, cache_dir=cache_dir)
    if stem_mode == "vocal_duck_a":
        # Atenua rapidamente o vocal da faixa A nos primeiros 40% da transição mantendo groove limpo
        voc_a_g = np.clip(1.0 - u / 0.40, 0.0, 1.0) ** 1.5
        a_out = stems_a.mix(drums=1.0, bass=1.0, vocals=voc_a_g, other=1.0)
        return a_out, seg_b[:, :n]

    if stem_mode == "vocal_bridge_a":
        # Mantém o vocal da faixa A flutuando até 75% enquanto bateria e baixo da A saem cedo!
        inst_a_g = np.clip(1.0 - u / 0.45, 0.0, 1.0)
        voc_a_g = np.clip(1.0 - np.maximum(0.0, u - 0.35) / 0.50, 0.0, 1.0)
        a_out = stems_a.mix(drums=inst_a_g, bass=inst_a_g, vocals=voc_a_g, other=inst_a_g)
        return a_out, seg_b[:, :n]

    if stem_mode == "drum_swap":
        stems_b = separate_stems(seg_b[:, :n], sr=sr, cache_dir=cache_dir)
        swap = (1.0 / (1.0 + np.exp(-20.0 * (u - 0.5)))).astype(np.float32)
        a_out = stems_a.mix(drums=1.0 - swap, bass=1.0, vocals=1.0, other=1.0)
        b_out = stems_b.mix(drums=swap, bass=1.0, vocals=1.0, other=1.0)
        return a_out, b_out

    return seg_a, seg_b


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

    dst_i0 = max(0, int(round(grid_a.time(start_a) * sr)))
    # Estende além do fim da transição (+8 batidas) para alimentar o pad_after do Rubber Band sem silêncio
    dst_i1 = int(round(grid_a.time(start_a + beats + 8.0) * sr))
    needed = max(64, dst_i1 - dst_i0)
    looped = render_loop_clip(loop_slice, sr=sr, bpm=grid_a.bpm, spec=loop_spec, target_samples=needed)

    out_len = max(src.shape[1], dst_i0 + needed)
    out = np.zeros((2, out_len), dtype=np.float32)
    out[:, : src.shape[1]] = src

    xf = min(int(round(0.010 * sr)), dst_i0, needed // 4)
    orig_head = out[:, dst_i0 : dst_i0 + xf].copy() if xf > 1 else None
    out[:, dst_i0 : dst_i0 + needed] = looped[:, :needed]
    if orig_head is not None and xf > 1:
        w = _raised_cosine(xf)[None, :]
        out[:, dst_i0 : dst_i0 + xf] = orig_head * (1.0 - w) + out[:, dst_i0 : dst_i0 + xf] * w
    return out


def _build_looped_deck_b(
    audio_b: np.ndarray,
    grid_b: BeatGrid,
    start_b: float,
    beats: float,
    loop_spec: LoopSpec,
    sr: int,
) -> np.ndarray:
    """Monta uma cópia virtual do Deck B com Loop-In Teaser no início da transição, liberando em slip no compasso."""
    src = ensure_stereo(audio_b)
    s_t0 = grid_b.time(loop_spec.at_beat)
    s_t1 = grid_b.time(loop_spec.at_beat + loop_spec.length_beats)
    s_i0 = max(0, int(round(s_t0 * sr)))
    s_i1 = max(s_i0 + 64, int(round(s_t1 * sr)))
    loop_slice = take_samples(src, s_i0, s_i1 - s_i0)

    # Libera sempre antes do final da virada para re-travar a fase no áudio real de B
    max_teaser = max(loop_spec.length_beats, beats - min(4.0, beats * 0.25))
    teaser_beats = min(float(loop_spec.total_beats), max_teaser)
    dst_i0 = max(0, int(round(grid_b.time(start_b) * sr)))
    dst_i1 = int(round(grid_b.time(start_b + teaser_beats) * sr))
    needed = max(64, dst_i1 - dst_i0)
    looped = render_loop_clip(loop_slice, sr=sr, bpm=grid_b.bpm, spec=loop_spec, target_samples=needed)

    out = src.copy()
    if dst_i0 + needed > out.shape[1]:
        pad = np.zeros((2, dst_i0 + needed - out.shape[1]), dtype=np.float32)
        out = np.concatenate([out, pad], axis=1)

    xf = min(int(round(0.010 * sr)), needed // 4, max(0, out.shape[1] - (dst_i0 + needed)))
    orig_tail = out[:, dst_i0 + needed - xf : dst_i0 + needed].copy() if xf > 1 else None
    out[:, dst_i0 : dst_i0 + needed] = looped[:, :needed]
    if orig_tail is not None and xf > 1:
        w = _raised_cosine(xf)[None, :]
        out[:, dst_i0 + needed - xf : dst_i0 + needed] = (
            out[:, dst_i0 + needed - xf : dst_i0 + needed] * (1.0 - w) + orig_tail * w
        )
    return out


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
    deck_b_src = (
        _build_looped_deck_b(audio_b, grid_b, start_b, b_span_beats, spec.loop_b, sr)
        if spec.loop_b is not None
        else audio_b
    )

    # Re-escala grade efetiva de B quando half-time/double-time está ativo
    if b_scale == 0.5:
        phase = int(round(start_b)) % 2
        grid_b_eff = grid_b.half_tempo(phase=phase)
        start_b_eff = (start_b - phase) / 2.0
    elif b_scale == 2.0:
        grid_b_eff = grid_b.double_tempo()
        start_b_eff = start_b * 2.0
    else:
        grid_b_eff = grid_b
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

    # 4. Compensa a latência residual do time-stretcher, que varia com a razão de velocidade (ex.: B
    #    entrando a 1.16x chega ~7 ms atrasado em relação a A em 1.0x). Medida com piloto sintético na
    #    MESMA trajetória de razão: determinística e imune a trechos sem kick claro ou a transientes
    #    borrados pelo stretch (que enganariam uma medida feita na própria música).
    #    Aplicada pelo ponto de corte de B (o pad traz áudio real; nada de inserir silêncio).
    max_shift = max(0, min(int(round(0.030 * sr)), pad - warm))
    lat_a, conf_a = _stretcher_timing_error(grid_a, start_a, ramp, sr, pad)
    lat_b, conf_b = _stretcher_timing_error(grid_b_eff, start_b_eff, ramp, sr, pad)
    kick_conf = min(conf_a, conf_b)
    kick_shift = int(np.clip(int(round((lat_a - lat_b) * sr)), -max_shift, max_shift))

    # 5. Pontos exatos de emenda com os solos (conteúdo de A no 1º sample; de B logo após o último).
    #    Do lado de B, a troca acontece onde B esticado e B original estão mais em fase.
    xf = int(round(_SEAM_XFADE_SECONDS * sr))
    a_handoff = _match_source_position(a_full, pad, audio_a, grid_a.time(start_a), sr)
    a_coherence = _coherence(
        a_full[:, pad : pad + xf], take_samples(audio_a, int(round(a_handoff * sr)), xf),
    )
    relock, b_resume, b_coherence = _choose_b_switch(
        b_full, pad - kick_shift + n, audio_b, grid_b_eff, start_b_eff, ramp, n - kick_shift, sr, xf,
    )
    n_ext = n + relock

    a_sel = a_full[:, pad - warm : pad + n_ext]
    b_sel = b_full[:, pad - kick_shift - warm : pad - kick_shift + n_ext]

    # 6. Modelagem por stems (quando ativado) — sobre o trecho útil; o aquecimento segue intacto
    if spec.use_stems and spec.stem_mode != "none":
        core_a, core_b = _apply_stem_transition_shaping(
            a_sel[:, warm : warm + n], b_sel[:, warm : warm + n], sr, spec.stem_mode, stem_cache_dir,
        )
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

    # Filtro ressonante DJ Color FX (Cytomic TPT-SVF)
    a_flt = dj_color_filter(a_eq, sr, _curve("filter_a_knob"))[:, warm:]
    b_flt = dj_color_filter(b_eq, sr, _curve("filter_b_knob"))[:, warm:]

    # 8. Efeitos dedicados de saída/entrada na transição (echo_out, vinyl_brake, reverb_wash...)
    avg_bpm = 0.5 * (ramp.bpm_start + ramp.bpm_end)
    if spec.fx_out is not None:
        i0 = max(0, min(n - 32, int(round(ramp.time(spec.fx_out.at_beat) * sr))))
        i1 = max(i0 + 32, min(n, int(round(ramp.time(spec.fx_out.at_beat + spec.fx_out.duration_beats) * sr))))
        fx_chunk = apply_effect_clip(a_flt[:, i0:i1], sr, bpm=avg_bpm, spec=spec.fx_out)
        # Se o efeito tiver cauda (echo/reverb), mistura até o fim da transição
        take = min(fx_chunk.shape[1], n - i0)
        xf = min(int(0.012 * sr), max(4, (i1 - i0) // 8))
        orig_head = a_flt[:, i0 : i0 + xf].copy()
        a_flt[:, i0 : i0 + take] = fx_chunk[:, :take]
        if xf > 1:
            w = np.linspace(0.0, 1.0, xf, dtype=np.float32)[None, :]
            a_flt[:, i0 : i0 + xf] = orig_head * (1.0 - w) + a_flt[:, i0 : i0 + xf] * w

    if spec.fx_in is not None:
        i0 = max(0, min(n - 32, int(round(ramp.time(spec.fx_in.at_beat) * sr))))
        i1 = max(i0 + 32, min(n, int(round(ramp.time(spec.fx_in.at_beat + spec.fx_in.duration_beats) * sr))))
        fx_chunk = apply_effect_clip(b_flt[:, i0:i1], sr, bpm=avg_bpm, spec=spec.fx_in)
        take = min(fx_chunk.shape[1], n - i0)
        b_flt[:, i0 : i0 + take] = fx_chunk[:, :take]

    # 9. Faders finais sample-accurate (mantidos no valor final durante o trecho de re-travamento de fase)
    ga = _hold_curve(curves.sample_curve("gain_a", n), relock)[None, :]
    gb = _hold_curve(curves.sample_curve("gain_b", n), relock)[None, :]
    mixed = (a_flt * ga + b_flt * gb).astype(np.float32)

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
) -> tuple[TrackAnalysis, Path]:
    """Carrega `.analysis.json` existente ou executa `analyze_track` e salva em cache."""
    from ..io import save_analysis

    p = Path(audio_path)
    jpath = p.with_suffix(".analysis.json")
    if cache_json and jpath.exists():
        return load_analysis(jpath), jpath
    ana = analyze_track(p, prefer_neural_beats=prefer_neural_beats, use_stems=use_stems)
    if cache_json:
        save_analysis(ana, jpath)
    return ana, jpath

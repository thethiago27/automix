import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  ChevronLeft,
  ChevronRight,
  Disc3,
  Flame,
  Loader2,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  Save,
  Sliders,
  Sparkles,
  Square,
  Volume2,
  Zap,
} from 'lucide-react';
import {
  djConsole,
  type BeatFxTarget,
  type BeatFxType,
  type ColorFxType,
  type ConsoleState,
  type CrossfaderCurve,
  type DeckId,
  type DeckState,
} from '../audio/djConsole';
import type { MixPlanData, TrackSummary, TrackWaveformData } from '../types/studio';
import { formatTimePrecise, SECTION_META, TRANSITION_STYLE_META } from '../utils/music';
import { Button, CamelotBadge, EmptyState, RotaryKnob } from './ui';

interface DjConsoleViewProps {
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  waveformCache: Record<string, TrackWaveformData>;
  onEnsureWaveform: (trackId: string) => Promise<TrackWaveformData | null>;
  onUpdatePlanTrack: (trackIndex: number, patch: Record<string, unknown>) => Promise<void>;
  onToast: (msg: string, kind?: 'ok' | 'err') => void;
  onGoToLibrary: () => void;
}

type PadBank = 'cues' | 'loop' | 'roll';

const COLOR_FX_ITEMS: { id: ColorFxType; label: string; hint: string }[] = [
  { id: 'filter', label: 'FILTER', hint: 'LPF à esquerda · HPF à direita' },
  { id: 'crush', label: 'CRUSH', hint: 'Bitcrush lo-fi agressivo' },
  { id: 'jet', label: 'JET', hint: 'Flanger de turbina' },
  { id: 'noise', label: 'NOISE', hint: 'Ruído branco filtrado' },
];

const BEAT_FX_ITEMS: { id: BeatFxType; label: string }[] = [
  { id: 'echo', label: 'ECHO' },
  { id: 'reverb', label: 'REVERB' },
  { id: 'trans_gate', label: 'GATE' },
  { id: 'phaser', label: 'PHASER' },
  { id: 'flanger', label: 'FLANGER' },
  { id: 'spiral', label: 'SPIRAL' },
];

const LOOP_LENGTHS = [0.5, 1, 2, 4, 8, 16];
const ROLL_LENGTHS = [0.125, 0.25, 0.5, 1];

function formatBeatLen(b: number): string {
  if (b === 0.125) return '1/8';
  if (b === 0.25) return '1/4';
  if (b === 0.5) return '1/2';
  return `${b}`;
}

function nearestBeatForDeck(deck: DeckState, sec: number): number {
  if (deck.beats.length > 0) {
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < deck.beats.length; i++) {
      const d = Math.abs(deck.beats[i] - sec);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  }
  return Math.max(0, Math.round((sec * Math.max(40, deck.bpm)) / 60));
}

export function DjConsoleView({
  tracks,
  plan,
  waveformCache,
  onEnsureWaveform,
  onUpdatePlanTrack,
  onToast,
  onGoToLibrary,
}: DjConsoleViewProps) {
  const [state, setState] = useState<ConsoleState>(() => djConsole.getState());
  const [loadedTransitionIdx, setLoadedTransitionIdx] = useState<number>(0);

  useEffect(() => djConsole.subscribe(setState), []);

  const trackById = useMemo(() => new Map(tracks.map((t) => [t.track_id, t])), [tracks]);

  // Auto-carrega as 2 primeiras faixas se ambos os decks estiverem vazios
  useEffect(() => {
    if (tracks.length === 0) return;
    const cur = djConsole.getState();
    if (!cur.decks.A.trackId && !cur.decks.B.trackId) {
      const firstId = plan?.tracks[0]?.track_id ?? tracks[0]?.track_id;
      const secondId = plan?.tracks[1]?.track_id ?? tracks[1]?.track_id ?? null;
      if (firstId) {
        const tA = trackById.get(firstId);
        if (tA) {
          void loadDeckWithWaveform('A', tA, {
            startSec: plan?.tracks[0]?.cue_in_sec ?? 0,
            cueSec: plan?.tracks[0]?.cue_in_sec ?? 0,
          });
        }
      }
      if (secondId) {
        const tB = trackById.get(secondId);
        if (tB) {
          void loadDeckWithWaveform('B', tB, {
            startSec: plan?.tracks[1]?.cue_in_sec ?? 0,
            cueSec: plan?.tracks[1]?.cue_in_sec ?? 0,
          });
        }
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tracks.length]);

  const loadDeckWithWaveform = async (
    id: DeckId,
    track: TrackSummary,
    opts?: { startSec?: number; cueSec?: number }
  ) => {
    const cached = waveformCache[track.track_id] ?? null;
    const loadPromise = djConsole.loadTrack(id, track, cached, opts);
    if (!cached) {
      void onEnsureWaveform(track.track_id).then((wf) => {
        if (wf) djConsole.updateDeckWaveform(id, track.track_id, wf);
      });
    }
    await loadPromise;
  };

  const loadTransitionOntoDecks = async (idx: number) => {
    if (!plan || idx < 0 || idx >= plan.transitions.length) return;
    const tr = plan.transitions[idx];
    const entryA = plan.tracks.find((t) => t.id === tr.from_id);
    const entryB = plan.tracks.find((t) => t.id === tr.to_id);
    const trackA = entryA?.track_id ? trackById.get(entryA.track_id) : undefined;
    const trackB = entryB?.track_id ? trackById.get(entryB.track_id) : undefined;
    if (!trackA || !trackB) {
      onToast('Uma das músicas desta transição não está carregada na biblioteca.', 'err');
      return;
    }

    setLoadedTransitionIdx(idx);
    const preRollSec = Math.max(6, (tr.beats + 8) * (60 / Math.max(60, trackA.bpm)));
    const startA = Math.max(0, (entryA?.cue_out_sec ?? trackA.duration * 0.75) - preRollSec);
    const startB = Math.max(0, entryB?.cue_in_sec ?? 0);

    djConsole.pauseAll();
    djConsole.setCrossfader(-1);
    djConsole.resetDeckEq('A');
    djConsole.resetDeckEq('B');
    djConsole.setDeckFader('A', 1);
    djConsole.setDeckFader('B', 1);
    djConsole.setMasterDeck('A');

    await Promise.all([
      loadDeckWithWaveform('A', trackA, { startSec: startA, cueSec: startA }),
      loadDeckWithWaveform('B', trackB, { startSec: startB, cueSec: startB }),
    ]);
    djConsole.syncDeckToOther('B');
    onToast(`Transição ${idx + 1} carregada: ${trackA.name} → ${trackB.name} (Deck B sincronizado)`);
  };

  const pushDeckCueToPlan = async (id: DeckId, target: 'cue_in' | 'cue_out') => {
    if (!plan) return;
    const deck = state.decks[id];
    if (!deck.trackId) return;
    const planIdx = plan.tracks.findIndex((t) => t.track_id === deck.trackId);
    if (planIdx < 0) return;
    const entry = plan.tracks[planIdx];
    const beat = nearestBeatForDeck(deck, deck.cuePoint);
    if (target === 'cue_in') {
      const safe = Math.max(0, Math.min(entry.cue_out - 8, beat));
      await onUpdatePlanTrack(planIdx, { cue_in: safe });
      onToast(`Entrada de "${entry.name}" atualizada para batida B${safe}`);
    } else {
      const safe = Math.max(entry.cue_in + 8, Math.min(Math.max(entry.total_beats - 1, beat), beat));
      await onUpdatePlanTrack(planIdx, { cue_out: safe });
      onToast(`Saída de "${entry.name}" atualizada para batida B${safe}`);
    }
  };

  const pushDeckLoopToPlan = async (id: DeckId) => {
    if (!plan) return;
    const deck = state.decks[id];
    if (!deck.trackId || !deck.loop) return;
    const planIdx = plan.tracks.findIndex((t) => t.track_id === deck.trackId);
    if (planIdx < 0) return;
    const entry = plan.tracks[planIdx];
    const startBeat = nearestBeatForDeck(deck, deck.loop.startSec);
    const lenBeats = Math.max(1, Math.round(deck.loop.beats));
    const nextLoops = [
      ...(entry.loops ?? []),
      {
        at_beat: startBeat,
        length_beats: lenBeats,
        repeats: 2,
        mode: 'repeat',
        role: 'solo_hook',
      },
    ];
    await onUpdatePlanTrack(planIdx, { loops: nextLoops });
    onToast(`Loop de ${lenBeats}b (B${startBeat}) salvo no roteiro de "${entry.name}"`);
  };

  if (tracks.length === 0) {
    return (
      <EmptyState
        icon={<Disc3 className="w-7 h-7" />}
        title="Mesa de DJ aguardando músicas"
        actions={
          <Button variant="primary" size="lg" onClick={onGoToLibrary}>
            Ir para Músicas
          </Button>
        }
      >
        Adicione músicas na aba Músicas para carregar nos Decks A e B, mixar ao vivo com crossfader, loops, slip roll,
        isolador EQ e efeitos sincronizados ao BPM.
      </EmptyState>
    );
  }

  const transitions = plan?.transitions ?? [];
  const anyPlaying = state.decks.A.playing || state.decks.B.playing;

  return (
    <div className="h-full overflow-y-auto bg-base">
      <div className="max-w-[1600px] mx-auto px-4 py-3.5 space-y-3">
        {/* Barra Superior da Mesa DJ */}
        <div className="studio-panel rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-well border border-accent/35 flex items-center justify-center shrink-0">
              <Sliders className="w-4 h-4 text-accent" aria-hidden />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold text-fg tracking-[-0.01em]">Mesa de DJ Ao Vivo</h1>
                <span className="text-[10px] font-mono-studio uppercase tracking-widest px-1.5 py-0.5 rounded bg-well border border-line text-accent">
                  Dual Deck · 24-bit WebAudio
                </span>
              </div>
              <p className="text-[11px] text-subtle truncate">
                Loops sem clique, Slip Roll, Hot Cues automáticos, Backspin, Isolador EQ, Color FX e Beat FX em tempo real.
              </p>
            </div>
          </div>

          {/* Carregador rápido de transições do MixPlan */}
          <div className="flex flex-wrap items-center gap-2">
            {transitions.length > 0 && (
              <div className="flex items-center gap-1 p-1 rounded-lg studio-well">
                <button
                  type="button"
                  disabled={loadedTransitionIdx <= 0}
                  onClick={() => void loadTransitionOntoDecks(loadedTransitionIdx - 1)}
                  title="Carregar transição anterior"
                  className="w-6 h-6 rounded flex items-center justify-center text-muted hover:text-fg hover:bg-raised disabled:opacity-30 cursor-pointer"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <select
                  aria-label="Carregar transição nos Decks A e B"
                  value={Math.min(loadedTransitionIdx, transitions.length - 1)}
                  onChange={(e) => void loadTransitionOntoDecks(Number(e.target.value))}
                  className="h-6 max-w-[260px] bg-transparent text-xs text-fg px-1 focus:outline-none cursor-pointer"
                >
                  {transitions.map((tr, i) => (
                    <option key={`${tr.from_id}-${tr.to_id}-${i}`} value={i} className="bg-panel text-fg">
                      T{i + 1}: {tr.from_name} → {tr.to_name} ({TRANSITION_STYLE_META[tr.style]?.dj ?? tr.style})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={loadedTransitionIdx >= transitions.length - 1}
                  onClick={() => void loadTransitionOntoDecks(loadedTransitionIdx + 1)}
                  title="Carregar próxima transição"
                  className="w-6 h-6 rounded flex items-center justify-center text-muted hover:text-fg hover:bg-raised disabled:opacity-30 cursor-pointer"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => void loadTransitionOntoDecks(Math.min(loadedTransitionIdx, transitions.length - 1))}
                  className="h-6 text-[11px] px-2"
                >
                  Carregar Par
                </Button>
              </div>
            )}

            {/* Master Volume + Stop All */}
            <div className="flex items-center gap-2 px-2.5 py-1 rounded-lg studio-well">
              <Volume2 className="w-3.5 h-3.5 text-muted shrink-0" aria-hidden />
              <span className="text-[10px] font-mono-studio uppercase text-subtle">MST</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={state.masterVolume}
                aria-label="Volume Master da Mesa"
                onChange={(e) => djConsole.setMasterVolume(parseFloat(e.target.value))}
                className="studio-slider w-20"
              />
              <span className="text-[10px] font-mono-studio text-fg w-8 text-right">
                {Math.round(state.masterVolume * 100)}%
              </span>
            </div>

            <Button
              size="sm"
              variant={anyPlaying ? 'danger' : 'ghost'}
              disabled={!anyPlaying}
              onClick={() => djConsole.pauseAll()}
              icon={<Square className="w-3 h-3 fill-current" />}
            >
              Pausar tudo
            </Button>
          </div>
        </div>

        {/* Display Dual RGB Waveform Empilhado (estilo Rekordbox Performance) */}
        <div className="studio-panel rounded-xl p-2 space-y-1.5">
          <DualDeckWaveforms deckA={state.decks.A} deckB={state.decks.B} />
        </div>

        {/* Chassi Principal: Deck A | Mixer Central DJM-A9 | Deck B */}
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_350px_minmax(0,1fr)] gap-3 items-stretch">
          <DeckUnit
            deck={state.decks.A}
            otherDeck={state.decks.B}
            isMaster={state.masterDeck === 'A'}
            tracks={tracks}
            inPlan={Boolean(plan?.tracks.some((t) => t.track_id === state.decks.A.trackId))}
            onSelectTrack={(t) => void loadDeckWithWaveform('A', t)}
            onPushCue={(target) => void pushDeckCueToPlan('A', target)}
            onPushLoop={() => void pushDeckLoopToPlan('A')}
          />

          <MixerCenter state={state} />

          <DeckUnit
            deck={state.decks.B}
            otherDeck={state.decks.A}
            isMaster={state.masterDeck === 'B'}
            tracks={tracks}
            inPlan={Boolean(plan?.tracks.some((t) => t.track_id === state.decks.B.trackId))}
            onSelectTrack={(t) => void loadDeckWithWaveform('B', t)}
            onPushCue={(target) => void pushDeckCueToPlan('B', target)}
            onPushLoop={() => void pushDeckLoopToPlan('B')}
          />
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Stacked Dual RGB Waveform Strip (60fps)                                    */
/* -------------------------------------------------------------------------- */

function DualDeckWaveforms({ deckA, deckB }: { deckA: DeckState; deckB: DeckState }) {
  return (
    <div className="space-y-1.5">
      <DeckWaveformStrip deck={deckA} accentHex="#22d3ee" />
      <DeckWaveformStrip deck={deckB} accentHex="#fb7185" />
    </div>
  );
}

function DeckWaveformStrip({ deck, accentHex }: { deck: DeckState; accentHex: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const deckRef = useRef(deck);
  deckRef.current = deck;

  useEffect(() => {
    let raf = 0;
    const render = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (w > 0 && h > 0) {
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const d = deckRef.current;
          const dur = Math.max(0.1, d.duration);
          const pos = djConsole.getLiveDeckPosition(d.id);
          const secToX = (sec: number) => Math.max(0, Math.min(w, (sec / dur) * w));

          ctx.fillStyle = '#06080d';
          ctx.fillRect(0, 0, w, h);

          // Seções na faixa superior (5px)
          const beats = d.beats;
          const beatToSec = (b: number) =>
            beats.length > 0 ? beats[Math.max(0, Math.min(beats.length - 1, Math.round(b)))] : (b * 60) / Math.max(40, d.bpm);

          for (const sec of d.sections) {
            const x0 = secToX(beatToSec(sec.start_beat));
            const x1 = secToX(beatToSec(sec.end_beat));
            const meta = SECTION_META[sec.label] ?? SECTION_META.verse;
            ctx.fillStyle = `${meta.color}20`;
            ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
            ctx.fillStyle = meta.color;
            ctx.fillRect(x0, 0, Math.max(1, x1 - x0 - 0.5), 2.5);
          }

          // Linha central
          const midY = h / 2 + 1;
          ctx.strokeStyle = 'rgba(255,255,255,0.06)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, midY);
          ctx.lineTo(w, midY);
          ctx.stroke();

          // Forma de onda RGB
          if (d.waveform && d.waveform.amp.length > 0) {
            const { amp, low, mid, high } = d.waveform;
            const bins = amp.length;
            const stepX = w / bins;
            const barW = Math.max(1.1, stepX * 0.78);
            const maxHalf = (h - 10) * 0.46;
            const playX = secToX(pos);

            for (let i = 0; i < bins; i++) {
              const a = amp[i];
              const l = low[i];
              const m = mid[i];
              const hi = high[i];
              const x = i * stepX;
              const barH = Math.max(1.2, a * maxHalf);
              const sum = l + m + hi + 1e-4;
              const wl = l / sum;
              const wm = m / sum;
              const wh = hi / sum;
              const r = Math.round(Math.min(255, wl * 255 + wm * 34 + wh * 210));
              const g = Math.round(Math.min(255, wl * 110 + wm * 225 + wh * 225));
              const b = Math.round(Math.min(255, wl * 95 + wm * 238 + wh * 255));
              const played = x < playX;
              ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${played ? 0.35 + 0.32 * a : 0.55 + 0.42 * a})`;
              ctx.fillRect(x, midY - barH, barW, barH * 2);
            }
          }

          // Loop ativo
          if (d.loop) {
            const lx0 = secToX(d.loop.startSec);
            const lx1 = secToX(d.loop.endSec);
            const lw = Math.max(4, lx1 - lx0);
            const col = d.loop.isSlipRoll ? '#fbbf24' : '#22d3ee';
            ctx.fillStyle = d.loop.isSlipRoll ? 'rgba(251, 191, 36, 0.25)' : 'rgba(34, 211, 238, 0.22)';
            ctx.fillRect(lx0, 3, lw, h - 6);
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(lx0 + 0.5, 3.5, lw - 1, h - 7);
          }

          // Hot cues
          for (const hc of d.hotCues) {
            const hx = secToX(hc.sec);
            ctx.strokeStyle = `${hc.color}88`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(hx, 3);
            ctx.lineTo(hx, h);
            ctx.stroke();
            ctx.fillStyle = hc.color;
            ctx.fillRect(hx - 2, 3, 4, 4);
          }

          // Cue point principal (âmbar)
          if (d.trackId) {
            const cx = secToX(d.cuePoint);
            ctx.fillStyle = '#f59e0b';
            ctx.beginPath();
            ctx.moveTo(cx - 4, h);
            ctx.lineTo(cx + 4, h);
            ctx.lineTo(cx, h - 6);
            ctx.closePath();
            ctx.fill();
          }

          // Playhead 60fps
          if (d.trackId) {
            const px = secToX(pos);
            ctx.shadowColor = accentHex;
            ctx.shadowBlur = 8;
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(px, 0);
            ctx.lineTo(px, h);
            ctx.stroke();
            ctx.shadowBlur = 0;
          }
        }
      }
      raf = requestAnimationFrame(render);
    };
    raf = requestAnimationFrame(render);
    return () => cancelAnimationFrame(raf);
  }, [accentHex]);

  const handleSeek = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!deck.trackId || deck.duration <= 0) return;
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    djConsole.seekDeck(deck.id, ratio * deck.duration);
  };

  return (
    <div className="relative flex items-center gap-2 rounded-lg studio-well px-2 py-1">
      <div className="w-[140px] shrink-0 min-w-0">
        <div className="flex items-center gap-1.5">
          <span
            className="text-[10px] font-mono-studio font-bold px-1.5 py-0.5 rounded"
            style={{ backgroundColor: `${accentHex}24`, color: accentHex }}
          >
            DECK {deck.id}
          </span>
          {deck.loop && (
            <span className="text-[9.5px] font-mono-studio font-bold px-1 py-0.5 rounded bg-warn/20 text-warn">
              {deck.loop.isSlipRoll ? 'ROLL' : 'LOOP'} {formatBeatLen(deck.loop.beats)}b
            </span>
          )}
        </div>
        <p className="mt-0.5 text-[11px] font-medium text-fg truncate" title={deck.title}>
          {deck.trackId ? deck.title : 'Vazio'}
        </p>
      </div>
      <div className="flex-1 min-w-0 relative h-12 rounded-md overflow-hidden border border-white/5">
        <canvas
          ref={canvasRef}
          onPointerDown={handleSeek}
          className="w-full h-full block cursor-crosshair"
        />
        {deck.loading && (
          <div className="absolute inset-0 bg-well/80 flex items-center justify-center gap-1.5 text-[11px] text-accent">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Decodificando áudio…
          </div>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* CDJ-3000 Deck Unit                                                         */
/* -------------------------------------------------------------------------- */

function DeckUnit({
  deck,
  otherDeck,
  isMaster,
  tracks,
  inPlan,
  onSelectTrack,
  onPushCue,
  onPushLoop,
}: {
  deck: DeckState;
  otherDeck: DeckState;
  isMaster: boolean;
  tracks: TrackSummary[];
  inPlan: boolean;
  onSelectTrack: (track: TrackSummary) => void;
  onPushCue: (target: 'cue_in' | 'cue_out') => void;
  onPushLoop: () => void;
}) {
  const [padBank, setPadBank] = useState<PadBank>('cues');
  const isA = deck.id === 'A';
  const accentHex = isA ? '#22d3ee' : '#fb7185';
  const accentText = isA ? 'text-accent' : 'text-deck-b';
  const accentBorder = isA ? 'border-accent/40' : 'border-deck-b/40';

  const effBpm = deck.bpm > 0 ? deck.bpm * (1 + deck.pitchPct / 100) : 0;
  const remaining = Math.max(0, deck.duration - deck.currentTime);
  const canPlay = Boolean(deck.trackId && !deck.loading);

  return (
    <section
      aria-label={`Deck ${deck.id}`}
      className={`studio-panel rounded-xl p-3.5 flex flex-col gap-3 border-t-2 ${
        isA ? 'border-t-accent/70' : 'border-t-deck-b/70'
      }`}
    >
      {/* Topo do Deck: Seletor de faixa + LCD BPM/Key/Tempo */}
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <span
            className="text-[11px] font-mono-studio font-bold px-2 py-0.5 rounded border shrink-0"
            style={{ color: accentHex, borderColor: `${accentHex}55`, backgroundColor: `${accentHex}18` }}
          >
            DECK {deck.id}
          </span>
          <select
            aria-label={`Selecionar música no Deck ${deck.id}`}
            value={deck.trackId ?? ''}
            onChange={(e) => {
              const found = tracks.find((t) => t.track_id === e.target.value);
              if (found) onSelectTrack(found);
            }}
            className="flex-1 min-w-0 h-7 px-2 rounded-lg text-xs bg-well border border-line text-fg focus:outline-none focus:border-accent/60"
          >
            <option value="">Escolher música…</option>
            {tracks.map((t) => (
              <option key={t.track_id} value={t.track_id}>
                {t.name} ({t.bpm.toFixed(0)} BPM · {t.key})
              </option>
            ))}
          </select>
        </div>

        {/* Display LCD estilo CDJ */}
        <div className="dj-lcd rounded-lg px-3 py-2 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              {deck.trackId && <CamelotBadge musicalKey={deck.musicalKey} size="xs" />}
              <span className="text-xs font-mono-studio text-fg font-semibold">
                {formatTimePrecise(deck.currentTime)}
              </span>
              <span className="text-[11px] font-mono-studio text-subtle">
                −{formatTimePrecise(remaining)}
              </span>
            </div>
            <div className="mt-1 flex items-center gap-1.5 text-[10px] font-mono-studio text-subtle">
              <span>CUE {formatTimePrecise(deck.cuePoint)}</span>
              {deck.drop !== null && (
                <span className="inline-flex items-center gap-0.5 text-cue">
                  <Flame className="w-2.5 h-2.5" /> DROP B{deck.drop}
                </span>
              )}
              {deck.trickActive && (
                <span className="text-warn font-bold uppercase animate-pulse">{deck.trickActive}</span>
              )}
            </div>
          </div>

          <div className="text-right shrink-0">
            <div className="flex items-baseline justify-end gap-1">
              <span className={`text-lg font-mono-studio font-bold leading-none ${accentText}`}>
                {effBpm > 0 ? effBpm.toFixed(1) : '---.-'}
              </span>
              <span className="text-[9px] font-mono-studio text-subtle">BPM</span>
            </div>
            <div className="mt-1 flex items-center justify-end gap-1">
              <button
                type="button"
                disabled={!canPlay}
                onClick={() => djConsole.setMasterDeck(deck.id)}
                className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono-studio font-bold border transition-colors cursor-pointer disabled:opacity-35 ${
                  isMaster
                    ? 'bg-cue/20 border-cue/60 text-cue'
                    : 'bg-well border-line text-subtle hover:text-fg'
                }`}
              >
                MASTER
              </button>
              <button
                type="button"
                disabled={!canPlay || !otherDeck.trackId}
                onClick={() => djConsole.syncDeckToOther(deck.id)}
                title={`Sincronizar BPM com Deck ${otherDeck.id}`}
                className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono-studio font-bold border transition-colors cursor-pointer disabled:opacity-35 ${
                  Math.abs(effBpm - otherDeck.bpm * (1 + otherDeck.pitchPct / 100)) < 0.25 && canPlay && otherDeck.trackId
                    ? `${accentBorder} bg-raised ${accentText}`
                    : 'bg-well border-line text-muted hover:text-fg'
                }`}
              >
                SYNC
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Centro do Deck: Jog Wheel + Pitch Fader + Transport */}
      <div className="flex items-center justify-between gap-3 py-1">
        {/* CUE / PLAY / Beat Jump */}
        <div className="flex flex-col items-center gap-2.5 shrink-0">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!canPlay}
              onPointerDown={() => djConsole.triggerCueDown(deck.id)}
              onPointerUp={() => djConsole.triggerCueUp(deck.id)}
              onPointerLeave={() => djConsole.triggerCueUp(deck.id)}
              data-lit={canPlay ? 'true' : 'false'}
              title="CUE · Segure para pré-escutar ou clique pausado para marcar novo CUE"
              className="dj-pad-cue w-12 h-12 rounded-full border-2 border-cue/50 flex flex-col items-center justify-center text-cue font-mono-studio font-bold text-[10px] tracking-wider cursor-pointer active:scale-95 transition-transform disabled:opacity-35"
            >
              CUE
            </button>
            <button
              type="button"
              disabled={!canPlay}
              onClick={() => djConsole.togglePlayDeck(deck.id)}
              data-active={deck.playing ? 'true' : 'false'}
              title={deck.playing ? 'Pausar deck' : 'Tocar deck'}
              className={`dj-pad-play w-13 h-13 rounded-full border-2 flex items-center justify-center cursor-pointer active:scale-95 transition-transform disabled:opacity-35 ${
                deck.playing ? 'border-ok text-ok' : 'border-ok/45 text-ok/85 dj-cue-ready'
              }`}
            >
              {deck.playing ? <Pause className="w-5 h-5 fill-current" /> : <Play className="w-5 h-5 fill-current ml-0.5" />}
            </button>
          </div>

          <button
            type="button"
            disabled={!canPlay}
            onClick={() => djConsole.setCuePoint(deck.id)}
            className="w-full h-6 rounded-md bg-well border border-line text-[10px] font-mono-studio text-muted hover:text-cue hover:border-cue/40 transition-colors cursor-pointer disabled:opacity-35"
          >
            MARCAR CUE AQUI
          </button>

          {/* Beat Jump */}
          <div className="grid grid-cols-4 gap-1 w-full">
            {[-8, -4, 4, 8].map((delta) => (
              <button
                key={delta}
                type="button"
                disabled={!canPlay}
                onClick={() => djConsole.beatJump(deck.id, delta)}
                className="h-6 rounded bg-well border border-line text-[10px] font-mono-studio text-muted hover:text-fg hover:border-line-strong cursor-pointer disabled:opacity-35"
              >
                {delta > 0 ? `+${delta}` : delta}
              </button>
            ))}
          </div>
        </div>

        {/* Jog Wheel 60fps */}
        <ConsoleJogWheel deck={deck} accentHex={accentHex} size={146} />

        {/* Pitch Fader ±12% */}
        <div className="flex flex-col items-center gap-1.5 w-[56px] shrink-0">
          <span className="text-[9.5px] font-mono-studio uppercase tracking-wider text-subtle">TEMPO</span>
          <div className="h-[116px] flex items-center justify-center">
            <input
              type="range"
              min={-12}
              max={12}
              step={0.1}
              value={deck.pitchPct}
              disabled={!canPlay}
              aria-label={`Pitch Deck ${deck.id}`}
              onChange={(e) => djConsole.setPitchPct(deck.id, parseFloat(e.target.value))}
              onDoubleClick={() => djConsole.setPitchPct(deck.id, 0)}
              className="dj-fader w-[108px] -rotate-90"
            />
          </div>
          <button
            type="button"
            disabled={!canPlay || deck.pitchPct === 0}
            onClick={() => djConsole.setPitchPct(deck.id, 0)}
            title="Zerar pitch (0.0%)"
            className="w-full py-0.5 rounded bg-well border border-line text-[10px] font-mono-studio text-fg hover:border-accent/50 disabled:opacity-50 cursor-pointer"
          >
            {deck.pitchPct >= 0 ? '+' : ''}
            {deck.pitchPct.toFixed(1)}%
          </button>
        </div>
      </div>

      {/* 8 Performance Pads (HOT CUES / AUTO LOOP / SLIP ROLL & TRICKS) */}
      <div className="studio-well rounded-xl p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            {(
              [
                { id: 'cues', label: 'HOT CUES' },
                { id: 'loop', label: 'AUTO LOOP' },
                { id: 'roll', label: 'ROLL & TRICKS' },
              ] as { id: PadBank; label: string }[]
            ).map((b) => (
              <button
                key={b.id}
                type="button"
                onClick={() => setPadBank(b.id)}
                className={`h-6 px-2 rounded text-[10px] font-mono-studio font-semibold tracking-wider transition-colors cursor-pointer ${
                  padBank === b.id
                    ? 'bg-raised text-fg border border-line-strong'
                    : 'text-subtle hover:text-muted border border-transparent'
                }`}
              >
                {b.label}
              </button>
            ))}
          </div>

          {deck.loop && (
            <button
              type="button"
              onClick={() => djConsole.clearLoop(deck.id)}
              className="h-6 px-2 rounded bg-warn/20 border border-warn/50 text-[10px] font-mono-studio font-bold text-warn hover:bg-warn/30 cursor-pointer"
            >
              SAIR LOOP ({formatBeatLen(deck.loop.beats)}b)
            </button>
          )}
        </div>

        {padBank === 'cues' && (
          <div className="grid grid-cols-4 gap-1.5">
            {Array.from({ length: 8 }).map((_, idx) => {
              const hc = deck.hotCues[idx];
              return (
                <button
                  key={idx}
                  type="button"
                  disabled={!canPlay || !hc}
                  onClick={() => hc && djConsole.jumpToHotCue(deck.id, hc.sec)}
                  style={
                    hc
                      ? {
                          borderColor: `${hc.color}66`,
                          background: `linear-gradient(180deg, ${hc.color}24 0%, ${hc.color}0c 100%)`,
                        }
                      : undefined
                  }
                  className="h-11 px-1.5 rounded-lg border border-line bg-panel/40 flex flex-col items-start justify-between py-1 text-left transition-all active:scale-95 cursor-pointer disabled:opacity-25 disabled:cursor-default hover:brightness-125"
                >
                  <span className="text-[9px] font-mono-studio font-bold" style={{ color: hc?.color ?? '#64748b' }}>
                    {String.fromCharCode(65 + idx)} {hc ? `· B${hc.beat}` : ''}
                  </span>
                  <span className="text-[10px] font-semibold text-fg truncate w-full">
                    {hc ? hc.label : '—'}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {padBank === 'loop' && (
          <div className="grid grid-cols-4 gap-1.5">
            {LOOP_LENGTHS.map((beats) => {
              const active = Boolean(deck.loop && !deck.loop.isSlipRoll && Math.abs(deck.loop.beats - beats) < 0.01);
              return (
                <button
                  key={beats}
                  type="button"
                  disabled={!canPlay}
                  onClick={() => djConsole.setBeatLoop(deck.id, beats)}
                  className={`h-11 rounded-lg border font-mono-studio font-bold text-xs flex flex-col items-center justify-center transition-all active:scale-95 cursor-pointer disabled:opacity-35 ${
                    active
                      ? 'bg-accent/25 border-accent text-accent shadow-[0_0_12px_-3px_rgba(34,211,238,0.65)]'
                      : 'bg-panel/60 border-line text-fg hover:bg-raised hover:border-line-strong'
                  }`}
                >
                  <span className="flex items-center gap-1">
                    <Repeat className="w-3 h-3" /> {formatBeatLen(beats)}b
                  </span>
                  <span className="text-[9px] font-normal text-subtle">{active ? 'ATIVO' : 'LOOP'}</span>
                </button>
              );
            })}
            <button
              type="button"
              disabled={!deck.loop}
              onClick={() => djConsole.halveLoop(deck.id)}
              className="h-11 rounded-lg border border-warn/40 bg-warn/10 text-warn font-mono-studio font-bold text-xs hover:bg-warn/20 active:scale-95 cursor-pointer disabled:opacity-30"
            >
              ½×
              <span className="block text-[9px] font-normal text-warn/80">ENCAIXAR</span>
            </button>
            <button
              type="button"
              disabled={!deck.loop}
              onClick={() => djConsole.doubleLoop(deck.id)}
              className="h-11 rounded-lg border border-ok/40 bg-ok/10 text-ok font-mono-studio font-bold text-xs hover:bg-ok/20 active:scale-95 cursor-pointer disabled:opacity-30"
            >
              2×
              <span className="block text-[9px] font-normal text-ok/80">DOBRAR</span>
            </button>
          </div>
        )}

        {padBank === 'roll' && (
          <div className="grid grid-cols-4 gap-1.5">
            {ROLL_LENGTHS.map((beats) => {
              const active = Boolean(deck.loop?.isSlipRoll && Math.abs(deck.loop.beats - beats) < 0.01);
              return (
                <button
                  key={beats}
                  type="button"
                  disabled={!canPlay || !deck.playing}
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    djConsole.startSlipRoll(deck.id, beats);
                  }}
                  onPointerUp={() => djConsole.stopSlipRoll(deck.id)}
                  onPointerCancel={() => djConsole.stopSlipRoll(deck.id)}
                  title="Segure para travar Slip Roll; ao soltar, a música continua exatamente no tempo certo"
                  className={`h-11 rounded-lg border font-mono-studio font-bold text-xs flex flex-col items-center justify-center transition-all cursor-pointer disabled:opacity-30 ${
                    active
                      ? 'bg-warn/30 border-warn text-warn shadow-[0_0_12px_-2px_rgba(251,191,36,0.7)]'
                      : 'bg-panel/60 border-warn/30 text-fg hover:bg-warn/15'
                  }`}
                >
                  <span>{formatBeatLen(beats)}b</span>
                  <span className="text-[8.5px] font-normal text-warn/90">SEGURAR</span>
                </button>
              );
            })}

            <button
              type="button"
              disabled={!canPlay}
              onClick={() => djConsole.triggerBackspin(deck.id)}
              className="h-11 rounded-lg border border-orange-500/45 bg-orange-500/15 text-orange-300 font-mono-studio font-bold text-[10px] hover:bg-orange-500/25 active:scale-95 cursor-pointer disabled:opacity-30"
            >
              BACKSPIN
              <span className="block text-[8.5px] font-normal opacity-80">SPINBACK</span>
            </button>
            <button
              type="button"
              disabled={!canPlay}
              onClick={() => djConsole.triggerVinylBrake(deck.id)}
              className="h-11 rounded-lg border border-deck-b/45 bg-deck-b/15 text-deck-b font-mono-studio font-bold text-[10px] hover:bg-deck-b/25 active:scale-95 cursor-pointer disabled:opacity-30"
            >
              BRAKE
              <span className="block text-[8.5px] font-normal opacity-80">FREIO VINIL</span>
            </button>
            <button
              type="button"
              onClick={() => djConsole.triggerNoiseRiser(4)}
              className="h-11 rounded-lg border border-fx/50 bg-fx/15 text-fx font-mono-studio font-bold text-[10px] hover:bg-fx/25 active:scale-95 cursor-pointer"
            >
              RISER 4b
              <span className="block text-[8.5px] font-normal opacity-80">SAMPLER</span>
            </button>
            <button
              type="button"
              onClick={() => djConsole.triggerSubDrop()}
              className="h-11 rounded-lg border border-indigo-400/50 bg-indigo-500/15 text-indigo-300 font-mono-studio font-bold text-[10px] hover:bg-indigo-500/25 active:scale-95 cursor-pointer"
            >
              SUB 808
              <span className="block text-[8.5px] font-normal opacity-80">IMPACTO</span>
            </button>
          </div>
        )}
      </div>

      {/* Atalhos para gravar CUE / Loop de volta no MixPlan */}
      {inPlan && canPlay && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-line/60 text-[11px]">
          <span className="text-[10px] font-mono-studio uppercase text-subtle mr-auto">Sincronizar com Mix:</span>
          <button
            type="button"
            onClick={() => onPushCue('cue_in')}
            className="px-2 py-0.5 rounded bg-well border border-line text-muted hover:text-accent hover:border-accent/45 cursor-pointer"
          >
            CUE → Entrada
          </button>
          <button
            type="button"
            onClick={() => onPushCue('cue_out')}
            className="px-2 py-0.5 rounded bg-well border border-line text-muted hover:text-deck-b hover:border-deck-b/45 cursor-pointer"
          >
            CUE → Saída
          </button>
          {deck.loop && !deck.loop.isSlipRoll && (
            <button
              type="button"
              onClick={onPushLoop}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-accent/15 border border-accent/45 text-accent hover:bg-accent/25 cursor-pointer"
            >
              <Save className="w-3 h-3" />
              Salvar Loop
            </button>
          )}
        </div>
      )}
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Console Jog Wheel (60fps per deck)                                         */
/* -------------------------------------------------------------------------- */

function ConsoleJogWheel({ deck, accentHex, size }: { deck: DeckState; accentHex: string; size: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const deckRef = useRef(deck);
  deckRef.current = deck;
  const dragRef = useRef<{ lastAngle: number } | null>(null);
  const [scratching, setScratching] = useState(false);

  useEffect(() => {
    let raf = 0;
    let fakeSpin = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (w > 0 && h > 0) {
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const d = deckRef.current;
          const pos = djConsole.getLiveDeckPosition(d.id);
          const meters = djConsole.sampleMeters();
          const lvl = d.id === 'A' ? meters.deckA : meters.deckB;

          if (d.trickActive === 'backspin') fakeSpin -= 0.48;
          else if (d.trickActive === 'brake') fakeSpin += 0.03;
          else fakeSpin = (pos / 1.8) * Math.PI * 2;

          const angle = fakeSpin - Math.PI / 2;
          const cx = w / 2;
          const cy = h / 2;
          const outerR = Math.min(cx, cy) - 2;

          // Anel externo recuado
          ctx.beginPath();
          ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
          ctx.fillStyle = '#05070c';
          ctx.fill();

          // Grip serrilhado
          const rimR = outerR - 5;
          for (let i = 0; i < 40; i++) {
            const a = (i / 40) * Math.PI * 2 + angle * 0.4;
            ctx.strokeStyle = i % 4 === 0 ? 'rgba(255,255,255,0.22)' : 'rgba(255,255,255,0.07)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(cx + Math.cos(a) * (outerR - 1), cy + Math.sin(a) * (outerR - 1));
            ctx.lineTo(cx + Math.cos(a) * (rimR + 0.5), cy + Math.sin(a) * (rimR + 0.5));
            ctx.stroke();
          }

          // Prato metálico / vinil
          const platterR = rimR - 1;
          const grad = ctx.createRadialGradient(cx - platterR * 0.25, cy - platterR * 0.25, 3, cx, cy, platterR);
          grad.addColorStop(0, '#242d40');
          grad.addColorStop(0.6, '#121824');
          grad.addColorStop(1, '#080b12');
          ctx.beginPath();
          ctx.arc(cx, cy, platterR, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();

          for (const f of [0.88, 0.78, 0.68]) {
            ctx.beginPath();
            ctx.arc(cx, cy, platterR * f, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(255,255,255,0.05)';
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }

          // Anel LED de status
          const ledR = platterR - 3.5;
          ctx.beginPath();
          ctx.arc(cx, cy, ledR, 0, Math.PI * 2);
          if (!d.trackId) {
            ctx.strokeStyle = 'rgba(148,163,184,0.14)';
            ctx.lineWidth = 2;
          } else if (d.loop) {
            ctx.strokeStyle = d.loop.isSlipRoll ? '#fbbf24' : '#22d3ee';
            ctx.lineWidth = 3;
          } else if (d.playing) {
            ctx.strokeStyle = accentHex;
            ctx.lineWidth = 2.2 + lvl * 2.2;
          } else {
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
            ctx.lineWidth = 2;
          }
          ctx.stroke();

          // Agulha giratória
          if (d.trackId) {
            const hubR = platterR * 0.44;
            const nx0 = cx + Math.cos(angle) * (hubR + 3);
            const ny0 = cy + Math.sin(angle) * (hubR + 3);
            const nx1 = cx + Math.cos(angle) * (ledR - 2);
            const ny1 = cy + Math.sin(angle) * (ledR - 2);
            ctx.beginPath();
            ctx.moveTo(nx0, ny0);
            ctx.lineTo(nx1, ny1);
            ctx.strokeStyle = d.playing ? '#ffffff' : 'rgba(248,250,252,0.65)';
            ctx.lineWidth = 2.4;
            ctx.lineCap = 'round';
            ctx.stroke();
          }

          // Display central do Jog
          const hubR = platterR * 0.44;
          ctx.beginPath();
          ctx.arc(cx, cy, hubR, 0, Math.PI * 2);
          ctx.fillStyle = '#070a10';
          ctx.fill();
          ctx.strokeStyle = 'rgba(255,255,255,0.12)';
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          if (!d.trackId) {
            ctx.font = '700 9px "SF Mono", ui-monospace, monospace';
            ctx.fillStyle = '#64748b';
            ctx.fillText(`DECK ${d.id}`, cx, cy);
          } else {
            const bpmNow = d.bpm * (1 + d.pitchPct / 100);
            ctx.font = '700 13px "SF Mono", ui-monospace, monospace';
            ctx.fillStyle = '#f0f4fa';
            ctx.fillText(bpmNow.toFixed(1), cx, cy - 5);
            ctx.font = '700 8px "SF Mono", ui-monospace, monospace';
            ctx.fillStyle = d.loop ? '#fbbf24' : accentHex;
            ctx.fillText(d.loop ? `LOOP ${formatBeatLen(d.loop.beats)}b` : d.musicalKey, cx, cy + 9);
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [accentHex]);

  const angleOf = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = canvasRef.current!.getBoundingClientRect();
    return Math.atan2(e.clientY - (r.top + r.height / 2), e.clientX - (r.left + r.width / 2));
  };

  return (
    <div style={{ width: size, height: size }} className="shrink-0 rounded-full">
      <canvas
        ref={canvasRef}
        onPointerDown={(e) => {
          if (!deck.trackId) return;
          e.preventDefault();
          setScratching(true);
          dragRef.current = { lastAngle: angleOf(e) };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!dragRef.current || !deck.trackId) return;
          const a = angleOf(e);
          let da = a - dragRef.current.lastAngle;
          if (da > Math.PI) da -= Math.PI * 2;
          if (da < -Math.PI) da += Math.PI * 2;
          dragRef.current.lastAngle = a;
          djConsole.seekDeck(deck.id, djConsole.getLiveDeckPosition(deck.id) + (da / (Math.PI * 2)) * 2.4);
        }}
        onPointerUp={() => {
          setScratching(false);
          dragRef.current = null;
        }}
        onPointerCancel={() => {
          setScratching(false);
          dragRef.current = null;
        }}
        onWheel={(e) => {
          if (!deck.trackId) return;
          e.preventDefault();
          djConsole.seekDeck(deck.id, djConsole.getLiveDeckPosition(deck.id) + (e.deltaY < 0 ? 0.25 : -0.25));
        }}
        title="Jog Wheel · Arraste em círculo ou use o scroll para fazer nudge/scrub"
        className={`w-full h-full block rounded-full touch-none ${
          !deck.trackId ? 'cursor-default' : scratching ? 'cursor-grabbing' : 'cursor-grab'
        }`}
      />
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* DJM-A9 Central 2-Channel Mixer                                             */
/* -------------------------------------------------------------------------- */

function MixerCenter({ state }: { state: ConsoleState }) {
  const deckA = state.decks.A;
  const deckB = state.decks.B;

  return (
    <section aria-label="Mixer Central" className="studio-panel rounded-xl p-3 flex flex-col justify-between gap-3">
      {/* 1. Isolador EQ 3 Bandas (Canal A | Canal B) */}
      <div className="grid grid-cols-[1fr_auto_1fr] gap-2 items-center">
        <ChannelEqColumn deck={deckA} color="#22d3ee" />
        <div className="flex flex-col items-center gap-3 text-[9px] font-mono-studio uppercase tracking-widest text-subtle py-2">
          <span className="h-[52px] flex items-center">HI</span>
          <span className="h-[52px] flex items-center">MID</span>
          <span className="h-[52px] flex items-center">LOW</span>
          <span className="h-[50px] flex items-center text-fx">CLR</span>
        </div>
        <ChannelEqColumn deck={deckB} color="#fb7185" />
      </div>

      {/* 2. Seletor de Sound Color FX */}
      <div className="studio-well rounded-lg p-2 space-y-1.5">
        <div className="flex items-center justify-between text-[9.5px] font-mono-studio uppercase tracking-wider text-subtle">
          <span>SOUND COLOR FX</span>
          <span className="text-fx">{COLOR_FX_ITEMS.find((c) => c.id === state.colorFxType)?.label}</span>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {COLOR_FX_ITEMS.map((fx) => {
            const active = state.colorFxType === fx.id;
            return (
              <button
                key={fx.id}
                type="button"
                title={fx.hint}
                onClick={() => djConsole.setColorFxType(fx.id)}
                className={`h-6 rounded text-[9.5px] font-mono-studio font-bold border transition-all cursor-pointer ${
                  active
                    ? 'bg-fx/25 border-fx text-fx shadow-[0_0_8px_-2px_rgba(167,139,250,0.65)]'
                    : 'bg-panel/70 border-line text-muted hover:text-fg'
                }`}
              >
                {fx.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 3. Faders de Canal + VU Meter Bridge (A | MST L/R | B) */}
      <div className="grid grid-cols-[1fr_92px_1fr] items-center gap-2 studio-well rounded-lg px-2 py-2.5">
        <VerticalChannelFader label="CH A" value={deckA.fader} accent="#22d3ee" onChange={(v) => djConsole.setDeckFader('A', v)} />
        <ConsoleVuBridge />
        <VerticalChannelFader label="CH B" value={deckB.fader} accent="#fb7185" onChange={(v) => djConsole.setDeckFader('B', v)} />
      </div>

      {/* 4. Unidade Beat FX (Echo / Reverb / Gate / Phaser / Flanger / Spiral) */}
      <div className="studio-well rounded-lg p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[9.5px] font-mono-studio font-bold uppercase tracking-wider text-fx flex items-center gap-1">
            <Sparkles className="w-3 h-3" /> BEAT FX
          </span>
          <div className="flex items-center gap-0.5">
            {(['A', 'MASTER', 'B'] as BeatFxTarget[]).map((tgt) => (
              <button
                key={tgt}
                type="button"
                onClick={() => djConsole.setBeatFxTarget(tgt)}
                className={`px-1.5 h-5 rounded text-[9px] font-mono-studio font-bold cursor-pointer ${
                  state.beatFxTarget === tgt
                    ? 'bg-accent/25 text-accent border border-accent/50'
                    : 'text-subtle hover:text-fg border border-transparent'
                }`}
              >
                {tgt === 'MASTER' ? 'MST' : tgt}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-3 gap-1">
          {BEAT_FX_ITEMS.map((item) => {
            const active = state.beatFxType === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => djConsole.setBeatFxType(item.id)}
                className={`h-6 rounded text-[9.5px] font-mono-studio font-semibold border cursor-pointer transition-colors ${
                  active
                    ? 'bg-raised border-fx/60 text-fg'
                    : 'bg-panel/50 border-line text-subtle hover:text-muted'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-2 pt-0.5">
          <div className="flex items-center gap-1">
            {[0.25, 0.5, 0.75, 1, 2].map((b) => (
              <button
                key={b}
                type="button"
                onClick={() => djConsole.setBeatFxBeats(b)}
                className={`px-1.5 h-6 rounded text-[9.5px] font-mono-studio cursor-pointer border ${
                  state.beatFxBeats === b
                    ? 'bg-raised border-accent/50 text-accent font-bold'
                    : 'bg-panel/40 border-line text-subtle hover:text-fg'
                }`}
              >
                {b === 0.25 ? '1/4' : b === 0.5 ? '1/2' : b === 0.75 ? '3/4' : `${b}`}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <RotaryKnob
              label="Beat FX Depth"
              value={state.beatFxDepth}
              min={0}
              max={1}
              defaultValue={0.55}
              bipolar={false}
              size={34}
              color="#a78bfa"
              onChange={(v) => djConsole.setBeatFxDepth(v)}
            />
            <button
              type="button"
              onClick={() => djConsole.toggleBeatFx()}
              className={`h-8 px-3 rounded-lg font-mono-studio font-bold text-[10.5px] border transition-all cursor-pointer flex items-center gap-1 ${
                state.beatFxOn
                  ? 'bg-fx text-base border-fx shadow-[0_0_14px_-2px_rgba(167,139,250,0.85)]'
                  : 'bg-panel border-line-strong text-muted hover:text-fg'
              }`}
            >
              <Zap className="w-3 h-3" />
              {state.beatFxOn ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>
      </div>

      {/* 5. Crossfader + Auto-Fade + Curva */}
      <div className="studio-well rounded-lg p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[9.5px] font-mono-studio uppercase tracking-wider text-subtle flex items-center gap-1">
            <ArrowLeftRight className="w-3 h-3 text-accent" /> CROSSFADER
          </span>
          <div className="flex items-center gap-0.5">
            {(['smooth', 'club', 'scratch'] as CrossfaderCurve[]).map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => djConsole.setCrossfaderCurve(c)}
                className={`px-1.5 h-5 rounded text-[9px] font-mono-studio uppercase cursor-pointer ${
                  state.crossfaderCurve === c
                    ? 'bg-raised text-fg border border-line-strong'
                    : 'text-subtle hover:text-muted border border-transparent'
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => djConsole.setCrossfader(-1)}
            className="text-[10px] font-mono-studio font-bold text-accent hover:underline cursor-pointer"
          >
            A
          </button>
          <input
            type="range"
            min={-1}
            max={1}
            step={0.01}
            value={state.crossfader}
            aria-label="Crossfader Deck A para Deck B"
            onChange={(e) => djConsole.setCrossfader(parseFloat(e.target.value))}
            onDoubleClick={() => djConsole.setCrossfader(0)}
            className="dj-fader flex-1"
          />
          <button
            type="button"
            onClick={() => djConsole.setCrossfader(1)}
            className="text-[10px] font-mono-studio font-bold text-deck-b hover:underline cursor-pointer"
          >
            B
          </button>
        </div>

        <div className="grid grid-cols-3 gap-1">
          <button
            type="button"
            onClick={() => djConsole.autoFadeTo(-1, 4.0)}
            className="h-6 rounded bg-panel/70 border border-accent/30 text-[10px] font-mono-studio text-accent hover:bg-accent/15 cursor-pointer"
          >
            AUTO → A
          </button>
          <button
            type="button"
            onClick={() => djConsole.setCrossfader(0)}
            className="h-6 rounded bg-panel/70 border border-line text-[10px] font-mono-studio text-muted hover:text-fg cursor-pointer"
          >
            CENTRO
          </button>
          <button
            type="button"
            onClick={() => djConsole.autoFadeTo(1, 4.0)}
            className="h-6 rounded bg-panel/70 border border-deck-b/30 text-[10px] font-mono-studio text-deck-b hover:bg-deck-b/15 cursor-pointer"
          >
            AUTO → B
          </button>
        </div>
      </div>
    </section>
  );
}

function ChannelEqColumn({ deck, color }: { deck: DeckState; color: string }) {
  const isDirty =
    deck.eqHigh !== 0 ||
    deck.eqMid !== 0 ||
    deck.eqLow !== 0 ||
    deck.colorKnob !== 0 ||
    deck.killHigh ||
    deck.killMid ||
    deck.killLow;

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="flex items-center gap-1.5">
        <span className="text-[10px] font-mono-studio font-bold" style={{ color }}>
          CH {deck.id}
        </span>
        <button
          type="button"
          disabled={!isDirty}
          onClick={() => djConsole.resetDeckEq(deck.id)}
          title={`Resetar EQ e Color do Canal ${deck.id}`}
          className="text-subtle hover:text-fg disabled:opacity-25 cursor-pointer"
        >
          <RotateCcw className="w-3 h-3" />
        </button>
      </div>

      {(
        [
          { band: 'high' as const, val: deck.eqHigh, killed: deck.killHigh, label: `Agudos Canal ${deck.id}` },
          { band: 'mid' as const, val: deck.eqMid, killed: deck.killMid, label: `Médios Canal ${deck.id}` },
          { band: 'low' as const, val: deck.eqLow, killed: deck.killLow, label: `Graves Canal ${deck.id}` },
        ] as const
      ).map((item) => (
        <div key={item.band} className="flex items-center gap-1.5">
          <RotaryKnob
            label={item.label}
            value={item.val}
            min={-1}
            max={1}
            defaultValue={0}
            size={36}
            color={color}
            muted={item.killed}
            onChange={(v) => djConsole.setDeckEq(deck.id, item.band, v)}
          />
          <button
            type="button"
            onClick={() => djConsole.toggleDeckKill(deck.id, item.band)}
            title={`Cortar totalmente ${item.band.toUpperCase()} do Deck ${deck.id}`}
            className={`w-7 h-5 rounded text-[8.5px] font-mono-studio font-bold border transition-colors cursor-pointer ${
              item.killed
                ? 'bg-bad/25 border-bad text-bad shadow-[0_0_8px_-2px_rgba(251,113,133,0.7)]'
                : 'bg-well border-line text-subtle hover:text-fg'
            }`}
          >
            KILL
          </button>
        </div>
      ))}

      {/* Color FX Knob */}
      <div className="pt-0.5">
        <RotaryKnob
          label={`Sound Color FX Canal ${deck.id}`}
          value={deck.colorKnob}
          min={-1}
          max={1}
          defaultValue={0}
          size={40}
          color="#a78bfa"
          negativeColor="#38bdf8"
          onChange={(v) => djConsole.setDeckColorKnob(deck.id, v)}
        />
      </div>
    </div>
  );
}

function VerticalChannelFader({
  label,
  value,
  accent,
  onChange,
}: {
  label: string;
  value: number;
  accent: string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex flex-col items-center gap-1">
      <span className="text-[9.5px] font-mono-studio font-bold" style={{ color: accent }}>
        {label}
      </span>
      <div className="h-[96px] flex items-center justify-center">
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={value}
          aria-label={`Fader ${label}`}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          onDoubleClick={() => onChange(1)}
          className="dj-fader w-[88px] -rotate-90"
        />
      </div>
      <span className="text-[9.5px] font-mono-studio text-subtle">{Math.round(value * 100)}%</span>
    </div>
  );
}

function ConsoleVuBridge() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const smooth = [0, 0, 0, 0];
    const peak = [0, 0, 0, 0];

    const draw = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (w > 0 && h > 0) {
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const m = djConsole.sampleMeters();
          const vals = [m.deckA, m.masterL, m.masterR, m.deckB];
          const labels = ['A', 'L', 'R', 'B'];
          const segs = 12;
          const colW = w / 4;
          const barW = Math.max(8, colW - 8);
          const meterH = h - 16;
          const segH = (meterH - (segs - 1) * 2) / segs;

          for (let c = 0; c < 4; c++) {
            smooth[c] = vals[c] > smooth[c] ? vals[c] : smooth[c] * 0.85;
            peak[c] = Math.max(smooth[c], peak[c] * 0.985);
            const lit = Math.round(smooth[c] * segs);
            const peakSeg = Math.min(segs - 1, Math.floor(peak[c] * segs));
            const x = c * colW + (colW - barW) / 2;

            for (let s = 0; s < segs; s++) {
              const y = meterH - (s + 1) * segH - s * 2;
              const isLit = s < lit || (peak[c] > 0.05 && s === peakSeg);
              const color =
                s >= segs - 2 ? '#fb7185' : s >= segs - 5 ? '#fbbf24' : c === 0 ? '#22d3ee' : c === 3 ? '#fb7185' : '#34d399';
              ctx.fillStyle = isLit ? color : 'rgba(255,255,255,0.07)';
              ctx.fillRect(x, y, barW, segH);
            }

            ctx.font = '700 8.5px "SF Mono", ui-monospace, monospace';
            ctx.fillStyle = c === 0 ? '#22d3ee' : c === 3 ? '#fb7185' : '#94a3b8';
            ctx.textAlign = 'center';
            ctx.fillText(labels[c], x + barW / 2, h - 3);
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  return <canvas ref={canvasRef} className="w-full h-[118px] block" />;
}

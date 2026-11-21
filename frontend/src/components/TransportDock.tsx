import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Lock,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { audioEngine, type PlayerState } from '../audio/player';
import { formatTimePrecise } from '../utils/music';
import { DjJogWheel } from './DjJogWheel';
import { CamelotBadge, IconButton, RotaryKnob } from './ui';

const DOCK_COMPACT_KEY = 'automix.djDockCompact';

const ACCENT_STYLE: Record<
  string,
  { badge: string; bar: string; hex: string }
> = {
  cyan: {
    badge: 'bg-accent/15 text-accent border-accent/35',
    bar: '#22d3ee',
    hex: '#22d3ee',
  },
  coral: {
    badge: 'bg-deck-b/15 text-deck-b border-deck-b/35',
    bar: '#fb7185',
    hex: '#fb7185',
  },
  violet: {
    badge: 'bg-fx/15 text-fx border-fx/35',
    bar: '#a78bfa',
    hex: '#a78bfa',
  },
  mint: {
    badge: 'bg-ok/15 text-ok border-ok/35',
    bar: '#34d399',
    hex: '#34d399',
  },
  amber: {
    badge: 'bg-cue/15 text-cue border-cue/35',
    bar: '#f59e0b',
    hex: '#f59e0b',
  },
};

export function TransportDock({ player }: { player: PlayerState }) {
  const [compact, setCompact] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(DOCK_COMPACT_KEY) === '1';
    } catch {
      return false;
    }
  });
  const [showRemaining, setShowRemaining] = useState(true);
  const [hoverSec, setHoverSec] = useState<number | null>(null);
  const [scrubbing, setScrubbing] = useState(false);

  const waveCanvasRef = useRef<HTMLCanvasElement>(null);
  const vuCanvasRef = useRef<HTMLCanvasElement>(null);
  const stateRef = useRef(player);
  stateRef.current = player;
  const hoverSecRef = useRef<number | null>(null);
  hoverSecRef.current = hoverSec;

  const toggleCompact = () => {
    setCompact((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(DOCK_COMPACT_KEY, next ? '1' : '0');
      } catch {
        // ignore
      }
      return next;
    });
  };

  // Atalhos de teclado DJ: Espaço = Play/Pause, C = CUE, L = Loop trecho/repeat, [ e ] = Beat Jump
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el?.isContentEditable) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const st = audioEngine.getState();
      if (!st.meta) return;

      if (e.code === 'Space') {
        e.preventDefault();
        void audioEngine.togglePlay();
      } else if (e.code === 'KeyC' && !e.repeat) {
        e.preventDefault();
        audioEngine.triggerCueDown();
      } else if (e.code === 'KeyL' && !e.repeat) {
        e.preventDefault();
        if (st.meta.highlightStart !== undefined && st.meta.highlightEnd !== undefined) {
          audioEngine.toggleHighlightLoop();
        } else {
          audioEngine.toggleLoop();
        }
      } else if (e.code === 'BracketLeft') {
        e.preventDefault();
        audioEngine.beatJump(-4);
      } else if (e.code === 'BracketRight') {
        e.preventDefault();
        audioEngine.beatJump(4);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'KeyC') {
        audioEngine.triggerCueUp();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  // Loop único de 60fps para Waveform/Espectro do Deck + Medidor VU Estéreo L/R com Peak-Hold
  useEffect(() => {
    let raf = 0;
    const smoothBars = new Array<number>(40).fill(0);
    let smoothL = 0;
    let smoothR = 0;
    let peakL = 0;
    let peakR = 0;
    let peakHoldL = 0;
    let peakHoldR = 0;

    const draw = () => {
      const st = stateRef.current;
      const { bars, rmsL, rmsR } = audioEngine.sampleMeter(40);
      const pos = audioEngine.getLivePlaybackPosition();
      const dur = st.duration;
      const accent = ACCENT_STYLE[st.meta?.accent ?? 'cyan'] ?? ACCENT_STYLE.cyan;

      for (let i = 0; i < bars.length; i++) {
        smoothBars[i] = bars[i] > smoothBars[i] ? bars[i] : smoothBars[i] * 0.84;
      }

      // 1. Canvas de Waveform RGB / Scrubber do Deck
      const wc = waveCanvasRef.current;
      const wctx = wc?.getContext('2d');
      if (wc && wctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = wc.clientWidth;
        const h = wc.clientHeight;
        if (w > 0 && h > 0) {
          if (wc.width !== Math.round(w * dpr) || wc.height !== Math.round(h * dpr)) {
            wc.width = Math.round(w * dpr);
            wc.height = Math.round(h * dpr);
          }
          wctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          wctx.clearRect(0, 0, w, h);

          const midY = h / 2;
          const pct = dur > 0 ? Math.max(0, Math.min(1, pos / dur)) : 0;
          const playX = pct * w;

          // Linha central sutil
          wctx.strokeStyle = 'rgba(255,255,255,0.06)';
          wctx.lineWidth = 1;
          wctx.beginPath();
          wctx.moveTo(0, midY);
          wctx.lineTo(w, midY);
          wctx.stroke();

          // Spans de transição do mix completo
          if (st.meta?.transitionSpans && dur > 0) {
            for (const [s, e] of st.meta.transitionSpans) {
              const x0 = (s / dur) * w;
              const x1 = (e / dur) * w;
              wctx.fillStyle = 'rgba(167, 139, 250, 0.16)';
              wctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
            }
          }

          // Região destacada (transição em audição ou janela FX)
          if (st.meta?.highlightStart !== undefined && st.meta?.highlightEnd !== undefined && dur > 0) {
            const x0 = (st.meta.highlightStart / dur) * w;
            const x1 = (st.meta.highlightEnd / dur) * w;
            wctx.fillStyle = 'rgba(167, 139, 250, 0.18)';
            wctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
            wctx.fillStyle = 'rgba(167, 139, 250, 0.8)';
            wctx.fillRect(x0, 0, Math.max(2, x1 - x0), 2);
            wctx.fillRect(x0, h - 2, Math.max(2, x1 - x0), 2);
          }

          // Região de Loop ativa
          if (st.loopRegion && dur > 0) {
            const lx0 = (st.loopRegion.start / dur) * w;
            const lx1 = (st.loopRegion.end / dur) * w;
            wctx.fillStyle = 'rgba(34, 211, 238, 0.18)';
            wctx.fillRect(lx0, 0, Math.max(3, lx1 - lx0), h);
            wctx.strokeStyle = '#22d3ee';
            wctx.lineWidth = 1.5;
            wctx.strokeRect(lx0 + 0.5, 0.5, Math.max(2, lx1 - lx0 - 1), h - 1);
          }

          const wf = st.meta?.waveform;
          if (wf && wf.amp.length > 0) {
            // Renderiza a forma de onda RGB de 3 bandas (estilo Rekordbox/CDJ)
            const bins = wf.amp.length;
            const stepX = w / bins;
            const barW = Math.max(1.1, stepX * 0.78);
            const maxHalf = h * 0.43;

            for (let i = 0; i < bins; i++) {
              const x = i * stepX;
              const a = wf.amp[i];
              const l = wf.low[i];
              const m = wf.mid[i];
              const hi = wf.high[i];
              const barH = Math.max(1.2, a * maxHalf);
              const sum = l + m + hi + 1e-4;
              const wl = l / sum;
              const wm = m / sum;
              const wh = hi / sum;

              const r = Math.round(Math.min(255, wl * 255 + wm * 34 + wh * 215));
              const g = Math.round(Math.min(255, wl * 112 + wm * 225 + wh * 230));
              const b = Math.round(Math.min(255, wl * 95 + wm * 238 + wh * 255));
              const passed = x <= playX;
              const alpha = passed ? 0.55 + 0.45 * a : 0.22 + 0.25 * a;

              wctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
              wctx.fillRect(x, midY - barH, barW, barH * 2);
            }
          } else {
            // Sem waveform pré-computado: espectro FFT espelhado + trilha de progresso
            const gap = 2;
            const n = smoothBars.length;
            const bw = Math.max(2, (w - gap * (n - 1)) / n);
            for (let i = 0; i < n; i++) {
              const x = i * (bw + gap);
              const v = smoothBars[i];
              const barH = Math.max(2, v * (h * 0.42));
              const passed = x <= playX;
              wctx.fillStyle = st.meta
                ? passed
                  ? accent.bar
                  : v > 0.04
                    ? 'rgba(148, 163, 184, 0.36)'
                    : 'rgba(148, 163, 184, 0.14)'
                : 'rgba(148, 163, 184, 0.09)';
              wctx.beginPath();
              wctx.roundRect(x, midY - barH, bw, barH * 2, 1);
              wctx.fill();
            }

            // Linha de progresso nítida na base
            if (st.meta) {
              wctx.fillStyle = 'rgba(255,255,255,0.08)';
              wctx.fillRect(0, h - 3, w, 3);
              wctx.fillStyle = accent.bar;
              wctx.fillRect(0, h - 3, playX, 3);
            }
          }

          // Marcador de CUE (triângulo âmbar)
          if (st.meta && dur > 0) {
            const cueX = Math.max(2, Math.min(w - 2, (st.cuePoint / dur) * w));
            wctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
            wctx.lineWidth = 1;
            wctx.beginPath();
            wctx.moveTo(cueX, 0);
            wctx.lineTo(cueX, h);
            wctx.stroke();

            wctx.fillStyle = '#f59e0b';
            wctx.beginPath();
            wctx.moveTo(cueX - 4, 0);
            wctx.lineTo(cueX + 4, 0);
            wctx.lineTo(cueX, 5);
            wctx.closePath();
            wctx.fill();
          }

          // Cursor de hover
          if (hoverSecRef.current !== null && dur > 0) {
            const hx = (hoverSecRef.current / dur) * w;
            wctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
            wctx.lineWidth = 1;
            wctx.beginPath();
            wctx.moveTo(hx, 0);
            wctx.lineTo(hx, h);
            wctx.stroke();
          }

          // Playhead ativo
          if (st.meta && dur > 0) {
            wctx.shadowColor = '#ffffff';
            wctx.shadowBlur = 8;
            wctx.strokeStyle = '#ffffff';
            wctx.lineWidth = 2;
            wctx.beginPath();
            wctx.moveTo(playX, 0);
            wctx.lineTo(playX, h);
            wctx.stroke();
            wctx.shadowBlur = 0;
          }
        }
      }

      // 2. Medidor VU Estéreo L/R segmentado com Peak-Hold (estilo DJM)
      const vc = vuCanvasRef.current;
      const vctx = vc?.getContext('2d');
      if (vc && vctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = vc.clientWidth;
        const h = vc.clientHeight;
        if (w > 0 && h > 0) {
          if (vc.width !== Math.round(w * dpr) || vc.height !== Math.round(h * dpr)) {
            vc.width = Math.round(w * dpr);
            vc.height = Math.round(h * dpr);
          }
          vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          vctx.clearRect(0, 0, w, h);

          smoothL = rmsL > smoothL ? rmsL : smoothL * 0.83;
          smoothR = rmsR > smoothR ? rmsR : smoothR * 0.83;

          if (smoothL >= peakL) {
            peakL = smoothL;
            peakHoldL = 28;
          } else if (peakHoldL > 0) {
            peakHoldL--;
          } else {
            peakL *= 0.93;
          }

          if (smoothR >= peakR) {
            peakR = smoothR;
            peakHoldR = 28;
          } else if (peakHoldR > 0) {
            peakHoldR--;
          } else {
            peakR *= 0.93;
          }

          const horizontal = w > h;
          const segs = 12;

          const segColor = (idx: number, lit: boolean) => {
            if (!lit) return 'rgba(255,255,255,0.07)';
            const frac = (idx + 1) / segs;
            if (frac > 0.84) return '#fb7185';
            if (frac > 0.65) return '#fbbf24';
            return '#34d399';
          };

          if (horizontal) {
            const gap = 2;
            const segW = (w - gap * (segs - 1)) / segs;
            const rowH = (h - 3) / 2;
            const channels = [
              { val: smoothL, peak: peakL, y: 0 },
              { val: smoothR, peak: peakR, y: rowH + 3 },
            ];
            for (const ch of channels) {
              const peakIdx = Math.min(segs - 1, Math.floor(ch.peak * segs));
              for (let i = 0; i < segs; i++) {
                const lit = ch.val >= (i + 0.5) / segs || (ch.peak > 0.05 && i === peakIdx);
                vctx.fillStyle = segColor(i, lit);
                vctx.beginPath();
                vctx.roundRect(i * (segW + gap), ch.y, segW, rowH, 1);
                vctx.fill();
              }
            }
          } else {
            const gap = 2;
            const segH = (h - gap * (segs - 1)) / segs;
            const colW = (w - 4) / 2;
            const channels = [
              { val: smoothL, peak: peakL, x: 0 },
              { val: smoothR, peak: peakR, x: colW + 4 },
            ];
            for (const ch of channels) {
              const peakIdx = Math.min(segs - 1, Math.floor(ch.peak * segs));
              for (let i = 0; i < segs; i++) {
                const lit = ch.val >= (i + 0.5) / segs || (ch.peak > 0.05 && i === peakIdx);
                const y = h - (i + 1) * segH - i * gap;
                vctx.fillStyle = segColor(i, lit);
                vctx.beginPath();
                vctx.roundRect(ch.x, y, colW, segH, 1);
                vctx.fill();
              }
            }
          }
        }
      }

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [compact]);

  const xToSec = (clientX: number) => {
    const el = waveCanvasRef.current;
    if (!el || player.duration <= 0) return 0;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    return ratio * player.duration;
  };

  const hasMeta = Boolean(player.meta);
  const accent = ACCENT_STYLE[player.meta?.accent ?? 'cyan'] ?? ACCENT_STYLE.cyan;
  const hasHighlight =
    player.meta?.highlightStart !== undefined && player.meta?.highlightEnd !== undefined;
  const highlightLoopActive = Boolean(
    hasHighlight &&
      player.loopRegion &&
      Math.abs(player.loopRegion.start - (player.meta?.highlightStart ?? 0)) < 0.05 &&
      Math.abs(player.loopRegion.end - (player.meta?.highlightEnd ?? 0)) < 0.05
  );
  const hasBpm = Boolean(player.meta?.bpm && player.meta.bpm > 0);
  const effectiveBpm = hasBpm ? player.meta!.bpm! * (1 + player.pitchPct / 100) : null;
  const remainingSec = Math.max(0, player.duration - player.currentTime);
  const dspActive = audioEngine.hasActiveDsp();

  const filterStatus =
    Math.abs(player.filterKnob) < 0.035
      ? 'FLAT'
      : player.filterKnob < 0
        ? `LPF ${Math.round(Math.abs(player.filterKnob) * 100)}%`
        : `HPF ${Math.round(player.filterKnob * 100)}%`;

  /* ---------------- MODO COMPACTO (60px) ---------------- */
  if (compact) {
    return (
      <footer
        aria-label="Dock de reprodução DJ (compacta)"
        className="dj-dock-shell h-[60px] shrink-0 px-3.5 flex items-center gap-3 z-20"
      >
        <DjJogWheel player={player} size={40} compact />

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            disabled={!hasMeta}
            onPointerDown={() => audioEngine.triggerCueDown()}
            onPointerUp={() => audioEngine.triggerCueUp()}
            onPointerLeave={() => audioEngine.triggerCueUp()}
            title="CUE (tecla C)"
            aria-label="CUE (tecla C)"
            data-lit={hasMeta ? 'true' : 'false'}
            className="dj-pad-cue w-8 h-8 rounded-full border-2 border-white/15 flex items-center justify-center text-[9px] font-mono-studio font-bold tracking-wider text-cue cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed"
          >
            CUE
          </button>
          <button
            type="button"
            disabled={!hasMeta}
            onClick={() => void audioEngine.togglePlay()}
            aria-label={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
            title={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
            data-active={player.playing ? 'true' : 'false'}
            className={`dj-pad-play w-9 h-9 rounded-full border-2 border-white/15 flex items-center justify-center text-ok cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
              hasMeta && !player.playing ? 'dj-cue-ready' : ''
            }`}
          >
            {player.playing ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current ml-0.5" />}
          </button>
        </div>

        <div className="w-[210px] shrink-0 min-w-0">
          {player.meta ? (
            <>
              <div className="flex items-center gap-1.5 min-w-0">
                <span className={`text-[9px] font-mono-studio font-bold px-1.5 py-0.5 rounded border shrink-0 uppercase ${accent.badge}`}>
                  {player.meta.deckLabel ?? player.meta.badge ?? 'DECK'}
                </span>
                <p className="text-[12.5px] font-medium text-fg truncate">{player.meta.title}</p>
              </div>
              <div className="flex items-center gap-2 mt-0.5 text-[11px] font-mono-studio text-subtle">
                {effectiveBpm && <span className="text-muted">{effectiveBpm.toFixed(1)} BPM</span>}
                {player.meta.musicalKey && <span>{player.meta.musicalKey}</span>}
                {!effectiveBpm && <span className="truncate font-sans">{player.meta.subtitle}</span>}
              </div>
            </>
          ) : (
            <p className="text-xs text-subtle">Deck pronto · escolha uma música</p>
          )}
        </div>

        {/* Scrubber compacto */}
        <div className="flex-1 min-w-0 flex items-center gap-2.5">
          <span className="text-[11px] font-mono-studio text-muted w-12 text-right">{formatTimePrecise(player.currentTime)}</span>
          <div className="relative flex-1 h-8 rounded-md dj-lcd overflow-hidden">
            <canvas
              ref={waveCanvasRef}
              onPointerDown={(e) => {
                if (!hasMeta || player.duration <= 0) return;
                setScrubbing(true);
                e.currentTarget.setPointerCapture(e.pointerId);
                audioEngine.seek(xToSec(e.clientX));
              }}
              onPointerMove={(e) => {
                if (!hasMeta || player.duration <= 0) return;
                const sec = xToSec(e.clientX);
                setHoverSec(sec);
                if (scrubbing) audioEngine.seek(sec);
              }}
              onPointerUp={() => setScrubbing(false)}
              onPointerLeave={() => {
                setHoverSec(null);
                setScrubbing(false);
              }}
              className={`w-full h-full block ${hasMeta ? 'cursor-pointer' : 'cursor-default'}`}
            />
          </div>
          <button
            type="button"
            onClick={() => setShowRemaining((v) => !v)}
            title="Alternar entre tempo restante e duração total"
            className="text-[11px] font-mono-studio text-subtle hover:text-fg w-13 text-left cursor-pointer"
          >
            {showRemaining && hasMeta ? `-${formatTimePrecise(remainingSec)}` : formatTimePrecise(player.duration)}
          </button>
        </div>

        {/* VU horizontal + Volume + Expandir */}
        <div className="flex items-center gap-2 shrink-0">
          <canvas ref={vuCanvasRef} aria-hidden className="w-[74px] h-[15px] block" />
          <IconButton
            label={player.muted || player.volume === 0 ? 'Ativar som' : 'Silenciar'}
            onClick={() => audioEngine.toggleMute()}
            className="w-7 h-7"
          >
            {player.muted || player.volume === 0 ? <VolumeX className="w-4 h-4 text-bad" /> : <Volume2 className="w-4 h-4" />}
          </IconButton>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={player.muted ? 0 : player.volume}
            aria-label="Volume master"
            onChange={(e) => audioEngine.setVolume(parseFloat(e.target.value))}
            className="dj-fader w-16"
          />
          <IconButton label="Expandir Console DJ" onClick={toggleCompact} className="w-7 h-7 border border-line bg-raised/60">
            <ChevronUp className="w-4 h-4" />
          </IconButton>
        </div>
      </footer>
    );
  }

  /* ---------------- MODO CONSOLE DJ COMPLETO (114px) ---------------- */
  return (
    <footer
      aria-label="Console DJ de reprodução e monitoração"
      className="dj-dock-shell h-[114px] shrink-0 px-3.5 py-2 flex items-center gap-3 z-20"
    >
      {/* 1. SEÇÃO DO PRATO (JOG WHEEL + CUE / PLAY PADS) */}
      <div className="flex items-center gap-3 shrink-0 pr-3 border-r border-line">
        <DjJogWheel player={player} size={86} />

        <div className="flex flex-col items-center gap-1.5">
          <div className="flex items-center gap-2">
            {/* Botão CUE estilo CDJ */}
            <button
              type="button"
              disabled={!hasMeta}
              onPointerDown={() => audioEngine.triggerCueDown()}
              onPointerUp={() => audioEngine.triggerCueUp()}
              onPointerLeave={() => audioEngine.triggerCueUp()}
              title="CUE (tecla C): tocando = volta ao CUE · pausado longe = define CUE · segure no CUE para ouvir"
              aria-label="CUE (tecla C)"
              data-lit={hasMeta ? 'true' : 'false'}
              className="dj-pad-cue w-11 h-11 rounded-full border-2 border-white/15 flex flex-col items-center justify-center text-cue transition-transform active:scale-95 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <span className="text-[10px] font-mono-studio font-bold tracking-wider leading-none">CUE</span>
            </button>

            {/* Botão PLAY/PAUSE estilo CDJ */}
            <button
              type="button"
              disabled={!hasMeta}
              onClick={() => void audioEngine.togglePlay()}
              aria-label={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
              title={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
              data-active={player.playing ? 'true' : 'false'}
              className={`dj-pad-play w-12 h-12 rounded-full border-2 border-white/15 flex items-center justify-center text-ok transition-transform active:scale-95 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                hasMeta && !player.playing ? 'dj-cue-ready' : ''
              }`}
            >
              {player.playing ? (
                <Pause className="w-[18px] h-[18px] fill-current" />
              ) : (
                <Play className="w-[18px] h-[18px] fill-current ml-0.5" />
              )}
            </button>
          </div>

          {/* Micro-linha de CUE SET / SYNC / REPEAT */}
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!hasMeta}
              onClick={() => audioEngine.setCuePoint()}
              title="Marcar ponto CUE na posição atual"
              className="h-5 px-1.5 rounded text-[10px] font-mono-studio font-semibold bg-well border border-line text-muted hover:text-cue hover:border-cue/40 transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            >
              SET CUE
            </button>
            <button
              type="button"
              disabled={!hasMeta}
              onClick={() => audioEngine.toggleLoop()}
              aria-pressed={player.loop}
              title={player.loop ? 'Repetir faixa: ligado' : 'Repetir faixa: desligado'}
              className={`h-5 px-1.5 rounded text-[10px] font-mono-studio font-semibold border inline-flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                player.loop
                  ? 'bg-accent/15 border-accent/45 text-accent'
                  : 'bg-well border-line text-muted hover:text-fg'
              }`}
            >
              <Repeat className="w-2.5 h-2.5" aria-hidden />
              RPT
            </button>
          </div>
        </div>
      </div>

      {/* 2. DISPLAY LCD DO DECK + WAVEFORM RGB SCRUBBER + BEAT JUMP / LOOP */}
      <div className="flex-1 min-w-[280px] h-full flex flex-col justify-between gap-1.5">
        {/* Linha superior LCD: Deck / Título / Tom / BPM / Tempo */}
        <div className="flex items-center justify-between gap-2 min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`text-[10px] font-mono-studio font-bold tracking-wider px-1.5 py-0.5 rounded border shrink-0 uppercase ${
                hasMeta ? accent.badge : 'bg-raised text-subtle border-line'
              }`}
            >
              {player.meta?.deckLabel ?? player.meta?.badge ?? 'STANDBY'}
            </span>
            {player.meta ? (
              <div className="min-w-0 flex items-baseline gap-2">
                <p className="text-[13px] font-semibold text-fg truncate tracking-[-0.01em]">{player.meta.title}</p>
                <span className="hidden xl:inline text-[11px] text-subtle truncate">{player.meta.subtitle}</span>
              </div>
            ) : (
              <p className="text-xs text-subtle truncate">
                Deck pronto · clique em Play em qualquer música, transição ou efeito
              </p>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {player.meta?.musicalKey && !player.meta.musicalKey.includes('→') && (
              <CamelotBadge musicalKey={player.meta.musicalKey} size="xs" />
            )}
            {player.meta?.musicalKey && player.meta.musicalKey.includes('→') && (
              <span className="text-[11px] font-mono-studio font-semibold px-1.5 py-0.5 rounded bg-fx/15 text-fx border border-fx/35">
                {player.meta.musicalKey}
              </span>
            )}
            {effectiveBpm && (
              <span className="text-[11px] font-mono-studio font-semibold text-fg px-1.5 py-0.5 rounded bg-well border border-line">
                {effectiveBpm.toFixed(1)} <span className="text-subtle font-normal">BPM</span>
              </span>
            )}
            <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-well border border-line font-mono-studio text-[11px]">
              <span className="text-fg">{formatTimePrecise(player.currentTime)}</span>
              <span className="text-subtle">/</span>
              <button
                type="button"
                onClick={() => setShowRemaining((v) => !v)}
                title="Clique para alternar tempo restante / duração total"
                className="text-muted hover:text-accent cursor-pointer"
              >
                {showRemaining && hasMeta ? `-${formatTimePrecise(remainingSec)}` : formatTimePrecise(player.duration)}
              </button>
            </div>
          </div>
        </div>

        {/* Waveform RGB interativo */}
        <div className="relative h-[44px] rounded-lg dj-lcd overflow-hidden">
          <canvas
            ref={waveCanvasRef}
            role="slider"
            tabIndex={hasMeta ? 0 : -1}
            aria-label="Posição da reprodução no deck"
            aria-valuemin={0}
            aria-valuemax={Math.round(player.duration)}
            aria-valuenow={Math.round(player.currentTime)}
            aria-valuetext={formatTimePrecise(player.currentTime)}
            onKeyDown={(e) => {
              if (player.duration <= 0) return;
              if (e.key === 'ArrowRight') audioEngine.seek(Math.min(player.duration, player.currentTime + 5));
              if (e.key === 'ArrowLeft') audioEngine.seek(Math.max(0, player.currentTime - 5));
            }}
            onPointerDown={(e) => {
              if (!hasMeta || player.duration <= 0) return;
              setScrubbing(true);
              e.currentTarget.setPointerCapture(e.pointerId);
              audioEngine.seek(xToSec(e.clientX));
            }}
            onPointerMove={(e) => {
              if (!hasMeta || player.duration <= 0) return;
              const sec = xToSec(e.clientX);
              setHoverSec(sec);
              if (scrubbing) audioEngine.seek(sec);
            }}
            onPointerUp={() => setScrubbing(false)}
            onPointerCancel={() => setScrubbing(false)}
            onPointerLeave={() => {
              setHoverSec(null);
              setScrubbing(false);
            }}
            className={`w-full h-full block touch-none ${hasMeta ? 'cursor-crosshair' : 'cursor-default'}`}
          />
          {hoverSec !== null && hasMeta && (
            <div className="pointer-events-none absolute top-1 right-1.5 px-1.5 py-0.5 rounded bg-well/90 border border-line text-[10px] font-mono-studio text-fg">
              {formatTimePrecise(hoverSec)}
            </div>
          )}
          {player.loopRegion && (
            <div className="pointer-events-none absolute top-1 left-1.5 px-1.5 py-0.5 rounded bg-accent/20 border border-accent/50 text-[9px] font-mono-studio font-bold text-accent tracking-wider uppercase">
              LOOP {player.loopRegion.label}
            </div>
          )}
        </div>

        {/* Micro-barra de Beat Jump + Auto-Loop / Loop Transição */}
        <div className="flex items-center justify-between gap-2 text-[10px] font-mono-studio">
          <div className="flex items-center gap-1">
            <span className="text-subtle uppercase tracking-wider mr-0.5 hidden xl:inline">Jump</span>
            {[
              { beats: -8, label: hasBpm ? '−8b' : '−4s' },
              { beats: -4, label: hasBpm ? '−4b' : '−2s' },
              { beats: 4, label: hasBpm ? '+4b' : '+2s' },
              { beats: 8, label: hasBpm ? '+8b' : '+4s' },
            ].map((j) => (
              <button
                key={j.beats}
                type="button"
                disabled={!hasMeta}
                onClick={() => audioEngine.beatJump(j.beats)}
                className="h-[20px] px-1.5 rounded bg-well border border-line text-muted hover:text-fg hover:border-line-strong transition-colors cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed"
              >
                {j.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            <span className="text-subtle uppercase tracking-wider mr-0.5 hidden xl:inline">Loop</span>
            {hasHighlight && (
              <button
                type="button"
                onClick={() => audioEngine.toggleHighlightLoop()}
                aria-pressed={highlightLoopActive}
                title="Repetir somente a janela da transição / efeito (tecla L)"
                className={`h-[20px] px-2 rounded border font-semibold transition-colors cursor-pointer ${
                  highlightLoopActive
                    ? 'bg-fx/20 border-fx text-fx'
                    : 'bg-well border-line text-muted hover:text-fx hover:border-fx/45'
                }`}
              >
                TRECHO
              </button>
            )}
            {[4, 8, 16].map((b) => {
              const active = player.loopRegion?.beats === b;
              return (
                <button
                  key={b}
                  type="button"
                  disabled={!hasMeta || !hasBpm}
                  onClick={() => audioEngine.setBeatLoop(b)}
                  aria-pressed={active}
                  title={hasBpm ? `Loop de ${b} batidas a partir do playhead` : 'Disponível quando o BPM é conhecido'}
                  className={`h-[20px] w-7 rounded border font-semibold transition-colors cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed ${
                    active
                      ? 'bg-accent/20 border-accent text-accent'
                      : 'bg-well border-line text-muted hover:text-fg hover:border-line-strong'
                  }`}
                >
                  {b}
                </button>
              );
            })}
            {player.loopRegion && (
              <button
                type="button"
                onClick={() => audioEngine.clearLoopRegion()}
                title="Sair do loop"
                className="h-[20px] px-1.5 rounded bg-bad/15 border border-bad/40 text-bad hover:bg-bad/25 transition-colors cursor-pointer"
              >
                EXIT
              </button>
            )}
          </div>
        </div>
      </div>

      {/* 3. MIXER CHANNEL STRIP EM TEMPO REAL (EQ 3 BANDAS + KILL + COLOR FILTER + PITCH) */}
      <div className="hidden lg:flex items-center gap-2.5 shrink-0 pl-3 border-l border-line">
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2 px-0.5">
            <span className="text-[9px] font-mono-studio font-semibold tracking-widest uppercase text-subtle">
              Monitor EQ · Color FX
            </span>
            <button
              type="button"
              onClick={() => audioEngine.resetMixer()}
              disabled={!dspActive}
              title="Voltar EQ, Filtro e Pitch para neutro (flat)"
              className={`h-4 px-1.5 rounded text-[9px] font-mono-studio font-bold inline-flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed ${
                dspActive
                  ? 'bg-cue/20 text-cue border border-cue/45 hover:bg-cue/30'
                  : 'text-subtle border border-transparent'
              }`}
            >
              <RotateCcw className="w-2.5 h-2.5" aria-hidden />
              FLAT
            </button>
          </div>

          <div className="flex items-start gap-2">
            {/* HI */}
            <EqChannel
              label="HI"
              short="H"
              value={player.eqHigh}
              killed={player.killHigh}
              color="#7dd3fc"
              onChange={(v) => audioEngine.setEq('high', v)}
              onKill={() => audioEngine.toggleKill('high')}
            />
            {/* MID */}
            <EqChannel
              label="MID"
              short="M"
              value={player.eqMid}
              killed={player.killMid}
              color="#22d3ee"
              onChange={(v) => audioEngine.setEq('mid', v)}
              onKill={() => audioEngine.toggleKill('mid')}
            />
            {/* LOW */}
            <EqChannel
              label="LOW"
              short="L"
              value={player.eqLow}
              killed={player.killLow}
              color="#fb7185"
              onChange={(v) => audioEngine.setEq('low', v)}
              onKill={() => audioEngine.toggleKill('low')}
            />

            {/* Divisor sutil */}
            <div className="w-px h-14 bg-line self-center mx-0.5" aria-hidden />

            {/* COLOR FILTER (LPF ← 0 → HPF) */}
            <div className="flex flex-col items-center w-[48px]">
              <RotaryKnob
                label="Color Filter (LPF / HPF)"
                value={player.filterKnob}
                color="#f59e0b"
                negativeColor="#22d3ee"
                size={40}
                formatValue={() => filterStatus}
                onChange={(v) => audioEngine.setFilterKnob(v)}
              />
              <button
                type="button"
                onClick={() => audioEngine.setFilterKnob(0)}
                title="Clique para zerar o Color Filter"
                className={`mt-1 h-4 px-1.5 rounded text-[9px] font-mono-studio font-bold tracking-wider border transition-colors cursor-pointer ${
                  Math.abs(player.filterKnob) < 0.035
                    ? 'bg-well border-line text-subtle hover:text-fg'
                    : player.filterKnob < 0
                      ? 'bg-accent/20 border-accent text-accent'
                      : 'bg-cue/20 border-cue text-cue'
                }`}
              >
                {Math.abs(player.filterKnob) < 0.035
                  ? 'FLT'
                  : player.filterKnob < 0
                    ? 'LPF'
                    : 'HPF'}
              </button>
            </div>
          </div>
        </div>

        {/* TEMPO / PITCH CONTROL */}
        <div className="hidden xl:flex flex-col justify-between w-[86px] h-[82px] pl-2.5 border-l border-line">
          <div className="flex items-center justify-between">
            <span className="text-[9px] font-mono-studio font-semibold tracking-widest uppercase text-subtle">
              Tempo
            </span>
            <button
              type="button"
              onClick={() => audioEngine.toggleKeyLock()}
              aria-pressed={player.keyLock}
              title={player.keyLock ? 'Key Lock ligado (mantém o tom ao mudar o BPM)' : 'Key Lock desligado (modo vinil)'}
              className={`h-4 px-1 rounded text-[9px] font-mono-studio font-bold inline-flex items-center gap-0.5 border transition-colors cursor-pointer ${
                player.keyLock
                  ? 'bg-accent/15 border-accent/45 text-accent'
                  : 'bg-well border-line text-subtle hover:text-fg'
              }`}
            >
              <Lock className="w-2.5 h-2.5" aria-hidden />
              KEY
            </button>
          </div>

          <input
            type="range"
            min={-8}
            max={8}
            step={0.1}
            value={player.pitchPct}
            aria-label="Ajuste de tempo (pitch)"
            onChange={(e) => audioEngine.setPitchPct(parseFloat(e.target.value))}
            onDoubleClick={() => audioEngine.resetPitch()}
            className="dj-fader w-full"
          />

          <div className="flex items-center justify-between text-[10px] font-mono-studio">
            <button
              type="button"
              onClick={() => audioEngine.resetPitch()}
              title="Voltar velocidade para 0.0%"
              className={`cursor-pointer transition-colors ${
                Math.abs(player.pitchPct) > 0.05 ? 'text-accent font-semibold' : 'text-muted hover:text-fg'
              }`}
            >
              {player.pitchPct > 0 ? '+' : ''}
              {player.pitchPct.toFixed(1)}%
            </button>
            <span className="text-[9px] text-subtle">±8%</span>
          </div>
        </div>
      </div>

      {/* 4. SEÇÃO MASTER: VU ESTÉREO L/R + VOLUME + RECOLHER */}
      <div className="flex items-center gap-2.5 shrink-0 pl-3 border-l border-line h-[84px]">
        {/* Dual Stereo L/R 12-Segment LED VU Meter */}
        <div className="flex flex-col items-center gap-1 h-full justify-center">
          <div className="p-1.5 rounded-md dj-lcd">
            <canvas ref={vuCanvasRef} aria-hidden className="w-[16px] h-[56px] block" />
          </div>
          <span className="text-[8px] font-mono-studio tracking-widest text-subtle leading-none">L · R</span>
        </div>

        {/* Master Volume + Recolher Dock */}
        <div className="flex flex-col justify-between h-full w-[92px]">
          <div className="flex items-center justify-between">
            <span className="text-[9px] font-mono-studio font-semibold tracking-widest uppercase text-subtle">
              Master
            </span>
            <IconButton
              label="Recolher Console DJ"
              onClick={toggleCompact}
              className="w-6 h-6 text-subtle hover:text-fg"
            >
              <ChevronDown className="w-3.5 h-3.5" />
            </IconButton>
          </div>

          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={player.muted ? 0 : player.volume}
            aria-label="Volume master"
            onChange={(e) => audioEngine.setVolume(parseFloat(e.target.value))}
            className="dj-fader w-full"
          />

          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={() => audioEngine.toggleMute()}
              aria-label={player.muted || player.volume === 0 ? 'Ativar som' : 'Silenciar'}
              className="inline-flex items-center gap-1 text-[10px] font-mono-studio text-muted hover:text-fg cursor-pointer"
            >
              {player.muted || player.volume === 0 ? (
                <VolumeX className="w-3.5 h-3.5 text-bad" />
              ) : (
                <Volume2 className="w-3.5 h-3.5 text-accent" />
              )}
              <span>{player.muted ? 'MUTE' : `${Math.round(player.volume * 100)}%`}</span>
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}

function EqChannel({
  label,
  short,
  value,
  killed,
  color,
  onChange,
  onKill,
}: {
  label: string;
  short: string;
  value: number;
  killed: boolean;
  color: string;
  onChange: (v: number) => void;
  onKill: () => void;
}) {
  const formatDb = (v: number) => {
    if (killed) return 'KILL';
    if (Math.abs(v) < 0.03) return '0 dB';
    const db = v > 0 ? v * 6 : -28 * Math.pow(Math.abs(v), 1.35);
    return `${db > 0 ? '+' : ''}${db.toFixed(1)} dB`;
  };

  return (
    <div className="flex flex-col items-center w-[42px]">
      <RotaryKnob
        label={`EQ ${label}`}
        value={value}
        color={color}
        muted={killed}
        size={40}
        formatValue={formatDb}
        onChange={onChange}
      />
      <button
        type="button"
        onClick={onKill}
        aria-pressed={killed}
        title={killed ? `Religar ${label}` : `Cortar (KILL) ${label}`}
        className={`mt-1 h-4 px-1.5 rounded text-[9px] font-mono-studio font-bold tracking-wider border transition-colors cursor-pointer ${
          killed
            ? 'bg-bad/25 border-bad text-bad shadow-[0_0_8px_-2px_rgba(251,113,133,0.65)]'
            : 'bg-well border-line text-subtle hover:text-fg hover:border-line-strong'
        }`}
      >
        {killed ? `×${short}` : label}
      </button>
    </div>
  );
}

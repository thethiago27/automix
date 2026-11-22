import { useEffect, useRef, useState } from 'react';
import type { BeatCut, EffectSpec, LoopSpec, TrackWaveformData } from '../types/studio';
import { EFFECT_META, SECTION_META, formatTime } from '../utils/music';

interface WaveformCanvasProps {
  data: TrackWaveformData;
  cueIn?: number;
  cueOut?: number;
  fxSpecs?: EffectSpec[];
  loops?: LoopSpec[];
  cuts?: BeatCut[];
  /** Opcional: janela destacada no FX Lab (em batidas) */
  fxWindow?: { startBeat: number; endBeat: number; color?: string };
  playheadSec: number | null;
  height?: number;
  onSeekSec?: (sec: number) => void;
  onChangeCues?: (cueIn: number, cueOut: number) => void;
  onClickBeat?: (beat: number) => void;
}

export function WaveformCanvas({
  data,
  cueIn,
  cueOut,
  fxSpecs = [],
  loops = [],
  cuts = [],
  fxWindow,
  playheadSec,
  height = 178,
  onSeekSec,
  onChangeCues,
  onClickBeat,
}: WaveformCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [canvasWidth, setCanvasWidth] = useState(0);

  // Redesenha quando o tamanho muda (janela redimensionada, painel aberto)
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setCanvasWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const [hoverSec, setHoverSec] = useState<number | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'in' | 'out' | null>(null);

  const beats = data.beats;
  const duration = Math.max(0.1, data.duration);

  const beatToSec = (b: number): number => {
    if (!beats.length) return (b * 60) / Math.max(1, data.bpm);
    const clamped = Math.max(0, Math.min(beats.length - 1, b));
    const lo = Math.floor(clamped);
    const hi = Math.min(beats.length - 1, lo + 1);
    const frac = clamped - lo;
    return beats[lo] * (1 - frac) + beats[hi] * frac;
  };

  const secToNearestBeat = (sec: number): number => {
    if (!beats.length) return Math.max(0, Math.round((sec * data.bpm) / 60));
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < beats.length; i++) {
      const d = Math.abs(beats[i] - sec);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const topRibbonH = 22;
    const bottomAxisH = 18;
    const waveTop = topRibbonH + 4;
    const waveH = h - topRibbonH - bottomAxisH - 8;
    const midY = waveTop + waveH / 2;

    const secToX = (sec: number) => Math.max(0, Math.min(w, (sec / duration) * w));

    // Background subtle depth
    ctx.fillStyle = '#06080d';
    ctx.fillRect(0, 0, w, h);

    // 1. Structural Sections Ribbon + subtle column tint
    for (const sec of data.sections) {
      const x0 = secToX(beatToSec(sec.start_beat));
      const x1 = secToX(beatToSec(sec.end_beat));
      const meta = SECTION_META[sec.label] ?? SECTION_META.verse;
      ctx.fillStyle = meta.fill;
      ctx.fillRect(x0, waveTop, Math.max(1, x1 - x0), waveH);

      // Top ribbon pill
      ctx.fillStyle = `${meta.color}28`;
      ctx.fillRect(x0 + 0.5, 2, Math.max(1, x1 - x0 - 1), topRibbonH - 4);
      ctx.fillStyle = meta.color;
      ctx.fillRect(x0 + 0.5, 2, Math.max(1, x1 - x0 - 1), 2);

      if (x1 - x0 > 38) {
        ctx.font = '600 9px "SF Mono", ui-monospace, monospace';
        ctx.fillStyle = meta.color;
        ctx.fillText(meta.label, x0 + 5, 14);
      }
    }

    // 2. Dimmed regions outside cue_in / cue_out
    if (cueIn !== undefined && cueOut !== undefined) {
      const xIn = secToX(beatToSec(cueIn));
      const xOut = secToX(beatToSec(cueOut));
      ctx.fillStyle = 'rgba(4, 6, 11, 0.58)';
      if (xIn > 0) ctx.fillRect(0, waveTop, xIn, waveH);
      if (xOut < w) ctx.fillRect(xOut, waveTop, w - xOut, waveH);
    }

    // 3. Beat Grid & Downbeats
    const downbeatSet = new Set(data.downbeats);
    for (let i = 0; i < beats.length; i++) {
      const x = secToX(beats[i]);
      const isDown = downbeatSet.has(i);
      ctx.strokeStyle = isDown ? 'rgba(255, 255, 255, 0.14)' : 'rgba(255, 255, 255, 0.035)';
      ctx.lineWidth = isDown ? 1 : 0.75;
      ctx.beginPath();
      ctx.moveTo(x, waveTop);
      ctx.lineTo(x, waveTop + waveH);
      ctx.stroke();

      if (isDown && i % 8 === 0) {
        ctx.font = '500 9px "SF Mono", ui-monospace, monospace';
        ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
        ctx.fillText(`B${i}`, x + 3, h - 5);
      }
    }

    // 4. Risers & Solo FX Regions
    for (const [r0, r1] of data.risers) {
      const x0 = secToX(beatToSec(r0));
      const x1 = secToX(beatToSec(r1));
      const grad = ctx.createLinearGradient(x0, 0, x1, 0);
      grad.addColorStop(0, 'rgba(251, 191, 36, 0.02)');
      grad.addColorStop(1, 'rgba(251, 191, 36, 0.18)');
      ctx.fillStyle = grad;
      ctx.fillRect(x0, waveTop, Math.max(2, x1 - x0), waveH);
    }

    for (const fx of fxSpecs) {
      const x0 = secToX(beatToSec(fx.at_beat));
      const x1 = secToX(beatToSec(fx.at_beat + fx.duration_beats));
      ctx.fillStyle = 'rgba(167, 139, 250, 0.22)';
      ctx.fillRect(x0, waveTop, Math.max(4, x1 - x0), waveH);
      ctx.strokeStyle = '#a78bfa';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x0, waveTop + 0.5, Math.max(4, x1 - x0), waveH - 1);
      ctx.font = '600 10px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#ddd6fe';
      ctx.fillText(EFFECT_META[fx.kind]?.title ?? fx.kind, x0 + 4, waveTop + 13);
    }

    // 4b. Solo Loops (cyan/emerald brackets)
    for (const lp of loops) {
      const x0 = secToX(beatToSec(lp.at_beat));
      const x1 = secToX(beatToSec(lp.at_beat + lp.length_beats));
      const lw = Math.max(5, x1 - x0);
      ctx.fillStyle = 'rgba(6, 182, 212, 0.20)';
      ctx.fillRect(x0, waveTop, lw, waveH);
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x0 + 0.5, waveTop + 0.5, lw - 1, waveH - 1);
      ctx.font = '700 9px "SF Mono", ui-monospace, monospace';
      ctx.fillStyle = '#67e8f9';
      ctx.fillText(`LOOP ${lp.length_beats}b ×${lp.repeats}`, x0 + 4, waveTop + waveH - 6);
    }

    // 4c. Internal Beat Cuts (dark hatched skip regions)
    for (const cut of cuts) {
      const x0 = secToX(beatToSec(cut.start_beat));
      const x1 = secToX(beatToSec(cut.end_beat));
      const cw = Math.max(5, x1 - x0);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.fillRect(x0, waveTop, cw, waveH);
      ctx.strokeStyle = 'rgba(251, 113, 133, 0.65)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0 + 0.5, waveTop + 0.5, cw - 1, waveH - 1);
      ctx.setLineDash([]);
      if (cw > 34) {
        ctx.font = '700 9px "SF Mono", ui-monospace, monospace';
        ctx.fillStyle = '#fda4af';
        ctx.fillText('CORTE', x0 + 4, waveTop + 26);
      }
    }

    // Optional FX Lab active target window
    if (fxWindow) {
      const x0 = secToX(beatToSec(fxWindow.startBeat));
      const x1 = secToX(beatToSec(fxWindow.endBeat));
      const col = fxWindow.color ?? '#a78bfa';
      ctx.fillStyle = `${col}2c`;
      ctx.fillRect(x0, waveTop, Math.max(4, x1 - x0), waveH);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x0 + 0.5, waveTop + 0.5, Math.max(4, x1 - x0 - 1), waveH - 1);
    }

    // 5. Center Axis Line
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    // 6. 3-Band RGB Rekordbox-Grade Waveform
    const { amp, low, mid, high } = data.waveform;
    const bins = amp.length;
    if (bins > 0) {
      const stepX = w / bins;
      const barW = Math.max(1.2, stepX * 0.78);
      const maxHalf = waveH * 0.45;

      for (let i = 0; i < bins; i++) {
        const a = amp[i];
        const l = low[i];
        const m = mid[i];
        const hi = high[i];
        const x = i * stepX;
        const barH = Math.max(1.5, a * maxHalf);

        // Spectral RGB blend: bass=coral/orange, mid=cyan/emerald, high=ice-white/violet
        const sum = l + m + hi + 1e-4;
        const wl = l / sum;
        const wm = m / sum;
        const wh = hi / sum;

        const r = Math.round(Math.min(255, wl * 255 + wm * 34 + wh * 210));
        const g = Math.round(Math.min(255, wl * 110 + wm * 225 + wh * 225));
        const b = Math.round(Math.min(255, wl * 95 + wm * 238 + wh * 255));

        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.52 + 0.46 * a})`;
        ctx.fillRect(x, midY - barH, barW, barH * 2);

        // Crisp high-frequency inner shimmer core
        if (hi > 0.35) {
          const innerH = barH * Math.min(0.55, hi * 0.6);
          ctx.fillStyle = `rgba(240, 249, 255, ${0.22 + 0.35 * hi})`;
          ctx.fillRect(x, midY - innerH, barW, innerH * 2);
        }
      }
    }

    // 7. Drop Marker
    if (data.drop !== null) {
      const dx = secToX(beatToSec(data.drop));
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(dx, waveTop);
      ctx.lineTo(dx, waveTop + waveH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.roundRect(dx - 18, waveTop + waveH - 16, 36, 14, 3);
      ctx.fill();
      ctx.fillStyle = '#090c14';
      ctx.font = '700 8px "SF Mono", ui-monospace, monospace';
      ctx.fillText('DROP', dx - 11, waveTop + waveH - 6);
    }

    // 8. Cue In / Cue Out Handles
    if (cueIn !== undefined) {
      const xIn = secToX(beatToSec(cueIn));
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xIn, waveTop);
      ctx.lineTo(xIn, waveTop + waveH);
      ctx.stroke();

      ctx.font = '700 9px -apple-system, BlinkMacSystemFont, sans-serif';
      const inLabel = 'ENTRADA';
      const inW = ctx.measureText(inLabel).width + 10;
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.roundRect(xIn, waveTop + 2, inW, 15, 3);
      ctx.fill();
      ctx.fillStyle = '#04232a';
      ctx.fillText(inLabel, xIn + 5, waveTop + 12.5);
    }

    if (cueOut !== undefined) {
      const xOut = secToX(beatToSec(cueOut));
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xOut, waveTop);
      ctx.lineTo(xOut, waveTop + waveH);
      ctx.stroke();

      ctx.font = '700 9px -apple-system, BlinkMacSystemFont, sans-serif';
      const outLabel = 'SAÍDA';
      const tagW = ctx.measureText(outLabel).width + 10;
      const tagX = Math.max(0, xOut - tagW);
      ctx.fillStyle = '#fb7185';
      ctx.beginPath();
      ctx.roundRect(tagX, waveTop + 2, tagW, 15, 3);
      ctx.fill();
      ctx.fillStyle = '#2a0710';
      ctx.fillText(outLabel, tagX + 5, waveTop + 12.5);
    }

    // 9. Hover cursor
    if (hoverSec !== null) {
      const hx = secToX(hoverSec);
      ctx.strokeStyle = 'rgba(255,255,255,0.28)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, waveTop);
      ctx.lineTo(hx, waveTop + waveH);
      ctx.stroke();
    }

    // 10. Active Playhead
    if (playheadSec !== null && playheadSec >= 0 && playheadSec <= duration) {
      const px = secToX(playheadSec);
      ctx.shadowColor = '#ffffff';
      ctx.shadowBlur = 10;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, waveTop - 2);
      ctx.lineTo(px, waveTop + waveH + 2);
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.moveTo(px - 5, waveTop - 2);
      ctx.lineTo(px + 5, waveTop - 2);
      ctx.lineTo(px, waveTop + 5);
      ctx.closePath();
      ctx.fill();
    }
  }, [data, cueIn, cueOut, fxSpecs, loops, cuts, fxWindow, playheadSec, hoverSec, duration, beats, canvasWidth]);

  const xToSec = (clientX: number): number => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.max(0, Math.min(duration, ((clientX - rect.left) / rect.width) * duration));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const sec = xToSec(e.clientX);
    if (onChangeCues && cueIn !== undefined && cueOut !== undefined) {
      const rect = canvasRef.current!.getBoundingClientRect();
      const xClick = e.clientX - rect.left;
      const xIn = (beatToSec(cueIn) / duration) * rect.width;
      const xOut = (beatToSec(cueOut) / duration) * rect.width;
      if (Math.abs(xClick - xIn) < 12) {
        setDraggingHandle('in');
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
        return;
      }
      if (Math.abs(xClick - xOut) < 12) {
        setDraggingHandle('out');
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
        return;
      }
    }
    if (onClickBeat) {
      onClickBeat(secToNearestBeat(sec));
    }
    if (onSeekSec) {
      onSeekSec(sec);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const sec = xToSec(e.clientX);
    setHoverSec(sec);
    if (draggingHandle && onChangeCues && cueIn !== undefined && cueOut !== undefined) {
      const beat = secToNearestBeat(sec);
      if (draggingHandle === 'in') {
        const nextIn = Math.max(0, Math.min(cueOut - 8, beat));
        if (nextIn !== cueIn) onChangeCues(nextIn, cueOut);
      } else {
        const maxB = Math.max(cueIn + 8, beats.length - 1);
        const nextOut = Math.max(cueIn + 8, Math.min(maxB, beat));
        if (nextOut !== cueOut) onChangeCues(cueIn, nextOut);
      }
    }
  };

  const handlePointerUp = () => {
    setDraggingHandle(null);
  };

  return (
    <div className="relative rounded-xl overflow-hidden studio-well">
      <canvas
        ref={canvasRef}
        style={{ height }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => {
          setHoverSec(null);
          setDraggingHandle(null);
        }}
        className={`w-full block ${draggingHandle ? 'cursor-ew-resize' : 'cursor-crosshair'}`}
      />
      {hoverSec !== null && (
        <div className="pointer-events-none absolute bottom-1.5 right-2.5 px-2 py-0.5 rounded bg-well/95 border border-line text-[11px] font-mono-studio text-fg">
          {formatTime(hoverSec)} · B{secToNearestBeat(hoverSec)}
        </div>
      )}
    </div>
  );
}

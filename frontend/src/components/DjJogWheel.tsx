import { useEffect, useRef, useState } from 'react';
import { audioEngine, type PlayerState } from '../audio/player';

interface DjJogWheelProps {
  player: PlayerState;
  size?: number;
  compact?: boolean;
}

const ACCENT_RGB: Record<string, [number, number, number]> = {
  cyan: [34, 211, 238],
  coral: [251, 113, 133],
  violet: [167, 139, 250],
  mint: [52, 211, 153],
  amber: [245, 158, 11],
};

/**
 * Jog Wheel estilo CDJ-3000:
 * - Gira a 33⅓ RPM (1.8s/volta) sincronizado com a reprodução e o pitch fader.
 * - Anel LED perimetral reativo à energia dos graves (FFT).
 * - Arraste circular ou horizontal para fazer scrub / nudge na faixa.
 */
export function DjJogWheel({ player, size = 82, compact = false }: DjJogWheelProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [scratching, setScratching] = useState(false);
  const dragRef = useRef<{
    lastAngle: number;
    lastX: number;
    wasPlaying: boolean;
  } | null>(null);
  const stateRef = useRef(player);
  stateRef.current = player;

  useEffect(() => {
    let raf = 0;
    let smoothBass = 0;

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

          const st = stateRef.current;
          const pos = audioEngine.getLivePlaybackPosition();
          const hasTrack = Boolean(st.meta);
          const { bassEnergy } = audioEngine.sampleMeter(8);
          smoothBass = bassEnergy > smoothBass ? bassEnergy : smoothBass * 0.84;

          const accentKey = st.meta?.accent ?? 'cyan';
          const [ar, ag, ab] = ACCENT_RGB[accentKey] ?? ACCENT_RGB.cyan;

          const cx = w / 2;
          const cy = h / 2;
          const outerR = Math.min(cx, cy) - 1.5;

          // 33⅓ RPM = 1.8s por revolução completa
          const angle = (pos / 1.8) * Math.PI * 2 - Math.PI / 2;

          // 1. Recesso metálico externo
          ctx.beginPath();
          ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
          ctx.fillStyle = '#06080d';
          ctx.fill();

          // 2. Anel serrilhado (grip de alumínio estilo CDJ)
          const rimR = outerR - (compact ? 2.5 : 4.5);
          const notches = compact ? 24 : 36;
          for (let i = 0; i < notches; i++) {
            const a = (i / notches) * Math.PI * 2 + angle * 0.35;
            const x0 = cx + Math.cos(a) * (outerR - 0.8);
            const y0 = cy + Math.sin(a) * (outerR - 0.8);
            const x1 = cx + Math.cos(a) * (rimR + 0.6);
            const y1 = cy + Math.sin(a) * (rimR + 0.6);
            ctx.strokeStyle = i % 3 === 0 ? 'rgba(255,255,255,0.22)' : 'rgba(255,255,255,0.08)';
            ctx.lineWidth = compact ? 1 : 1.3;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
          }

          // 3. Superfície do prato (vinil escuro com sulcos sutis)
          const platterR = rimR - 1;
          const platterGrad = ctx.createRadialGradient(cx - platterR * 0.25, cy - platterR * 0.25, 2, cx, cy, platterR);
          platterGrad.addColorStop(0, '#222a3c');
          platterGrad.addColorStop(0.55, '#121723');
          platterGrad.addColorStop(1, '#080b12');
          ctx.beginPath();
          ctx.arc(cx, cy, platterR, 0, Math.PI * 2);
          ctx.fillStyle = platterGrad;
          ctx.fill();

          // Sulcos concêntricos de vinil
          if (!compact) {
            for (const frac of [0.88, 0.78, 0.68]) {
              ctx.beginPath();
              ctx.arc(cx, cy, platterR * frac, 0, Math.PI * 2);
              ctx.strokeStyle = 'rgba(255,255,255,0.045)';
              ctx.lineWidth = 0.8;
              ctx.stroke();
            }
          }

          // 4. Anel LED perimetral (pulsa com grave quando tocando, âmbar em CUE/pausa)
          const ledR = platterR - (compact ? 2.5 : 3.5);
          ctx.beginPath();
          ctx.arc(cx, cy, ledR, 0, Math.PI * 2);
          if (!hasTrack) {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
            ctx.lineWidth = compact ? 1.5 : 2;
          } else if (st.playing) {
            const glow = 0.48 + smoothBass * 0.52;
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, ${glow.toFixed(2)})`;
            ctx.lineWidth = compact ? 2 : 2.3 + smoothBass * 1.1;
          } else {
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
            ctx.lineWidth = compact ? 1.8 : 2.1;
          }
          ctx.stroke();

          // 5. Arco de progresso no prato + ponteiro giratório de posição
          if (hasTrack && st.duration > 0) {
            const pct = Math.max(0, Math.min(1, pos / st.duration));
            const progR = compact ? platterR * 0.54 : platterR * 0.52;
            ctx.beginPath();
            ctx.arc(cx, cy, progR, -Math.PI / 2, -Math.PI / 2 + pct * Math.PI * 2);
            ctx.strokeStyle = `rgba(${ar}, ${ag}, ${ab}, 0.88)`;
            ctx.lineWidth = compact ? 2 : 2.4;
            ctx.lineCap = 'round';
            ctx.stroke();

            // Marcador branco giratório (como a agulha do display central do CDJ)
            const nx0 = cx + Math.cos(angle) * (progR + 2.5);
            const ny0 = cy + Math.sin(angle) * (progR + 2.5);
            const nx1 = cx + Math.cos(angle) * (ledR - 1.8);
            const ny1 = cy + Math.sin(angle) * (ledR - 1.8);
            ctx.beginPath();
            ctx.moveTo(nx0, ny0);
            ctx.lineTo(nx1, ny1);
            ctx.strokeStyle = st.playing ? '#ffffff' : 'rgba(248, 250, 252, 0.72)';
            ctx.lineWidth = compact ? 2 : 2.4;
            ctx.lineCap = 'round';
            ctx.stroke();

            // Ponto luminoso na ponta do marcador
            ctx.beginPath();
            ctx.arc(nx1, ny1, compact ? 1.5 : 2.1, 0, Math.PI * 2);
            ctx.fillStyle = st.playing ? `rgb(${ar}, ${ag}, ${ab})` : '#f59e0b';
            ctx.fill();
          }

          // 6. Display central do Jog (Hub CDJ)
          const hubR = platterR * 0.45;
          ctx.beginPath();
          ctx.arc(cx, cy, hubR, 0, Math.PI * 2);
          ctx.fillStyle = '#070a10';
          ctx.fill();
          ctx.strokeStyle = 'rgba(255,255,255,0.12)';
          ctx.lineWidth = 1;
          ctx.stroke();

          if (!compact) {
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            if (!hasTrack) {
              ctx.font = '700 8px "SF Mono", ui-monospace, monospace';
              ctx.fillStyle = '#58647c';
              ctx.fillText('DECK', cx, cy);
            } else if (st.meta?.bpm) {
              const effBpm = st.meta.bpm * (1 + st.pitchPct / 100);
              ctx.font = '700 10.5px "SF Mono", ui-monospace, monospace';
              ctx.fillStyle = '#f0f4fa';
              ctx.fillText(effBpm.toFixed(0), cx, cy - 3.5);
              ctx.font = '600 7px "SF Mono", ui-monospace, monospace';
              ctx.fillStyle = `rgb(${ar}, ${ag}, ${ab})`;
              ctx.fillText('BPM', cx, cy + 7.5);
            } else {
              ctx.font = '700 8px "SF Mono", ui-monospace, monospace';
              ctx.fillStyle = `rgb(${ar}, ${ag}, ${ab})`;
              ctx.fillText(st.meta?.deckLabel ?? 'PLAY', cx, cy);
            }
          } else {
            // Pino central no modo compacto
            ctx.beginPath();
            ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
            ctx.fillStyle = hasTrack ? `rgb(${ar}, ${ag}, ${ab})` : '#475569';
            ctx.fill();
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [compact]);

  const pointerAngle = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    return Math.atan2(e.clientY - cy, e.clientX - cx);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!player.meta || player.duration <= 0) return;
    e.preventDefault();
    setScratching(true);
    dragRef.current = {
      lastAngle: pointerAngle(e),
      lastX: e.clientX,
      wasPlaying: player.playing,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag || !player.meta || player.duration <= 0) return;

    const rect = canvasRef.current!.getBoundingClientRect();
    const dxCenter = e.clientX - (rect.left + rect.width / 2);
    const dyCenter = e.clientY - (rect.top + rect.height / 2);
    const dist = Math.hypot(dxCenter, dyCenter);

    let deltaSec = 0;
    if (dist > 10) {
      const a = pointerAngle(e);
      let dAngle = a - drag.lastAngle;
      if (dAngle > Math.PI) dAngle -= Math.PI * 2;
      if (dAngle < -Math.PI) dAngle += Math.PI * 2;
      drag.lastAngle = a;
      deltaSec = (dAngle / (Math.PI * 2)) * 3.6;
    } else {
      deltaSec = (e.clientX - drag.lastX) * 0.04;
    }
    drag.lastX = e.clientX;
    audioEngine.seek(audioEngine.getLivePlaybackPosition() + deltaSec);
  };

  const handlePointerUp = () => {
    setScratching(false);
    dragRef.current = null;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!player.meta || player.duration <= 0) return;
    e.preventDefault();
    const step = e.deltaY < 0 ? 0.35 : -0.35;
    audioEngine.seek(audioEngine.getLivePlaybackPosition() + step);
  };

  return (
    <div
      className="relative shrink-0 rounded-full"
      style={{ width: size, height: size }}
      title={
        player.meta
          ? 'Jog Wheel · Arraste em círculo ou use o scroll para fazer scrub/nudge na faixa'
          : 'Carregue uma música ou transição para usar o Jog Wheel'
      }
    >
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
        className={`w-full h-full block rounded-full touch-none ${
          !player.meta ? 'cursor-default' : scratching ? 'cursor-grabbing' : 'cursor-grab'
        }`}
      />
    </div>
  );
}

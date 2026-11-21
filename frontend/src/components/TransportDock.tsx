import { useEffect, useRef } from 'react';
import { Pause, Play, Repeat, Volume2, VolumeX } from 'lucide-react';
import { audioEngine, type PlayerState } from '../audio/player';
import { formatTimePrecise } from '../utils/music';
import { IconButton } from './ui';

export function TransportDock({ player }: { player: PlayerState }) {
  const meterRef = useRef<HTMLCanvasElement>(null);
  const progressRef = useRef<HTMLDivElement>(null);

  // Medidor de espectro em tempo real (só desenha enquanto há áudio)
  useEffect(() => {
    let raf = 0;
    const smooth = new Array<number>(24).fill(0);
    const draw = () => {
      const canvas = meterRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const { bars } = audioEngine.sampleMeter(24);
        const gap = 2;
        const bw = Math.max(2, (w - gap * (bars.length - 1)) / bars.length);
        for (let i = 0; i < bars.length; i++) {
          smooth[i] = bars[i] > smooth[i] ? bars[i] : smooth[i] * 0.85;
          const barH = Math.max(2, smooth[i] * h);
          ctx.fillStyle = smooth[i] > 0.03 ? 'rgba(34, 211, 238, 0.85)' : 'rgba(166, 174, 189, 0.16)';
          ctx.beginPath();
          ctx.roundRect(i * (bw + gap), h - barH, bw, barH, 1);
          ctx.fill();
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  // Espaço = tocar / pausar
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el?.isContentEditable) return;
      if (!audioEngine.getState().meta) return;
      e.preventDefault();
      void audioEngine.togglePlay();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const pct = player.duration > 0 ? Math.min(100, (player.currentTime / player.duration) * 100) : 0;
  const hl =
    player.meta?.highlightStart !== undefined && player.meta.highlightEnd !== undefined && player.duration > 0
      ? {
          left: (player.meta.highlightStart / player.duration) * 100,
          width: Math.max(1, ((player.meta.highlightEnd - player.meta.highlightStart) / player.duration) * 100),
        }
      : null;

  const seekTo = (clientX: number) => {
    if (!progressRef.current || player.duration <= 0) return;
    const rect = progressRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    audioEngine.seek(ratio * player.duration);
  };

  return (
    <footer className="h-16 shrink-0 px-4 border-t border-line bg-panel flex items-center gap-4 z-20">
      <div className="w-[280px] shrink-0 min-w-0 flex items-center gap-3">
        <button
          type="button"
          onClick={() => void audioEngine.togglePlay()}
          disabled={!player.meta}
          aria-label={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
          title={player.playing ? 'Pausar (espaço)' : 'Tocar (espaço)'}
          className="w-9 h-9 shrink-0 rounded-full flex items-center justify-center bg-fg text-base hover:bg-white transition-colors cursor-pointer disabled:bg-raised disabled:text-subtle disabled:cursor-not-allowed"
        >
          {player.playing ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current ml-0.5" />}
        </button>
        <div className="min-w-0">
          {player.meta ? (
            <>
              <p className="text-[13px] font-medium text-fg truncate">
                {player.meta.badge && <span className="text-subtle font-normal">{player.meta.badge} · </span>}
                {player.meta.title}
              </p>
              <p className="text-xs text-subtle truncate tabular-nums">{player.meta.subtitle}</p>
            </>
          ) : (
            <p className="text-[13px] text-subtle">Nada tocando</p>
          )}
        </div>
      </div>

      <div className="flex-1 min-w-0 flex items-center gap-3">
        <span className="text-xs text-muted tabular-nums w-12 text-right">{formatTimePrecise(player.currentTime)}</span>
        <div
          ref={progressRef}
          role="slider"
          tabIndex={player.meta ? 0 : -1}
          aria-label="Posição"
          aria-valuemin={0}
          aria-valuemax={Math.round(player.duration)}
          aria-valuenow={Math.round(player.currentTime)}
          aria-valuetext={formatTimePrecise(player.currentTime)}
          onClick={(e) => seekTo(e.clientX)}
          onKeyDown={(e) => {
            if (player.duration <= 0) return;
            if (e.key === 'ArrowRight') audioEngine.seek(Math.min(player.duration, player.currentTime + 5));
            if (e.key === 'ArrowLeft') audioEngine.seek(Math.max(0, player.currentTime - 5));
          }}
          className="group relative flex-1 h-5 flex items-center cursor-pointer"
        >
          <div className="relative w-full h-1.5 rounded-full bg-hover overflow-hidden">
            {hl && (
              <div
                className="absolute inset-y-0 bg-fg/20"
                style={{ left: `${hl.left}%`, width: `${hl.width}%` }}
                title="Trecho da transição"
              />
            )}
            <div className="absolute inset-y-0 left-0 bg-accent" style={{ width: `${pct}%` }} />
          </div>
          <div
            className="absolute w-3 h-3 rounded-full bg-white opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none"
            style={{ left: `calc(${pct}% - 6px)` }}
          />
        </div>
        <span className="text-xs text-subtle tabular-nums w-12">{formatTimePrecise(player.duration)}</span>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <IconButton
          label={player.loop ? 'Repetir: ligado' : 'Repetir: desligado'}
          aria-pressed={player.loop}
          onClick={() => audioEngine.toggleLoop()}
          className={player.loop ? 'text-accent' : ''}
        >
          <Repeat className="w-4 h-4" />
        </IconButton>
        <canvas ref={meterRef} aria-hidden className="w-[96px] h-6 block" />
        <IconButton
          label={player.volume === 0 ? 'Ativar som' : 'Silenciar'}
          onClick={() => audioEngine.setVolume(player.volume > 0 ? 0 : 0.9)}
        >
          {player.volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
        </IconButton>
        <input
          type="range"
          min={0}
          max={1}
          step={0.02}
          value={player.volume}
          aria-label="Volume"
          onChange={(e) => audioEngine.setVolume(parseFloat(e.target.value))}
          className="studio-slider w-20"
        />
      </div>
    </footer>
  );
}

import { useEffect, useRef } from 'react';
import { Pause, Play, Repeat, Volume2, VolumeX } from 'lucide-react';
import { audioEngine, type PlayerState } from '../audio/player';
import { formatTimePrecise } from '../utils/music';

interface TransportDockProps {
  player: PlayerState;
  masterLufs: number | null;
  masterPeak: number | null;
}

const ACCENT_MAP = {
  cyan: { pill: 'bg-cyan-400/20 text-cyan-200 border-cyan-400/35', bar: 'from-cyan-400 to-sky-300' },
  coral: { pill: 'bg-rose-400/20 text-rose-200 border-rose-400/35', bar: 'from-rose-400 to-orange-300' },
  violet: { pill: 'bg-violet-400/20 text-violet-200 border-violet-400/35', bar: 'from-violet-400 to-fuchsia-300' },
  mint: { pill: 'bg-emerald-400/20 text-emerald-200 border-emerald-400/35', bar: 'from-emerald-400 to-teal-300' },
  amber: { pill: 'bg-amber-400/20 text-amber-200 border-amber-400/35', bar: 'from-amber-400 to-yellow-300' },
};

export function TransportDock({ player, masterLufs, masterPeak }: TransportDockProps) {
  const fftCanvasRef = useRef<HTMLCanvasElement>(null);
  const progressRef = useRef<HTMLDivElement>(null);

  // Real-time 60fps FFT Spectrum + Stereo VU Canvas
  useEffect(() => {
    let raf = 0;
    const smoothBars = new Array<number>(36).fill(0);
    let smoothL = 0;
    let smoothR = 0;

    const draw = () => {
      const canvas = fftCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const dpr = window.devicePixelRatio || 1;
          const w = canvas.clientWidth;
          const h = canvas.clientHeight;
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const { bars, rmsL, rmsR } = audioEngine.sampleMeter(36);
          smoothL = Math.max(rmsL, smoothL * 0.86);
          smoothR = Math.max(rmsR, smoothR * 0.86);

          const spectrumW = w - 26;
          const gap = 2;
          const bw = Math.max(2, (spectrumW - gap * (bars.length - 1)) / bars.length);

          for (let i = 0; i < bars.length; i++) {
            const target = bars[i];
            smoothBars[i] = target > smoothBars[i] ? target : smoothBars[i] * 0.84;
            const val = smoothBars[i];
            const barH = Math.max(2, val * (h - 6));
            const x = i * (bw + gap);
            const y = h - barH - 2;

            // Color gradient: low=coral/amber, mid=cyan, high=violet
            const ratio = i / bars.length;
            let color = '#22d3ee';
            if (ratio < 0.25) color = '#fb7185';
            else if (ratio < 0.55) color = '#22d3ee';
            else color = '#a78bfa';

            ctx.fillStyle = val > 0.03 ? color : 'rgba(148,163,184,0.14)';
            ctx.beginPath();
            ctx.roundRect(x, y, bw, barH, 1.5);
            ctx.fill();
          }

          // Dual Stereo VU Meters (L / R)
          const vuX = spectrumW + 8;
          const vuW = 6;
          const drawVu = (x: number, level: number) => {
            ctx.fillStyle = 'rgba(255,255,255,0.06)';
            ctx.beginPath();
            ctx.roundRect(x, 2, vuW, h - 4, 2);
            ctx.fill();

            const fillH = Math.max(0, Math.min(1, level)) * (h - 4);
            if (fillH > 1) {
              const grad = ctx.createLinearGradient(0, h - 2, 0, 2);
              grad.addColorStop(0, '#34d399');
              grad.addColorStop(0.7, '#22d3ee');
              grad.addColorStop(0.92, '#fbbf24');
              grad.addColorStop(1, '#fb7185');
              ctx.fillStyle = grad;
              ctx.beginPath();
              ctx.roundRect(x, h - 2 - fillH, vuW, fillH, 2);
              ctx.fill();
            }
          };
          drawVu(vuX, smoothL);
          drawVu(vuX + 9, smoothR);
        }
      }
      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  // Spacebar shortcut for play/pause
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (!audioEngine.getState().meta) return;
      e.preventDefault();
      void audioEngine.togglePlay();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const accent = ACCENT_MAP[player.meta?.accent ?? 'cyan'];
  const pct = player.duration > 0 ? Math.min(100, (player.currentTime / player.duration) * 100) : 0;

  const hlStartPct =
    player.meta?.highlightStart !== undefined && player.duration > 0
      ? (player.meta.highlightStart / player.duration) * 100
      : null;
  const hlWidthPct =
    hlStartPct !== null && player.meta?.highlightEnd !== undefined && player.duration > 0
      ? Math.max(1, ((player.meta.highlightEnd - player.meta.highlightStart!) / player.duration) * 100)
      : null;

  const handleSeek = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!progressRef.current || player.duration <= 0) return;
    const rect = progressRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    audioEngine.seek(ratio * player.duration);
  };

  return (
    <footer className="h-[74px] shrink-0 px-4 border-t border-white/[0.08] bg-[#080b13]/96 backdrop-blur-xl flex items-center gap-4 z-20">
      {/* Now Playing Info */}
      <div className="w-[260px] shrink-0 min-w-0 flex items-center gap-3">
        <button
          onClick={() => void audioEngine.togglePlay()}
          disabled={!player.meta}
          title="Play / Pause (Espaço)"
          className={`w-10 h-10 shrink-0 rounded-xl flex items-center justify-center transition cursor-pointer ${
            player.meta
              ? player.playing
                ? 'bg-cyan-400 text-[#051018] shadow-[0_0_20px_rgba(34,211,238,0.55)]'
                : 'bg-white/[0.09] hover:bg-cyan-400/25 text-white border border-white/10'
              : 'bg-white/[0.04] text-slate-600 cursor-not-allowed'
          }`}
        >
          {player.playing ? (
            <Pause className="w-4 h-4 fill-current" />
          ) : (
            <Play className="w-4 h-4 fill-current ml-0.5" />
          )}
        </button>

        <div className="min-w-0 flex-1">
          {player.meta ? (
            <>
              <div className="flex items-center gap-1.5">
                {player.meta.badge && (
                  <span className={`px-1.5 py-0.2 rounded text-[9px] font-mono-studio font-semibold border ${accent.pill}`}>
                    {player.meta.badge}
                  </span>
                )}
                <p className="text-xs font-semibold text-white truncate">{player.meta.title}</p>
              </div>
              <p className="text-[11px] text-slate-400 truncate mt-0.5 font-mono-studio">
                {player.meta.subtitle}
              </p>
            </>
          ) : (
            <>
              <p className="text-xs font-medium text-slate-400">Deck em espera</p>
              <p className="text-[11px] text-slate-500">Clique em Play em uma faixa ou virada</p>
            </>
          )}
        </div>
      </div>

      {/* Center Scrub Timeline */}
      <div className="flex-1 flex flex-col gap-1.5 min-w-0">
        <div className="flex items-center justify-between text-[11px] font-mono-studio text-slate-400">
          <span className="text-slate-200">{formatTimePrecise(player.currentTime)}</span>
          <div className="flex items-center gap-2">
            {masterLufs !== null && (
              <span className="px-2 py-0.5 rounded bg-white/[0.04] border border-white/[0.06] text-[10px] text-slate-300">
                MASTER <span className="text-emerald-300">{masterLufs.toFixed(1)} LUFS</span>
                {masterPeak !== null && (
                  <span className="text-slate-400"> · {masterPeak.toFixed(1)} dBTP</span>
                )}
              </span>
            )}
            <button
              onClick={() => audioEngine.toggleLoop()}
              title="Loop contínuo"
              className={`p-1 rounded transition cursor-pointer ${
                player.loop ? 'text-cyan-300 bg-cyan-400/15' : 'text-slate-500 hover:text-slate-300'
              }`}
            >
              <Repeat className="w-3.5 h-3.5" />
            </button>
          </div>
          <span>{formatTimePrecise(player.duration)}</span>
        </div>

        <div
          ref={progressRef}
          onClick={handleSeek}
          className="relative h-2.5 rounded-full bg-white/[0.07] cursor-pointer overflow-hidden group"
        >
          {/* Optional transition/FX highlighted span */}
          {hlStartPct !== null && hlWidthPct !== null && (
            <div
              className="absolute top-0 bottom-0 bg-violet-400/30 border-x border-violet-300/60 pointer-events-none"
              style={{ left: `${hlStartPct}%`, width: `${hlWidthPct}%` }}
            />
          )}
          <div
            className={`absolute top-0 bottom-0 left-0 rounded-full bg-gradient-to-r ${accent.bar}`}
            style={{ width: `${pct}%` }}
          />
          <div
            className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full bg-white shadow-[0_0_10px_rgba(255,255,255,0.9)] opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none"
            style={{ left: `calc(${pct}% - 6px)` }}
          />
        </div>
      </div>

      {/* Real-time FFT Spectrum + Stereo VU + Volume */}
      <div className="flex items-center gap-3 shrink-0">
        <div className="w-[188px] h-10 rounded-lg bg-[#0d121d] border border-white/[0.06] px-2 py-1">
          <canvas ref={fftCanvasRef} className="w-full h-full block" />
        </div>

        <div className="flex items-center gap-1.5 w-[96px]">
          <button
            onClick={() => audioEngine.setVolume(player.volume > 0 ? 0 : 0.9)}
            className="text-slate-400 hover:text-slate-200 transition cursor-pointer"
          >
            {player.volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={player.volume}
            onChange={(e) => audioEngine.setVolume(parseFloat(e.target.value))}
            className="studio-slider w-full"
          />
        </div>
      </div>
    </footer>
  );
}

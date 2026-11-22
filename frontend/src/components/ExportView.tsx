import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Download, ExternalLink, FileAudio, FolderOpen, Image, Pause, Play } from 'lucide-react';
import { getNativeBridge } from '../api/client';
import type { MixPlanData, RenderResultData } from '../types/studio';
import { formatTime } from '../utils/music';
import { Button, EmptyState, FieldLabel, Switch, inputClass } from './ui';

interface ExportViewProps {
  plan: MixPlanData | null;
  lastRender: RenderResultData | null;
  hasFfmpeg: boolean;
  isBusy: boolean;
  isRendering: boolean;
  isPlayingMaster: boolean;
  masterPlayheadSec: number | null;
  onRender: (opts: { format: string; output_path: string | null; include_preview: boolean }) => void;
  onPlayMaster: (startSec?: number) => void;
  onPause: () => void;
  onPlayTransitionsPreview: () => void;
  onOpenDiagnostic: () => void;
  onGoToMix: () => void;
}

const FORMATS = [
  { id: 'wav', label: 'WAV', spec: '24-bit PCM', hint: 'Sem perda, padrão de estúdio e CDJ' },
  { id: 'flac', label: 'FLAC', spec: 'Lossless', hint: 'Sem perda com compressão leve' },
  { id: 'mp3', label: 'MP3', spec: '320 kbps', hint: 'Compatível com qualquer player' },
  { id: 'm4a', label: 'M4A', spec: 'AAC', hint: 'Compacto (requer ffmpeg)' },
];

export function ExportView({
  plan,
  lastRender,
  hasFfmpeg,
  isBusy,
  isRendering,
  isPlayingMaster,
  masterPlayheadSec,
  onRender,
  onPlayMaster,
  onPause,
  onPlayTransitionsPreview,
  onOpenDiagnostic,
  onGoToMix,
}: ExportViewProps) {
  const [format, setFormat] = useState('wav');
  const [outputPath, setOutputPath] = useState('');
  const [includePreview, setIncludePreview] = useState(true);
  const bridge = getNativeBridge();

  if (!plan) {
    return (
      <EmptyState
        icon={<FileAudio className="w-7 h-7" />}
        title="Nada para exportar ainda"
        actions={
          <Button variant="primary" size="lg" onClick={onGoToMix} icon={<ArrowRight className="w-4 h-4" />}>
            Criar o mix
          </Button>
        }
      >
        Crie o mix primeiro. Depois é só escolher o formato de masterização e exportar.
      </EmptyState>
    );
  }

  const pickDest = async () => {
    if (!bridge) return;
    const picked = await bridge.save_audio_dialog(`automix_set.${format}`);
    if (picked) setOutputPath(picked);
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[820px] mx-auto p-6 space-y-6">
        <div>
          <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-accent">
            Masterização &amp; Render
          </span>
          <h1 className="text-xl font-semibold text-fg tracking-[-0.02em] mt-0.5">Exportar Master</h1>
          <p className="text-[13px] text-muted mt-0.5 tabular-nums">
            Gera um único arquivo contínuo com as {plan.tracks.length} faixas (~{formatTime(plan.estimated_duration_sec)}),
            normalizado para <span className="font-mono-studio text-fg">{plan.master.target_lufs} LUFS</span> e true peak{' '}
            <span className="font-mono-studio text-fg">{plan.master.true_peak_db} dBTP</span>.
          </p>
        </div>

        <section className="studio-panel rounded-xl p-5 space-y-5">
          <div>
            <FieldLabel>Formato de saída</FieldLabel>
            <div role="radiogroup" aria-label="Formato do arquivo" className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {FORMATS.map((f) => {
                const active = format === f.id;
                const disabled = f.id === 'm4a' && !hasFfmpeg;
                return (
                  <button
                    key={f.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={disabled}
                    onClick={() => setFormat(f.id)}
                    className={`p-3 rounded-xl border text-left transition-all cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
                      active
                        ? 'bg-accent-soft border-accent/55 shadow-[inset_0_1px_0_rgba(34,211,238,0.2)]'
                        : 'bg-well/50 border-line hover:bg-raised/70 hover:border-line-strong'
                    }`}
                  >
                    <div className="flex items-baseline justify-between gap-1">
                      <span className={`text-sm font-mono-studio font-bold ${active ? 'text-accent' : 'text-fg'}`}>
                        {f.label}
                      </span>
                      <span className="text-[10px] font-mono-studio text-subtle">{f.spec}</span>
                    </div>
                    <span className="block mt-1 text-[11px] text-muted leading-snug">{f.hint}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <FieldLabel htmlFor="export-dest">Destino do arquivo</FieldLabel>
            <div className="flex gap-2">
              <input
                id="export-dest"
                type="text"
                value={outputPath}
                onChange={(e) => setOutputPath(e.target.value)}
                placeholder={`Pasta do projeto (renders/automix_set.${format})`}
                className={`${inputClass} font-mono-studio`}
              />
              {bridge && (
                <Button variant="secondary" onClick={() => void pickDest()} icon={<FolderOpen className="w-4 h-4" />}>
                  Escolher…
                </Button>
              )}
            </div>
          </div>

          <div className="border-t border-line pt-3">
            <Switch
              checked={includePreview}
              onChange={setIncludePreview}
              label="Gerar também prévia só das transições + relatório visual"
              hint="Cria um arquivo curto costurando cada transição e um gráfico PNG com espectrogramas e curvas."
            />
          </div>

          <Button
            variant="primary"
            size="lg"
            className="w-full"
            loading={isRendering}
            disabled={isBusy && !isRendering}
            onClick={() => onRender({ format, output_path: outputPath.trim() || null, include_preview: includePreview })}
            icon={<Download className="w-4 h-4" />}
          >
            {isRendering ? 'Renderizando master…' : `Exportar mix em ${format.toUpperCase()}`}
          </Button>
        </section>

        {lastRender && (
          <section aria-labelledby="last-export" className="studio-panel rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-ok">
                  Master pronto
                </span>
                <h2 id="last-export" className="text-base font-semibold text-fg">
                  Último arquivo exportado
                </h2>
              </div>
              {isPlayingMaster ? (
                <Button variant="primary" onClick={onPause} icon={<Pause className="w-4 h-4 fill-current" />}>
                  Pausar master
                </Button>
              ) : (
                <Button variant="primary" onClick={() => onPlayMaster()} icon={<Play className="w-4 h-4 fill-current" />}>
                  Ouvir no Deck DJ
                </Button>
              )}
            </div>

            {/* Waveform RGB interativo do Master renderizado com spans de transições */}
            {lastRender.waveform?.amp?.length > 0 && (
              <div className="space-y-1.5">
                <MasterWaveformCanvas
                  render={lastRender}
                  playheadSec={masterPlayheadSec}
                  onSeekSec={(sec) => onPlayMaster(sec)}
                />
                <p className="text-[11px] text-subtle flex items-center justify-between">
                  <span>Clique na forma de onda para saltar para qualquer trecho do set no Deck DJ.</span>
                  <span className="inline-flex items-center gap-1.5 font-mono-studio text-fx">
                    <span className="w-2 h-2 rounded-xs bg-fx/70" aria-hidden />
                    {lastRender.transition_spans_sec.length} transições destacadas
                  </span>
                </p>
              </div>
            )}

            <dl className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div className="studio-well rounded-lg px-3 py-2">
                <dt className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle">Duração</dt>
                <dd className="mt-0.5 text-sm font-mono-studio font-semibold text-fg">
                  {formatTime(lastRender.duration_seconds)}
                </dd>
              </div>
              <div className="studio-well rounded-lg px-3 py-2" title="Volume médio percebido (EBU R128)">
                <dt className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle">Loudness</dt>
                <dd className="mt-0.5 text-sm font-mono-studio font-semibold text-ok">
                  {lastRender.lufs.toFixed(1)} LUFS
                </dd>
              </div>
              <div className="studio-well rounded-lg px-3 py-2" title="Pico real máximo (true peak)">
                <dt className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle">True Peak</dt>
                <dd className="mt-0.5 text-sm font-mono-studio font-semibold text-fg">
                  {lastRender.true_peak_db.toFixed(1)} dBTP
                </dd>
              </div>
              <div className="studio-well rounded-lg px-3 py-2">
                <dt className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle">Sample Rate</dt>
                <dd className="mt-0.5 text-sm font-mono-studio font-semibold text-fg">
                  {(lastRender.sr / 1000).toFixed(1)} kHz
                </dd>
              </div>
            </dl>

            <p className="selectable px-3 py-2 rounded-lg studio-well text-xs font-mono-studio text-muted break-all">
              {lastRender.exported_path}
            </p>

            <div className="flex flex-wrap gap-2">
              {lastRender.preview_url && (
                <Button variant="secondary" onClick={onPlayTransitionsPreview} icon={<Play className="w-4 h-4" />}>
                  Ouvir só as transições
                </Button>
              )}
              {lastRender.diagnostic_url && (
                <Button variant="secondary" onClick={onOpenDiagnostic} icon={<Image className="w-4 h-4" />}>
                  Relatório visual
                </Button>
              )}
              {bridge && (
                <Button
                  variant="ghost"
                  onClick={() => void bridge.reveal_in_finder(lastRender.exported_path)}
                  icon={<ExternalLink className="w-4 h-4" />}
                >
                  Mostrar no Finder
                </Button>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

/** Forma de onda RGB do Master renderizado com destaque das zonas de transição e seek direto. */
function MasterWaveformCanvas({
  render,
  playheadSec,
  onSeekSec,
}: {
  render: RenderResultData;
  playheadSec: number | null;
  onSeekSec: (sec: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const [hoverSec, setHoverSec] = useState<number | null>(null);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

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

    const dur = Math.max(0.1, render.duration_seconds);
    const midY = h / 2;

    // Zonas de transição
    for (const [s, e] of render.transition_spans_sec) {
      const x0 = (s / dur) * w;
      const x1 = (e / dur) * w;
      ctx.fillStyle = 'rgba(167, 139, 250, 0.2)';
      ctx.fillRect(x0, 0, Math.max(3, x1 - x0), h);
      ctx.fillStyle = '#a78bfa';
      ctx.fillRect(x0, 0, Math.max(3, x1 - x0), 2);
    }

    // Linha central
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    // Waveform RGB
    const { amp, low, mid, high } = render.waveform;
    const bins = amp.length;
    const stepX = w / bins;
    const barW = Math.max(1.2, stepX * 0.78);
    const maxHalf = h * 0.44;
    for (let i = 0; i < bins; i++) {
      const a = amp[i];
      const l = low[i];
      const m = mid[i];
      const hi = high[i];
      const sum = l + m + hi + 1e-4;
      const wl = l / sum;
      const wm = m / sum;
      const wh = hi / sum;
      const r = Math.round(Math.min(255, wl * 255 + wm * 34 + wh * 215));
      const g = Math.round(Math.min(255, wl * 112 + wm * 225 + wh * 230));
      const b = Math.round(Math.min(255, wl * 95 + wm * 238 + wh * 255));
      const barH = Math.max(1.5, a * maxHalf);
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.5 + 0.48 * a})`;
      ctx.fillRect(i * stepX, midY - barH, barW, barH * 2);
    }

    if (hoverSec !== null) {
      const hx = (hoverSec / dur) * w;
      ctx.strokeStyle = 'rgba(255,255,255,0.3)';
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, h);
      ctx.stroke();
    }

    if (playheadSec !== null && playheadSec >= 0 && playheadSec <= dur) {
      const px = (playheadSec / dur) * w;
      ctx.shadowColor = '#ffffff';
      ctx.shadowBlur = 8;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
  }, [render, playheadSec, hoverSec, width]);

  const xToSec = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.max(0, Math.min(render.duration_seconds, ((clientX - rect.left) / rect.width) * render.duration_seconds));
  };

  return (
    <div className="relative rounded-xl overflow-hidden studio-well">
      <canvas
        ref={canvasRef}
        style={{ height: 96 }}
        onClick={(e) => onSeekSec(xToSec(e.clientX))}
        onPointerMove={(e) => setHoverSec(xToSec(e.clientX))}
        onPointerLeave={() => setHoverSec(null)}
        className="w-full block cursor-pointer"
      />
      {hoverSec !== null && (
        <div className="pointer-events-none absolute bottom-1.5 right-2 px-1.5 py-0.5 rounded bg-well/90 border border-line text-[10px] font-mono-studio text-fg">
          {formatTime(hoverSec)}
        </div>
      )}
    </div>
  );
}

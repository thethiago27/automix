import { useState } from 'react';
import { ArrowRight, Download, ExternalLink, FileAudio, FolderOpen, Image, Play } from 'lucide-react';
import { getNativeBridge } from '../api/client';
import type { MixPlanData, RenderResultData } from '../types/studio';
import { formatTime } from '../utils/music';
import { Button, EmptyState, FieldLabel, Segmented, Switch, inputClass } from './ui';

interface ExportViewProps {
  plan: MixPlanData | null;
  lastRender: RenderResultData | null;
  hasFfmpeg: boolean;
  isBusy: boolean;
  isRendering: boolean;
  onRender: (opts: { format: string; output_path: string | null; include_preview: boolean }) => void;
  onPlayMaster: () => void;
  onPlayTransitionsPreview: () => void;
  onOpenDiagnostic: () => void;
  onGoToMix: () => void;
}

const FORMATS = [
  { id: 'wav', label: 'WAV', hint: 'Sem perda, 24 bits' },
  { id: 'flac', label: 'FLAC', hint: 'Sem perda, menor que WAV' },
  { id: 'mp3', label: 'MP3', hint: '320 kbps' },
  { id: 'm4a', label: 'M4A', hint: 'AAC, precisa do ffmpeg' },
];

export function ExportView({
  plan,
  lastRender,
  hasFfmpeg,
  isBusy,
  isRendering,
  onRender,
  onPlayMaster,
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
        icon={<FileAudio className="w-6 h-6" />}
        title="Nada para exportar ainda"
        actions={
          <Button variant="primary" size="lg" onClick={onGoToMix} icon={<ArrowRight className="w-4 h-4" />}>
            Criar o mix
          </Button>
        }
      >
        Crie o mix primeiro. Depois é só escolher o formato e exportar.
      </EmptyState>
    );
  }

  const pickDest = async () => {
    if (!bridge) return;
    const picked = await bridge.save_audio_dialog(`automix_set.${format}`);
    if (picked) setOutputPath(picked);
  };

  const formatHint = FORMATS.find((f) => f.id === format)?.hint;

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[720px] mx-auto p-6 space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-fg tracking-[-0.02em]">Exportar</h1>
          <p className="text-[13px] text-muted mt-0.5 tabular-nums">
            Gera um único arquivo com o set inteiro, {plan.tracks.length} músicas, cerca de{' '}
            {formatTime(plan.estimated_duration_sec)}, com volume final de {plan.master.target_lufs} LUFS.
          </p>
        </div>

        <section className="studio-panel rounded-xl p-5 space-y-5">
          <div>
            <FieldLabel>Formato</FieldLabel>
            <Segmented
              label="Formato do arquivo"
              value={format}
              onChange={setFormat}
              options={FORMATS.map((f) => ({
                value: f.id,
                label: f.label,
                title: f.hint,
                disabled: f.id === 'm4a' && !hasFfmpeg,
              }))}
            />
            {formatHint && <p className="mt-1.5 text-xs text-subtle">{formatHint}</p>}
          </div>

          <div>
            <FieldLabel htmlFor="export-dest">Salvar em</FieldLabel>
            <div className="flex gap-2">
              <input
                id="export-dest"
                type="text"
                value={outputPath}
                onChange={(e) => setOutputPath(e.target.value)}
                placeholder={`Pasta do AutoMix (renders/automix_set.${format})`}
                className={`${inputClass} font-mono-studio`}
              />
              {bridge && (
                <Button variant="secondary" onClick={() => void pickDest()} icon={<FolderOpen className="w-4 h-4" />}>
                  Escolher…
                </Button>
              )}
            </div>
          </div>

          <Switch
            checked={includePreview}
            onChange={setIncludePreview}
            label="Gerar também uma prévia só das transições"
            hint="Um arquivo curto para conferir as transições rápido, mais um relatório visual."
          />

          <Button
            variant="primary"
            size="lg"
            className="w-full"
            loading={isRendering}
            disabled={isBusy && !isRendering}
            onClick={() => onRender({ format, output_path: outputPath.trim() || null, include_preview: includePreview })}
            icon={<Download className="w-4 h-4" />}
          >
            {isRendering ? 'Exportando…' : 'Exportar mix'}
          </Button>
        </section>

        {lastRender && (
          <section aria-labelledby="last-export" className="studio-panel rounded-xl p-5">
            <h2 id="last-export" className="text-[15px] font-semibold text-fg">
              Último arquivo exportado
            </h2>
            <p className="selectable mt-2 text-xs font-mono-studio text-muted break-all">{lastRender.exported_path}</p>
            <dl className="mt-4 grid grid-cols-3 gap-4 text-[13px]">
              <div>
                <dt className="text-xs text-subtle">Duração</dt>
                <dd className="mt-0.5 text-fg tabular-nums">{formatTime(lastRender.duration_seconds)}</dd>
              </div>
              <div title="Volume médio percebido (EBU R128)">
                <dt className="text-xs text-subtle">Volume</dt>
                <dd className="mt-0.5 text-fg tabular-nums">{lastRender.lufs.toFixed(1)} LUFS</dd>
              </div>
              <div title="Pico real máximo (true peak)">
                <dt className="text-xs text-subtle">Pico</dt>
                <dd className="mt-0.5 text-fg tabular-nums">{lastRender.true_peak_db.toFixed(1)} dBTP</dd>
              </div>
            </dl>
            <div className="mt-5 flex flex-wrap gap-2">
              <Button variant="secondary" onClick={onPlayMaster} icon={<Play className="w-4 h-4 fill-current" />}>
                Ouvir mix
              </Button>
              {lastRender.preview_url && (
                <Button variant="secondary" onClick={onPlayTransitionsPreview} icon={<Play className="w-4 h-4" />}>
                  Ouvir só as transições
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
              {lastRender.diagnostic_url && (
                <Button variant="ghost" onClick={onOpenDiagnostic} icon={<Image className="w-4 h-4" />}>
                  Relatório visual
                </Button>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

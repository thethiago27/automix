import { useState } from 'react';
import { FolderPlus, Music2, Pause, Play, Plus, Search, Sparkles, Trash2, Upload } from 'lucide-react';
import type { LlmReviewHealth, MixPlanData, ModelInfo, TrackSummary } from '../types/studio';
import { formatTime } from '../utils/music';
import { CreateMixPanel, type CreateMixOptions } from './CreateMixPanel';
import { Button, EmptyState, IconButton } from './ui';

interface LibraryViewProps {
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  playingUrl: string | null;
  isPlaying: boolean;
  isBusy: boolean;
  models: ModelInfo[];
  activeModelPath: string | null;
  llmHealth?: LlmReviewHealth;
  onPlayTrack: (track: TrackSummary) => void;
  onDeleteTrack: (trackId: string) => void;
  onPickFiles: () => void;
  onPickFolder: () => void;
  onUploadFiles: (files: File[]) => void;
  onLoadDemo: () => void;
  onCreateMix: (opts: CreateMixOptions) => void;
  onGoToMix: () => void;
}

export function LibraryView({
  tracks,
  plan,
  playingUrl,
  isPlaying,
  isBusy,
  models,
  activeModelPath,
  llmHealth,
  onPlayTrack,
  onDeleteTrack,
  onPickFiles,
  onPickFolder,
  onUploadFiles,
  onLoadDemo,
  onCreateMix,
  onGoToMix,
}: LibraryViewProps) {
  const [query, setQuery] = useState('');
  const [dragging, setDragging] = useState(false);

  const inPlan = new Set(plan?.tracks.map((t) => t.track_id).filter(Boolean) as string[]);
  const totalSec = tracks.reduce((s, t) => s + t.duration, 0);

  const q = query.trim().toLowerCase();
  const filtered = q
    ? tracks.filter(
        (t) => t.name.toLowerCase().includes(q) || t.key.toLowerCase().includes(q) || String(Math.round(t.bpm)).includes(q)
      )
    : tracks;

  const dropHandlers = {
    onDragOver: (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(true);
    },
    onDragLeave: (e: React.DragEvent) => {
      if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false);
    },
    onDrop: (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const files = Array.from(e.dataTransfer.files);
      if (files.length > 0) onUploadFiles(files);
    },
  };

  const dropOverlay = dragging && (
    <div className="absolute inset-0 z-20 rounded-xl border-2 border-dashed border-accent/70 bg-base/85 flex flex-col items-center justify-center pointer-events-none">
      <Upload className="w-7 h-7 text-accent mb-2" aria-hidden />
      <p className="text-sm font-medium text-fg">Solte para adicionar</p>
    </div>
  );

  if (tracks.length === 0) {
    return (
      <div className="relative h-full" {...dropHandlers}>
        {dropOverlay}
        <EmptyState
          icon={<Music2 className="w-6 h-6" />}
          title="Adicione as músicas do seu set"
          actions={
            <>
              <Button variant="primary" size="lg" onClick={onPickFiles} disabled={isBusy} icon={<Plus className="w-4 h-4" />}>
                Adicionar músicas
              </Button>
              <Button variant="secondary" size="lg" onClick={onPickFolder} disabled={isBusy} icon={<FolderPlus className="w-4 h-4" />}>
                Abrir pasta
              </Button>
              <Button variant="ghost" size="lg" onClick={onLoadDemo} disabled={isBusy} icon={<Sparkles className="w-4 h-4" />}>
                Testar com 4 músicas demo
              </Button>
            </>
          }
        >
          Arraste arquivos para cá ou escolha abaixo. WAV, MP3, FLAC, M4A, OGG ou AIFF. O AutoMix detecta BPM, tom e
          a estrutura de cada música.
        </EmptyState>
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1200px] mx-auto p-6 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_360px] gap-6 items-start">
        {/* Lista de músicas */}
        <section aria-labelledby="library-title" className="min-w-0">
          <div className="flex flex-wrap items-end justify-between gap-3 mb-4">
            <div>
              <h1 id="library-title" className="text-xl font-semibold text-fg tracking-[-0.02em]">
                Músicas
              </h1>
              <p className="text-[13px] text-muted mt-0.5 tabular-nums">
                {tracks.length} {tracks.length === 1 ? 'música' : 'músicas'} · {formatTime(totalSec)} no total
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button variant="secondary" onClick={onPickFiles} disabled={isBusy} icon={<Plus className="w-4 h-4" />}>
                Adicionar
              </Button>
              <Button variant="secondary" onClick={onPickFolder} disabled={isBusy} icon={<FolderPlus className="w-4 h-4" />}>
                Pasta
              </Button>
            </div>
          </div>

          <div className="relative studio-panel rounded-xl overflow-hidden" {...dropHandlers}>
            {dropOverlay}

            {tracks.length > 6 && (
              <div className="relative border-b border-line">
                <Search className="w-4 h-4 text-subtle absolute left-3.5 top-1/2 -translate-y-1/2" aria-hidden />
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Buscar por nome, BPM ou tom"
                  aria-label="Buscar músicas"
                  className="w-full h-10 pl-10 pr-3 bg-transparent text-[13px] text-fg placeholder:text-subtle focus:outline-none"
                />
              </div>
            )}

            {/* Cabeçalho da tabela */}
            <div
              aria-hidden
              className="grid grid-cols-[32px_minmax(0,1fr)_64px_48px_52px_32px] items-center gap-3 px-3 h-9 border-b border-line text-xs font-medium text-subtle"
            >
              <span />
              <span>Nome</span>
              <span className="text-right">BPM</span>
              <span>Tom</span>
              <span className="text-right">Tempo</span>
              <span />
            </div>

            <ul>
              {filtered.map((track) => {
                const url = `/api/audio/track/${encodeURIComponent(track.track_id)}`;
                const playing = isPlaying && playingUrl === url;
                const outOfPlan = plan !== null && !inPlan.has(track.track_id);
                return (
                  <li
                    key={track.track_id}
                    className="group grid grid-cols-[32px_minmax(0,1fr)_64px_48px_52px_32px] items-center gap-3 px-3 h-12 border-b border-line last:border-b-0 hover:bg-raised/60 transition-colors"
                  >
                    <IconButton
                      label={playing ? `Pausar ${track.name}` : `Ouvir ${track.name}`}
                      onClick={() => onPlayTrack(track)}
                      className={playing ? 'text-accent' : ''}
                    >
                      {playing ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current" />}
                    </IconButton>
                    <div className="min-w-0 flex items-center gap-2">
                      <span className={`truncate text-[13px] ${playing ? 'text-accent' : 'text-fg'}`}>{track.name}</span>
                      {outOfPlan && (
                        <span className="shrink-0 text-[11px] px-1.5 py-0.5 rounded bg-raised text-subtle border border-line">
                          fora do mix
                        </span>
                      )}
                    </div>
                    <span className="text-right text-[13px] text-muted tabular-nums">{track.bpm.toFixed(1)}</span>
                    <span className="text-[13px] text-muted tabular-nums" title={track.key_name}>
                      {track.key}
                    </span>
                    <span className="text-right text-[13px] text-muted tabular-nums">{formatTime(track.duration)}</span>
                    <IconButton
                      label={`Remover ${track.name}`}
                      onClick={() => onDeleteTrack(track.track_id)}
                      className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100 hover:!text-bad"
                    >
                      <Trash2 className="w-4 h-4" />
                    </IconButton>
                  </li>
                );
              })}
              {filtered.length === 0 && (
                <li className="px-4 py-8 text-center text-[13px] text-muted">Nenhuma música encontrada para “{query}”.</li>
              )}
            </ul>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-subtle">
            <span>Arraste arquivos de áudio para a lista para adicionar.</span>
            <button
              type="button"
              onClick={onLoadDemo}
              disabled={isBusy}
              className="text-muted hover:text-fg underline underline-offset-4 decoration-line-strong cursor-pointer disabled:opacity-40"
            >
              Adicionar 4 músicas demo
            </button>
          </div>
        </section>

        {/* Próximo passo */}
        <div className="lg:sticky lg:top-6">
          <CreateMixPanel
            trackCount={tracks.length}
            hasPlan={plan !== null}
            missingFromPlan={plan ? tracks.filter((t) => !inPlan.has(t.track_id)).length : 0}
            planTrackCount={plan?.tracks.length ?? 0}
            isBusy={isBusy}
            models={models}
            activeModelPath={activeModelPath}
            llmHealth={llmHealth}
            onSubmit={onCreateMix}
            onGoToMix={onGoToMix}
          />
        </div>
      </div>
    </div>
  );
}

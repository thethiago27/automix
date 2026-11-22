import { useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Disc3,
  Flame,
  FolderPlus,
  Mic2,
  Pause,
  Play,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import type { LlmReviewHealth, MixPlanData, ModelInfo, TrackSummary } from '../types/studio';
import { formatTime, parseCamelotNumber } from '../utils/music';
import { CreateMixPanel, type CreateMixOptions } from './CreateMixPanel';
import { Button, CamelotBadge, EnergyMeter, IconButton, PlayingBars } from './ui';

interface LibraryViewProps {
  projectName?: string;
  otherProjectsCount?: number;
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  playingUrl: string | null;
  isPlaying: boolean;
  isBusy: boolean;
  models: ModelInfo[];
  activeModelPath: string | null;
  llmHealth?: LlmReviewHealth;
  onLlmHealthChange?: (next: LlmReviewHealth) => void;
  onPlayTrack: (track: TrackSummary) => void;
  onDeleteTrack: (trackId: string) => void;
  onPickFiles: () => void;
  onPickFolder: () => void;
  onUploadFiles: (files: File[]) => void;
  onLoadDemo: () => void;
  onCreateMix: (opts: CreateMixOptions) => void;
  onGoToMix: () => void;
  onOpenProjects?: () => void;
}

type SortKey = 'default' | 'name' | 'bpm' | 'key' | 'energy' | 'duration';

export function LibraryView({
  projectName,
  otherProjectsCount = 0,
  tracks,
  plan,
  playingUrl,
  isPlaying,
  isBusy,
  models,
  activeModelPath,
  llmHealth,
  onLlmHealthChange,
  onPlayTrack,
  onDeleteTrack,
  onPickFiles,
  onPickFolder,
  onUploadFiles,
  onLoadDemo,
  onCreateMix,
  onGoToMix,
  onOpenProjects,
}: LibraryViewProps) {
  const [query, setQuery] = useState('');
  const [dragging, setDragging] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>('default');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');

  const inPlan = useMemo(
    () => new Set(plan?.tracks.map((t) => t.track_id).filter(Boolean) as string[]),
    [plan]
  );

  const stats = useMemo(() => {
    const totalSec = tracks.reduce((s, t) => s + t.duration, 0);
    if (tracks.length === 0) return { totalSec: 0, minBpm: 0, maxBpm: 0, avgEnergy: 0 };
    const bpms = tracks.map((t) => t.bpm);
    const avgEnergy = tracks.reduce((s, t) => s + t.mean_energy, 0) / tracks.length;
    return {
      totalSec,
      minBpm: Math.min(...bpms),
      maxBpm: Math.max(...bpms),
      avgEnergy,
    };
  }, [tracks]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      if (sortDir === 'asc') setSortDir('desc');
      else {
        setSortKey('default');
        setSortDir('asc');
      }
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
  };

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? tracks.filter(
          (t) =>
            t.name.toLowerCase().includes(q) ||
            t.key.toLowerCase().includes(q) ||
            t.key_name.toLowerCase().includes(q) ||
            String(Math.round(t.bpm)).includes(q)
        )
      : [...tracks];

    if (sortKey === 'default') return list;
    const mul = sortDir === 'asc' ? 1 : -1;
    return list.sort((a, b) => {
      if (sortKey === 'name') return a.name.localeCompare(b.name) * mul;
      if (sortKey === 'bpm') return (a.bpm - b.bpm) * mul;
      if (sortKey === 'energy') return (a.mean_energy - b.mean_energy) * mul;
      if (sortKey === 'duration') return (a.duration - b.duration) * mul;
      if (sortKey === 'key') {
        const na = parseCamelotNumber(a.key) * 2 + (a.key.endsWith('B') ? 1 : 0);
        const nb = parseCamelotNumber(b.key) * 2 + (b.key.endsWith('B') ? 1 : 0);
        return (na - nb) * mul;
      }
      return 0;
    });
  }, [tracks, query, sortKey, sortDir]);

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
    <div className="absolute inset-0 z-20 rounded-xl border-2 border-dashed border-accent bg-base/90 backdrop-blur-[2px] flex flex-col items-center justify-center pointer-events-none">
      <div className="w-12 h-12 rounded-2xl bg-accent-soft border border-accent/50 flex items-center justify-center mb-2.5 shadow-[0_0_24px_-4px_rgba(34,211,238,0.5)]">
        <Upload className="w-6 h-6 text-accent" aria-hidden />
      </div>
      <p className="text-sm font-semibold text-fg">Solte suas faixas aqui</p>
      <p className="text-xs text-muted mt-0.5">Análise automática de BPM, tom Camelot, drops e energia</p>
    </div>
  );

  if (tracks.length === 0) {
    return (
      <div className="relative h-full overflow-y-auto" {...dropHandlers}>
        {dropOverlay}
        <div className="min-h-full flex items-center justify-center p-6">
          <div className="w-full max-w-[640px] studio-panel rounded-2xl p-8 text-center relative overflow-hidden">
            {/* Vinil decorativo sutil no fundo */}
            <div
              aria-hidden
              className="pointer-events-none absolute -top-24 left-1/2 -translate-x-1/2 w-64 h-64 rounded-full bg-accent/8 blur-3xl"
            />
            <div className="relative">
              {projectName && (
                <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 mb-4 rounded-full bg-well border border-line text-[11px] font-mono-studio text-muted">
                  <span className="w-1.5 h-1.5 rounded-full bg-accent" aria-hidden />
                  <span>Projeto: {projectName}</span>
                </div>
              )}
              <div className="mx-auto w-16 h-16 rounded-2xl bg-well border border-accent/35 flex items-center justify-center text-accent mb-5 shadow-[inset_0_0_16px_rgba(34,211,238,0.16),0_10px_28px_-10px_rgba(34,211,238,0.45)]">
                <Disc3 className="w-8 h-8" aria-hidden />
              </div>

              <h1 className="text-2xl font-semibold text-fg tracking-[-0.025em]">Monte seu crate de músicas</h1>
              <p className="mt-2 text-sm text-muted leading-relaxed max-w-[48ch] mx-auto">
                Arraste arquivos para cá ou importe uma pasta. Tudo fica salvo automaticamente neste projeto para você
                continuar de onde parou.
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                <Button variant="primary" size="lg" onClick={onPickFiles} disabled={isBusy} icon={<Plus className="w-4 h-4" />}>
                  Adicionar músicas
                </Button>
                <Button variant="secondary" size="lg" onClick={onPickFolder} disabled={isBusy} icon={<FolderPlus className="w-4 h-4" />}>
                  Importar pasta
                </Button>
                <Button variant="ghost" size="lg" onClick={onLoadDemo} disabled={isBusy} icon={<Sparkles className="w-4 h-4 text-accent" />}>
                  Carregar 4 faixas demo
                </Button>
              </div>

              {otherProjectsCount > 0 && onOpenProjects && (
                <p className="mt-4 text-xs text-subtle">
                  <button
                    type="button"
                    onClick={onOpenProjects}
                    className="text-muted hover:text-accent underline underline-offset-4 decoration-line-strong cursor-pointer"
                  >
                    Ou abrir um dos seus {otherProjectsCount}{' '}
                    {otherProjectsCount === 1 ? 'outro projeto' : 'outros projetos'}…
                  </button>
                </p>
              )}

              <div className="mt-7 pt-5 border-t border-line flex flex-wrap items-center justify-center gap-2">
                {['WAV', 'FLAC', 'MP3', 'M4A', 'OGG', 'AIFF'].map((fmt) => (
                  <span
                    key={fmt}
                    className="px-2 py-0.5 rounded bg-well border border-line text-[10px] font-mono-studio text-subtle tracking-wider"
                  >
                    {fmt}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const SortHeader = ({ label, k, align = 'left' }: { label: string; k: SortKey; align?: 'left' | 'right' | 'center' }) => {
    const active = sortKey === k;
    return (
      <button
        type="button"
        onClick={() => toggleSort(k)}
        className={`inline-flex items-center gap-1 text-[11px] font-mono-studio uppercase tracking-wider transition-colors cursor-pointer ${
          align === 'right' ? 'justify-end' : align === 'center' ? 'justify-center' : 'justify-start'
        } ${active ? 'text-accent font-semibold' : 'text-subtle hover:text-fg'}`}
      >
        <span>{label}</span>
        {active && (sortDir === 'asc' ? <ArrowUp className="w-3 h-3" /> : <ArrowDown className="w-3 h-3" />)}
      </button>
    );
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1260px] mx-auto p-6 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_370px] gap-6 items-start">
        {/* Lista de músicas (DJ Crate) */}
        <section aria-labelledby="library-title" className="min-w-0">
          <div className="flex flex-wrap items-end justify-between gap-3 mb-4">
            <div>
              <div className="flex items-center gap-2.5">
                <h1 id="library-title" className="text-xl font-semibold text-fg tracking-[-0.02em]">
                  Crate de Músicas
                </h1>
                <span className="px-2 py-0.5 rounded-md bg-well border border-line text-xs font-mono-studio text-accent">
                  {tracks.length}
                </span>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono-studio text-muted">
                <span>{formatTime(stats.totalSec)} total</span>
                <span className="text-line-strong">·</span>
                <span>
                  {stats.minBpm === stats.maxBpm
                    ? `${stats.minBpm.toFixed(0)} BPM`
                    : `${stats.minBpm.toFixed(0)}–${stats.maxBpm.toFixed(0)} BPM`}
                </span>
                <span className="text-line-strong">·</span>
                <span className="inline-flex items-center gap-1.5">
                  energia média <EnergyMeter energy={stats.avgEnergy} />
                </span>
              </div>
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

            {tracks.length > 3 && (
              <div className="relative border-b border-line bg-well/40">
                <Search className="w-4 h-4 text-subtle absolute left-3.5 top-1/2 -translate-y-1/2" aria-hidden />
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filtrar por nome, BPM ou tom Camelot (ex.: 8A, 126)…"
                  aria-label="Buscar músicas"
                  className="w-full h-10 pl-10 pr-3 bg-transparent text-[13px] text-fg placeholder:text-subtle focus:outline-none"
                />
              </div>
            )}

            {/* Cabeçalho ordenável da tabela DJ */}
            <div className="grid grid-cols-[36px_minmax(0,1fr)_68px_62px_62px_56px_32px] items-center gap-3 px-3 h-9 border-b border-line bg-well/60">
              <span />
              <SortHeader label="Faixa" k="name" />
              <SortHeader label="BPM" k="bpm" align="right" />
              <SortHeader label="Tom" k="key" align="center" />
              <SortHeader label="Energia" k="energy" />
              <SortHeader label="Tempo" k="duration" align="right" />
              <span />
            </div>

            <ul>
              {filtered.map((track) => {
                const url = `/api/audio/track/${encodeURIComponent(track.track_id)}`;
                const isLoaded = playingUrl === url;
                const playing = isPlaying && isLoaded;
                const outOfPlan = plan !== null && !inPlan.has(track.track_id);
                const hasVocal = track.vocal_density >= 0.42;

                return (
                  <li
                    key={track.track_id}
                    className={`group relative grid grid-cols-[36px_minmax(0,1fr)_68px_62px_62px_56px_32px] items-center gap-3 px-3 h-[54px] border-b border-line last:border-b-0 transition-colors ${
                      isLoaded ? 'bg-accent/[0.06]' : 'hover:bg-raised/65'
                    }`}
                  >
                    {isLoaded && (
                      <span
                        aria-hidden
                        className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-r-full bg-accent shadow-[0_0_8px_rgba(34,211,238,0.8)]"
                      />
                    )}

                    <IconButton
                      label={playing ? `Pausar ${track.name}` : `Carregar no Deck e ouvir ${track.name}`}
                      onClick={() => onPlayTrack(track)}
                      className={`w-8 h-8 rounded-full border ${
                        playing
                          ? 'bg-accent/15 border-accent/50 text-accent'
                          : 'border-transparent hover:border-line-strong'
                      }`}
                    >
                      {playing ? <Pause className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5 fill-current ml-0.5" />}
                    </IconButton>

                    <div className="min-w-0">
                      <div className="flex items-center gap-2 min-w-0">
                        {playing && <PlayingBars />}
                        <span className={`truncate text-[13.5px] font-medium ${isLoaded ? 'text-accent' : 'text-fg'}`}>
                          {track.name}
                        </span>
                        {outOfPlan && (
                          <span className="shrink-0 text-[10px] font-mono-studio px-1.5 py-0.5 rounded bg-well text-subtle border border-line">
                            fora do mix
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2 mt-0.5 text-[11px] font-mono-studio text-subtle">
                        <span>{track.lufs.toFixed(1)} LUFS</span>
                        {track.drop !== null && (
                          <span className="inline-flex items-center gap-0.5 text-cue/90" title={`Drop detectado na batida ${track.drop}`}>
                            <Flame className="w-3 h-3" aria-hidden />
                            drop
                          </span>
                        )}
                        {hasVocal && (
                          <span className="inline-flex items-center gap-0.5 text-fx/90" title={`Densidade vocal ${Math.round(track.vocal_density * 100)}%`}>
                            <Mic2 className="w-3 h-3" aria-hidden />
                            vocal
                          </span>
                        )}
                      </div>
                    </div>

                    <span className="text-right text-[13px] font-mono-studio font-medium text-fg">
                      {track.bpm.toFixed(1)}
                    </span>

                    <div className="flex justify-center">
                      <CamelotBadge musicalKey={track.key} title={`${track.key} · ${track.key_name}`} />
                    </div>

                    <div className="flex items-center">
                      <EnergyMeter energy={track.mean_energy} />
                    </div>

                    <span className="text-right text-xs font-mono-studio text-muted">{formatTime(track.duration)}</span>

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
            <span>Arraste arquivos de áudio para a lista ou clique em Play para monitorar no Deck DJ abaixo.</span>
            <button
              type="button"
              onClick={onLoadDemo}
              disabled={isBusy}
              className="text-muted hover:text-accent underline underline-offset-4 decoration-line-strong cursor-pointer disabled:opacity-40"
            >
              + 4 faixas demo
            </button>
          </div>
        </section>

        {/* Próximo passo: Gerar o Mix */}
        <div className="lg:sticky lg:top-6">
          <CreateMixPanel
            trackCount={tracks.length}
            hasPlan={plan !== null}
            missingFromPlan={plan ? tracks.filter((t) => !inPlan.has(t.track_id)).length : 0}
            planTrackCount={plan?.tracks.length ?? 0}
            planDurationSec={plan?.estimated_duration_sec ?? null}
            isBusy={isBusy}
            models={models}
            activeModelPath={activeModelPath}
            llmHealth={llmHealth}
            onLlmHealthChange={onLlmHealthChange}
            onSubmit={onCreateMix}
            onGoToMix={onGoToMix}
          />
        </div>
      </div>
    </div>
  );
}

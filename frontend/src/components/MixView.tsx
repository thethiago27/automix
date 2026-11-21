import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Disc3,
  Loader2,
  Pause,
  Play,
  ShieldCheck,
} from 'lucide-react';
import type {
  LlmReviewHealth,
  MixAuditData,
  MixPlanData,
  MixSelection,
  ReviewReportData,
  TrackSummary,
  TrackWaveformData,
  TransitionAudition,
  TransitionStyle,
} from '../types/studio';
import { issuesFor, LEVEL_TEXT_CLASS, worstLevel } from '../utils/audit';
import { energyArcTitle, formatTime, TRANSITION_STYLE_META } from '../utils/music';
import { TrackDetail } from './TrackDetail';
import { TransitionDetail } from './TransitionDetail';
import { Button, EmptyState, IconButton } from './ui';

interface MixViewProps {
  plan: MixPlanData | null;
  tracks: TrackSummary[];
  audit: MixAuditData | null;
  lastReview: ReviewReportData | null;
  llmHealth?: LlmReviewHealth;
  selection: MixSelection;
  onSelect: (sel: MixSelection) => void;
  waveform: TrackWaveformData | null;
  playingUrl: string | null;
  isPlaying: boolean;
  playheadSec: number;
  isBusy: boolean;
  onPlayTrackAt: (track: TrackSummary, sec?: number) => void;
  onPause: () => void;
  onUpdatePlanTrack: (trackIndex: number, patch: Record<string, unknown>) => Promise<void>;
  onReorder: (order: string[]) => void;
  onUpdateTransition: (idx: number, patch: Record<string, unknown>) => Promise<void>;
  onOptimize: (idx: number, steps: number, style?: TransitionStyle) => Promise<void>;
  onAudition: (idx: number) => Promise<TransitionAudition | null>;
  onOpenFxForTrack: (trackId: string) => void;
  onOpenReview: () => void;
  onGoToExport: () => void;
  onGoToLibrary: () => void;
}

export function MixView({
  plan,
  tracks,
  audit,
  lastReview,
  llmHealth,
  selection,
  onSelect,
  waveform,
  playingUrl,
  isPlaying,
  playheadSec,
  isBusy,
  onPlayTrackAt,
  onPause,
  onUpdatePlanTrack,
  onReorder,
  onUpdateTransition,
  onOptimize,
  onAudition,
  onOpenFxForTrack,
  onOpenReview,
  onGoToExport,
  onGoToLibrary,
}: MixViewProps) {
  const [auditioningIdx, setAuditioningIdx] = useState<number | null>(null);

  const trackById = useMemo(() => new Map(tracks.map((t) => [t.track_id, t])), [tracks]);

  if (!plan || plan.tracks.length === 0) {
    return (
      <EmptyState
        icon={<Disc3 className="w-6 h-6" />}
        title="Ainda não há mix"
        actions={
          <Button variant="primary" size="lg" onClick={onGoToLibrary} icon={<ArrowRight className="w-4 h-4" />}>
            {tracks.length >= 2 ? 'Criar o mix' : 'Adicionar músicas'}
          </Button>
        }
      >
        {tracks.length >= 2
          ? `Você tem ${tracks.length} músicas prontas. Crie o mix na etapa Músicas.`
          : 'Adicione pelo menos 2 músicas para o AutoMix montar o set.'}
      </EmptyState>
    );
  }

  const transitionIssues = plan.transitions.map((_, i) => issuesFor(audit, `transition:${i}`));
  const needAttention = transitionIssues.filter((iss) => worstLevel(iss) !== null).length;
  const setlistIssues = issuesFor(audit, 'setlist');

  const audition = async (idx: number) => {
    setAuditioningIdx(idx);
    try {
      await onAudition(idx);
    } finally {
      setAuditioningIdx(null);
    }
  };

  const isPlayingTransition = (idx: number) => {
    const url = plan.transitions[idx]?.audition?.audio_url;
    return Boolean(isPlaying && url && playingUrl === url);
  };

  const trackUrl = (trackId: string | null) => (trackId ? `/api/audio/track/${encodeURIComponent(trackId)}` : null);

  const move = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= plan.tracks.length) return;
    const ids = plan.tracks.map((t) => t.id);
    const [moved] = ids.splice(index, 1);
    ids.splice(target, 0, moved);
    onReorder(ids);
    if (selection.kind === 'track' && selection.index === index) onSelect({ kind: 'track', index: target });
  };

  // Seleção válida (o plano pode ter mudado de tamanho)
  const sel: MixSelection =
    selection.kind === 'transition' && selection.index < plan.transitions.length
      ? selection
      : selection.kind === 'track' && selection.index < plan.tracks.length
        ? selection
        : plan.transitions.length > 0
          ? { kind: 'transition', index: 0 }
          : { kind: 'track', index: 0 };

  // Detalhe
  let detail: React.ReactNode = null;
  if (sel.kind === 'transition') {
    const tr = plan.transitions[sel.index];
    let playheadU: number | null = null;
    if (tr.audition && isPlayingTransition(sel.index)) {
      const { transition_start_sec: s, transition_end_sec: e } = tr.audition;
      if (playheadSec >= s && playheadSec <= e) playheadU = (playheadSec - s) / Math.max(0.05, e - s);
    }
    detail = (
      <TransitionDetail
        key={`${tr.from_id}-${tr.to_id}`}
        tr={tr}
        index={sel.index}
        total={plan.transitions.length}
        audit={audit}
        auditioning={auditioningIdx === sel.index}
        isPlayingThis={isPlayingTransition(sel.index)}
        playheadU={playheadU}
        onAudition={() => void audition(sel.index)}
        onPause={onPause}
        onUpdateTransition={onUpdateTransition}
        onOptimize={onOptimize}
      />
    );
  } else {
    const entry = plan.tracks[sel.index];
    const summary = entry.track_id ? trackById.get(entry.track_id) ?? null : null;
    const url = trackUrl(entry.track_id);
    const playingThis = isPlaying && url !== null && playingUrl === url;
    detail = (
      <TrackDetail
        key={entry.id}
        entry={entry}
        index={sel.index}
        total={plan.tracks.length}
        beatsCount={summary?.beats_count ?? entry.total_beats}
        keyName={summary?.key_name ?? null}
        waveform={waveform && summary && waveform.track_id === summary.track_id ? waveform : null}
        audit={audit}
        isPlaying={playingThis}
        playheadSec={url !== null && playingUrl === url ? playheadSec : null}
        canPlay={summary !== null}
        onPlay={(sec) => summary && onPlayTrackAt(summary, sec)}
        onPause={onPause}
        onUpdatePlanTrack={onUpdatePlanTrack}
        onOpenFx={summary ? () => onOpenFxForTrack(summary.track_id) : null}
      />
    );
  }

  return (
    <div className="h-full flex flex-col min-h-0">
      {/* Cabeçalho da etapa */}
      <div className="shrink-0 px-6 pt-5 pb-4 border-b border-line">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <h1 className="text-xl font-semibold text-fg tracking-[-0.02em]">Mix</h1>
            <p className="text-[13px] text-muted mt-0.5 tabular-nums">
              {plan.tracks.length} músicas · {formatTime(plan.estimated_duration_sec)} · {energyArcTitle(plan.master.energy_arc)}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {llmHealth?.available && (
              <Button
                variant="secondary"
                onClick={onOpenReview}
                disabled={isBusy}
                icon={<ShieldCheck className="w-4 h-4" />}
                title="Um modelo de linguagem confere e corrige o mix"
              >
                Revisar com IA
              </Button>
            )}
            <Button variant="primary" onClick={onGoToExport} icon={<ArrowRight className="w-4 h-4" />}>
              Exportar
            </Button>
          </div>
        </div>

        {(audit || lastReview) && (
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-[13px]">
            {audit && (
              <span className="flex items-center gap-1.5">
                {needAttention === 0 ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-ok" aria-hidden />
                    <span className="text-fg">Nenhuma transição com problema</span>
                  </>
                ) : (
                  <>
                    <AlertTriangle className="w-4 h-4 text-warn" aria-hidden />
                    <span className="text-fg">
                      {needAttention} {needAttention === 1 ? 'transição precisa' : 'transições precisam'} de atenção
                    </span>
                  </>
                )}
                <span className="text-subtle tabular-nums" title="Nota da auditoria automática (0 a 100)">
                  · nota {Math.round(audit.overall_score)}
                </span>
              </span>
            )}
            {setlistIssues.map((iss) => (
              <span key={iss.code} className="text-muted" title={iss.technical}>
                {iss.level === 'info' ? 'Dica' : 'Atenção'}: {iss.title.toLowerCase()}
              </span>
            ))}
            {lastReview && (
              <button
                type="button"
                onClick={onOpenReview}
                className="text-muted hover:text-fg underline underline-offset-4 decoration-line-strong cursor-pointer tabular-nums"
              >
                Revisado por IA: nota {Math.round(lastReview.score_before)} → {Math.round(lastReview.score_after)} · ver
                relatório
              </button>
            )}
          </div>
        )}
      </div>

      {/* Setlist + detalhe */}
      <div className="flex-1 min-h-0 grid grid-cols-[minmax(320px,400px)_minmax(0,1fr)]">
        <nav aria-label="Setlist" className="min-h-0 overflow-y-auto border-r border-line p-3">
          <ol className="space-y-0.5">
            {plan.tracks.map((entry, i) => {
              const summary = entry.track_id ? trackById.get(entry.track_id) : undefined;
              const url = trackUrl(entry.track_id);
              const playingThis = isPlaying && url !== null && playingUrl === url;
              const selected = sel.kind === 'track' && sel.index === i;
              const tr = plan.transitions[i];
              const trSelected = sel.kind === 'transition' && sel.index === i;
              const level = tr ? worstLevel(transitionIssues[i]) : null;
              const trPlaying = tr ? isPlayingTransition(i) : false;
              return (
                <li key={entry.id}>
                  {/* Música */}
                  <div
                    className={`group flex items-center gap-1 rounded-lg border transition-colors ${
                      selected ? 'bg-raised border-line-strong' : 'border-transparent hover:bg-raised/60'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelect({ kind: 'track', index: i })}
                      aria-current={selected ? 'true' : undefined}
                      className="flex-1 min-w-0 flex items-center gap-3 pl-2 py-2 text-left cursor-pointer"
                    >
                      <span
                        className={`w-6 h-6 shrink-0 rounded-full flex items-center justify-center text-xs font-semibold tabular-nums ${
                          selected ? 'bg-accent text-accent-fg' : 'bg-hover text-muted'
                        }`}
                      >
                        {i + 1}
                      </span>
                      <span className="min-w-0">
                        <span className={`block truncate text-[13px] font-medium ${playingThis ? 'text-accent' : 'text-fg'}`}>
                          {entry.name}
                        </span>
                        <span className="block text-xs text-subtle tabular-nums">
                          {entry.key}
                          {entry.pitch_shift_semitones !== 0 &&
                            ` (${entry.pitch_shift_semitones > 0 ? '+' : '−'}${Math.abs(entry.pitch_shift_semitones)})`}{' '}
                          · {entry.bpm.toFixed(0)} BPM · {formatTime(entry.playable_sec)}
                        </span>
                      </span>
                    </button>
                    <div
                      className={`flex items-center transition-opacity ${
                        selected ? 'opacity-100' : 'opacity-0 group-hover:opacity-100 group-focus-within:opacity-100'
                      }`}
                    >
                      <IconButton label={`Subir ${entry.name}`} onClick={() => move(i, -1)} disabled={i === 0} className="w-7 h-7">
                        <ArrowUp className="w-3.5 h-3.5" />
                      </IconButton>
                      <IconButton
                        label={`Descer ${entry.name}`}
                        onClick={() => move(i, 1)}
                        disabled={i === plan.tracks.length - 1}
                        className="w-7 h-7"
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </IconButton>
                    </div>
                    <IconButton
                      label={playingThis ? `Pausar ${entry.name}` : `Ouvir ${entry.name}`}
                      disabled={!summary}
                      onClick={() => (playingThis ? onPause() : summary && onPlayTrackAt(summary, entry.cue_in_sec))}
                      className={`mr-1 ${playingThis ? 'text-accent' : ''}`}
                    >
                      {playingThis ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current" />}
                    </IconButton>
                  </div>

                  {/* Transição para a próxima */}
                  {tr && (
                    <div className="flex items-stretch">
                      <span aria-hidden className="w-[34px] shrink-0 flex justify-center">
                        <span className="w-px bg-line-strong" />
                      </span>
                      <div
                        className={`flex-1 min-w-0 flex items-center gap-1 my-0.5 rounded-lg border transition-colors ${
                          trSelected ? 'bg-raised border-line-strong' : 'border-transparent hover:bg-raised/60'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => onSelect({ kind: 'transition', index: i })}
                          aria-current={trSelected ? 'true' : undefined}
                          className="flex-1 min-w-0 flex items-center gap-2 px-2 py-1.5 text-left cursor-pointer"
                        >
                          {level ? (
                            <AlertTriangle className={`w-3.5 h-3.5 shrink-0 ${LEVEL_TEXT_CLASS[level]}`} aria-label="Precisa de atenção" />
                          ) : audit ? (
                            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-ok" aria-label="Sem problemas" />
                          ) : (
                            <span aria-hidden className="w-3.5 h-3.5 shrink-0 flex items-center justify-center">
                              <span className="w-1.5 h-1.5 rounded-full bg-subtle" />
                            </span>
                          )}
                          <span className="truncate text-xs text-muted">
                            <span className={trSelected ? 'text-fg' : 'text-muted'}>{TRANSITION_STYLE_META[tr.style].title}</span>
                            <span className="text-subtle tabular-nums"> · {tr.beats} batidas</span>
                          </span>
                        </button>
                        <IconButton
                          label={trPlaying ? 'Pausar transição' : `Ouvir transição ${i + 1}`}
                          onClick={() => (trPlaying ? onPause() : void audition(i))}
                          disabled={auditioningIdx !== null && auditioningIdx !== i}
                          className={`w-7 h-7 mr-1 ${trPlaying ? 'text-accent' : ''}`}
                        >
                          {auditioningIdx === i ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : trPlaying ? (
                            <Pause className="w-3.5 h-3.5 fill-current" />
                          ) : (
                            <Play className="w-3.5 h-3.5 fill-current" />
                          )}
                        </IconButton>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        </nav>

        <section aria-label="Detalhes" className="min-h-0 overflow-y-auto">
          <div className="max-w-[920px] p-6">{detail}</div>
        </section>
      </div>
    </div>
  );
}

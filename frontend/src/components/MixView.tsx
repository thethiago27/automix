import { Fragment, useMemo, useState } from 'react';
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
  Repeat,
  Scissors,
  ShieldCheck,
  Wand2,
} from 'lucide-react';
import type {
  LlmReviewHealth,
  MixAuditData,
  MixPlanData,
  MixSelection,
  PendingReviewData,
  ReviewReportData,
  TrackSummary,
  TrackWaveformData,
  TransitionAudition,
  TransitionStyle,
} from '../types/studio';
import { issuesFor, LEVEL_TEXT_CLASS, worstLevel } from '../utils/audit';
import { camelotStyle, energyArcTitle, formatTime, MIX_MODES, TRANSITION_STYLE_META } from '../utils/music';
import { TrackDetail } from './TrackDetail';
import { TransitionDetail, type AbTestHandlers } from './TransitionDetail';
import { Button, CamelotBadge, EmptyState, IconButton, PlayingBars } from './ui';

interface MixViewProps {
  plan: MixPlanData | null;
  tracks: TrackSummary[];
  audit: MixAuditData | null;
  lastReview: ReviewReportData | null;
  pendingReview?: PendingReviewData | null;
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
  onOpenConsoleWithTransition: (idx: number) => void;
  onOpenConsoleWithTrack: (trackId: string) => void;
  onOpenReview: () => void;
  onGoToExport: () => void;
  onGoToLibrary: () => void;
  abTest?: AbTestHandlers;
}

export function MixView({
  plan,
  tracks,
  audit,
  lastReview,
  pendingReview,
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
  onOpenConsoleWithTransition,
  onOpenConsoleWithTrack,
  onOpenReview,
  onGoToExport,
  onGoToLibrary,
  abTest,
}: MixViewProps) {
  const [auditioningIdx, setAuditioningIdx] = useState<number | null>(null);

  const trackById = useMemo(() => new Map(tracks.map((t) => [t.track_id, t])), [tracks]);

  if (!plan || plan.tracks.length === 0) {
    return (
      <EmptyState
        icon={<Disc3 className="w-7 h-7" />}
        title="Ainda não há mix montado"
        actions={
          <Button variant="primary" size="lg" onClick={onGoToLibrary} icon={<ArrowRight className="w-4 h-4" />}>
            {tracks.length >= 2 ? 'Criar o mix' : 'Adicionar músicas'}
          </Button>
        }
      >
        {tracks.length >= 2
          ? `Você tem ${tracks.length} músicas prontas no crate. Crie o mix na etapa Músicas.`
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

  const sel: MixSelection =
    selection.kind === 'transition' && selection.index < plan.transitions.length
      ? selection
      : selection.kind === 'track' && selection.index < plan.tracks.length
        ? selection
        : plan.transitions.length > 0
          ? { kind: 'transition', index: 0 }
          : { kind: 'track', index: 0 };

  const score = audit ? Math.round(audit.overall_score) : null;
  const scoreColor =
    score === null ? 'text-muted' : score >= 85 ? 'text-ok' : score >= 70 ? 'text-warn' : 'text-bad';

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
        onOpenConsole={() => onOpenConsoleWithTransition(sel.index)}
        onUpdateTransition={onUpdateTransition}
        onOptimize={onOptimize}
        abTest={abTest}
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
        onOpenConsole={summary ? () => onOpenConsoleWithTrack(summary.track_id) : null}
      />
    );
  }

  return (
    <div className="h-full flex flex-col min-h-0">
      {/* Cabeçalho + Timeline visual interativa do set */}
      <div className="shrink-0 px-5 pt-3.5 pb-3 border-b border-line bg-panel/60 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 min-w-0">
            <div>
              <h1 className="text-lg font-semibold text-fg tracking-[-0.02em] leading-tight">Estúdio do Mix</h1>
              <p className="text-xs font-mono-studio text-muted mt-0.5">
                {plan.tracks.length} faixas · {formatTime(plan.estimated_duration_sec)} ·{' '}
                <span className="font-sans text-subtle">{energyArcTitle(plan.master.energy_arc)}</span>
                {plan.master.mix_mode && (
                  <span className="ml-1.5 px-1.5 py-0.5 rounded bg-well border border-line text-[10px] text-accent">
                    {MIX_MODES.find((m) => m.value === plan.master.mix_mode)?.short ?? plan.master.mix_mode}
                  </span>
                )}
              </p>
            </div>

            {audit && score !== null && (
              <div className="flex items-center gap-2.5 pl-3 border-l border-line">
                <div
                  className="flex items-center gap-2 px-2.5 py-1 rounded-lg studio-well"
                  title="Nota da auditoria automática do mix (0 a 100)"
                >
                  <span className={`text-sm font-mono-studio font-bold ${scoreColor}`}>{score}</span>
                  <span className="text-[10px] font-mono-studio text-subtle">/100</span>
                </div>
                <div className="text-xs">
                  {needAttention === 0 ? (
                    <span className="inline-flex items-center gap-1.5 text-ok font-medium">
                      <CheckCircle2 className="w-3.5 h-3.5" aria-hidden />
                      Todas as transições limpas
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 text-warn font-medium">
                      <AlertTriangle className="w-3.5 h-3.5" aria-hidden />
                      {needAttention} {needAttention === 1 ? 'transição pede atenção' : 'transições pedem atenção'}
                    </span>
                  )}
                  {setlistIssues.length > 0 && (
                    <span className="block text-[11px] text-subtle" title={setlistIssues[0].technical}>
                      {setlistIssues[0].title}
                    </span>
                  )}
                </div>
              </div>
            )}

            {pendingReview && (
              <button
                type="button"
                onClick={onOpenReview}
                className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-lg bg-warn/15 border border-warn/40 text-warn hover:bg-warn/25 transition-colors cursor-pointer font-medium"
                title="A revisão por IA terminou depois que o mix mudou; escolha se aplica ou mantém suas alterações"
              >
                <AlertTriangle className="w-3.5 h-3.5" aria-hidden />
                Revisão pendente · decidir
              </button>
            )}

            {lastReview && (
              <button
                type="button"
                onClick={onOpenReview}
                className="text-xs px-2.5 py-1 rounded-lg bg-fx/12 border border-fx/35 text-fx hover:bg-fx/20 transition-colors cursor-pointer font-mono-studio"
              >
                IA {Math.round(lastReview.score_before)}→{Math.round(lastReview.score_after)} · relatório
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {llmHealth?.available && (
              <Button
                variant="secondary"
                onClick={onOpenReview}
                disabled={isBusy}
                icon={<ShieldCheck className="w-4 h-4 text-fx" />}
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

        {/* Visual Setlist Timeline Ribbon (visão panorâmica clicável de músicas e transições) */}
        <div
          aria-label="Linha do tempo do set"
          className="studio-well rounded-xl p-1.5 flex items-stretch gap-1 overflow-x-auto"
        >
          {plan.tracks.map((entry, i) => {
            const cs = camelotStyle(entry.key);
            const selected = sel.kind === 'track' && sel.index === i;
            const url = trackUrl(entry.track_id);
            const playingThis = isPlaying && url !== null && playingUrl === url;
            const tr = plan.transitions[i];
            const trSelected = sel.kind === 'transition' && sel.index === i;
            const trPlaying = tr ? isPlayingTransition(i) : false;
            const trLevel = tr ? worstLevel(transitionIssues[i]) : null;
            const trMeta = tr ? TRANSITION_STYLE_META[tr.style] : null;
            const flexWeight = Math.max(1, Math.min(4, entry.playable_sec / 45));

            return (
              <Fragment key={entry.id}>
                <button
                  type="button"
                  onClick={() => onSelect({ kind: 'track', index: i })}
                  style={{
                    flexGrow: flexWeight,
                    borderColor: selected ? cs.hex : undefined,
                  }}
                  className={`relative min-w-[100px] flex-1 basis-0 h-10 px-2.5 rounded-lg border text-left transition-all cursor-pointer overflow-hidden ${
                    selected
                      ? 'bg-raised shadow-[0_0_12px_-4px_rgba(34,211,238,0.45)]'
                      : 'bg-panel/80 border-line hover:bg-raised/80 hover:border-line-strong'
                  }`}
                >
                  {/* Barra superior colorida pelo tom Camelot */}
                  <span
                    aria-hidden
                    className="absolute top-0 inset-x-0 h-[2.5px]"
                    style={{ backgroundColor: cs.hex, opacity: selected ? 1 : 0.6 }}
                  />
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="flex items-center gap-1 min-w-0">
                      <span className="text-[10px] font-mono-studio font-bold text-subtle">{i + 1}</span>
                      {playingThis && <PlayingBars className="h-2.5 w-2.5" />}
                      <span className={`text-[11.5px] font-medium truncate ${selected || playingThis ? 'text-fg' : 'text-fg/85'}`}>
                        {entry.name}
                      </span>
                    </span>
                    <span className="text-[10px] font-mono-studio font-semibold shrink-0" style={{ color: cs.text }}>
                      {entry.key}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono-studio text-subtle mt-0.5">
                    <span>{entry.bpm.toFixed(0)} BPM</span>
                    <span>{formatTime(entry.playable_sec)}</span>
                  </div>
                </button>

                {tr && trMeta && (
                  <button
                    type="button"
                    onClick={() => onSelect({ kind: 'transition', index: i })}
                    title={`Transição ${i + 1}: ${trMeta.title} (${tr.beats} batidas)`}
                    className={`relative shrink-0 w-10 h-10 rounded-lg border flex flex-col items-center justify-center gap-0.5 transition-all cursor-pointer ${
                      trSelected
                        ? 'bg-accent-soft border-accent text-fg shadow-[0_0_12px_-3px_rgba(34,211,238,0.5)]'
                        : 'bg-well border-line hover:bg-raised hover:border-line-strong'
                    }`}
                  >
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{
                        backgroundColor:
                          trLevel === 'critical'
                            ? '#fb7185'
                            : trLevel === 'warning'
                              ? '#fbbf24'
                              : trPlaying
                                ? '#22d3ee'
                                : trMeta.color,
                      }}
                    />
                    <span className="text-[9.5px] font-mono-studio font-bold text-muted">{tr.beats}b</span>
                  </button>
                )}
              </Fragment>
            );
          })}
        </div>
      </div>

      {/* Setlist lateral + Inspetor de detalhes */}
      <div className="flex-1 min-h-0 grid grid-cols-[minmax(320px,390px)_minmax(0,1fr)]">
        <nav aria-label="Setlist" className="min-h-0 overflow-y-auto border-r border-line bg-panel/35 p-3">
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
              const trMeta = tr ? TRANSITION_STYLE_META[tr.style] : null;
              return (
                <li key={entry.id}>
                  {/* Cartão da Música */}
                  <div
                    className={`group flex items-center gap-1 rounded-xl border transition-all ${
                      selected
                        ? 'bg-raised border-accent/45 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                        : 'border-transparent hover:bg-raised/60 hover:border-line'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelect({ kind: 'track', index: i })}
                      aria-current={selected ? 'true' : undefined}
                      className="flex-1 min-w-0 flex items-center gap-2.5 pl-2.5 py-2.5 text-left cursor-pointer"
                    >
                      <span
                        className={`w-6 h-6 shrink-0 rounded-full flex items-center justify-center text-[11px] font-mono-studio font-bold ${
                          selected
                            ? 'bg-accent text-accent-fg shadow-[0_0_8px_rgba(34,211,238,0.45)]'
                            : 'bg-well border border-line text-muted'
                        }`}
                      >
                        {i + 1}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="flex items-center gap-1.5 min-w-0">
                          {playingThis && <PlayingBars />}
                          <span className={`truncate text-[13px] font-medium ${playingThis ? 'text-accent' : 'text-fg'}`}>
                            {entry.name}
                          </span>
                        </span>
                        <span className="flex items-center gap-1.5 mt-1 text-[11px] font-mono-studio text-subtle">
                          <CamelotBadge musicalKey={entry.key} size="xs" />
                          {entry.pitch_shift_semitones !== 0 && (
                            <span className="text-cue">
                              {entry.pitch_shift_semitones > 0 ? '+' : '−'}
                              {Math.abs(entry.pitch_shift_semitones)}st
                            </span>
                          )}
                          <span>{entry.bpm.toFixed(0)} BPM</span>
                          <span>·</span>
                          <span>{formatTime(entry.playable_sec)}</span>
                          {entry.fx.length > 0 && (
                            <span className="inline-flex items-center gap-0.5 text-fx" title={`${entry.fx.length} efeito(s)`}>
                              <Wand2 className="w-2.5 h-2.5" aria-hidden />
                              {entry.fx.length}
                            </span>
                          )}
                          {(entry.loops?.length ?? 0) > 0 && (
                            <span className="inline-flex items-center gap-0.5 text-accent" title={`${entry.loops!.length} loop(s)`}>
                              <Repeat className="w-2.5 h-2.5" aria-hidden />
                              {entry.loops!.length}
                            </span>
                          )}
                          {(entry.cuts?.length ?? 0) > 0 && (
                            <span className="inline-flex items-center gap-0.5 text-deck-b" title={`${entry.cuts!.length} corte(s)`}>
                              <Scissors className="w-2.5 h-2.5" aria-hidden />
                              {entry.cuts!.length}
                            </span>
                          )}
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
                      className={`mr-1.5 w-8 h-8 rounded-full ${
                        playingThis ? 'bg-accent/15 text-accent' : ''
                      }`}
                    >
                      {playingThis ? <Pause className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5 fill-current ml-0.5" />}
                    </IconButton>
                  </div>

                  {/* Conector de Transição A → B */}
                  {tr && trMeta && (
                    <div className="flex items-stretch">
                      <span aria-hidden className="w-[36px] shrink-0 flex justify-center">
                        <span
                          className="w-[2px] rounded-full my-0.5"
                          style={{ backgroundColor: trSelected ? trMeta.color : 'rgba(255,255,255,0.12)' }}
                        />
                      </span>
                      <div
                        className={`flex-1 min-w-0 flex items-center gap-1 my-1 rounded-lg border transition-all ${
                          trSelected
                            ? 'bg-raised border-accent/45 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                            : 'bg-well/50 border-line/70 hover:bg-raised/60 hover:border-line-strong'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => onSelect({ kind: 'transition', index: i })}
                          aria-current={trSelected ? 'true' : undefined}
                          className="flex-1 min-w-0 flex items-center gap-2 px-2.5 py-1.5 text-left cursor-pointer"
                        >
                          {level ? (
                            <AlertTriangle className={`w-3.5 h-3.5 shrink-0 ${LEVEL_TEXT_CLASS[level]}`} aria-label="Precisa de atenção" />
                          ) : audit ? (
                            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-ok" aria-label="Sem problemas" />
                          ) : (
                            <span
                              aria-hidden
                              className="w-2 h-2 rounded-full shrink-0"
                              style={{ backgroundColor: trMeta.color }}
                            />
                          )}
                          <span className="min-w-0 flex-1 truncate text-xs">
                            <span className={trSelected ? 'text-fg font-medium' : 'text-muted'}>{trMeta.title}</span>
                            <span className="text-subtle font-mono-studio"> · {tr.beats}b</span>
                          </span>
                          <span
                            className="text-[10px] font-mono-studio text-subtle shrink-0"
                            title={`Harmonia Camelot: ${Math.round(tr.camelot_score * 100)}%`}
                          >
                            {Math.round(tr.camelot_score * 100)}%
                          </span>
                        </button>
                        <IconButton
                          label={trPlaying ? 'Pausar transição' : `Ouvir transição ${i + 1}`}
                          onClick={() => (trPlaying ? onPause() : void audition(i))}
                          disabled={auditioningIdx !== null && auditioningIdx !== i}
                          className={`w-7 h-7 mr-1 rounded-full ${trPlaying ? 'bg-fx/20 text-fx' : ''}`}
                        >
                          {auditioningIdx === i ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin text-accent" />
                          ) : trPlaying ? (
                            <Pause className="w-3 h-3 fill-current" />
                          ) : (
                            <Play className="w-3 h-3 fill-current ml-0.5" />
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
          <div className="max-w-[960px] p-6">{detail}</div>
        </section>
      </div>
    </div>
  );
}

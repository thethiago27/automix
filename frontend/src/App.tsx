import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Loader2, X } from 'lucide-react';
import { api, ApiError, getNativeBridge, pollJob } from './api/client';
import { audioEngine, type AudioSourceMeta, type PlayerState } from './audio/player';
import { CamelotWheel } from './components/CamelotWheel';
import type { CreateMixOptions } from './components/CreateMixPanel';
import { ExportView } from './components/ExportView';
import { FxLabView } from './components/FxLabView';
import { LibraryView } from './components/LibraryView';
import { MixView } from './components/MixView';
import { DiagnosticLightbox } from './components/Modals';
import { ReviewModal } from './components/ReviewModal';
import { TopBar } from './components/TopBar';
import { TrainerView } from './components/TrainerView';
import { TransportDock } from './components/TransportDock';
import { IconButton } from './components/ui';
import { YamlEditorView } from './components/YamlEditorView';
import type {
  HealthInfo,
  JobStatus,
  MixAuditData,
  MixPlanData,
  MixSelection,
  ModelInfo,
  RenderResultData,
  ReviewReportData,
  StudioTab,
  TrackSummary,
  TrackWaveformData,
  TrainEpochPoint,
  TrainingDataSummary,
  TrainReportData,
  TransitionAudition,
  TransitionStyle,
} from './types/studio';
import { TRANSITION_STYLE_META } from './utils/music';

interface ToastItem {
  id: number;
  message: string;
  kind: 'ok' | 'err';
}

const VALID_TABS: StudioTab[] = ['library', 'mix', 'export', 'camelot', 'fxlab', 'trainer', 'yaml'];
/** Links antigos (?tab=studio, ?tab=transitions) continuam funcionando. */
const LEGACY_TABS: Record<string, StudioTab> = { studio: 'mix', transitions: 'mix' };

function tabFromUrl(): StudioTab | null {
  const q = new URLSearchParams(window.location.search).get('tab');
  if (!q) return null;
  if (VALID_TABS.includes(q as StudioTab)) return q as StudioTab;
  return LEGACY_TABS[q] ?? null;
}

export default function App() {
  const [tab, setTabState] = useState<StudioTab | null>(tabFromUrl);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [plan, setPlan] = useState<MixPlanData | null>(null);
  const [lastRender, setLastRender] = useState<RenderResultData | null>(null);
  const [lastReview, setLastReview] = useState<ReviewReportData | null>(null);
  const [audit, setAudit] = useState<MixAuditData | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [activeModelPath, setActiveModelPath] = useState<string | null>(null);

  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null);
  const [mixSelection, setMixSelection] = useState<MixSelection>({ kind: 'transition', index: 0 });
  const [waveformCache, setWaveformCache] = useState<Record<string, TrackWaveformData>>({});

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [trainHistory, setTrainHistory] = useState<TrainEpochPoint[]>([]);
  const [lastTrain, setLastTrain] = useState<TrainReportData | null>(null);
  const [trainingData, setTrainingData] = useState<TrainingDataSummary>({ reviewed_transitions: 0, style_changed: 0 });

  const [reviewOpen, setReviewOpen] = useState(false);
  const [diagnosticUrl, setDiagnosticUrl] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const [player, setPlayer] = useState<PlayerState>(() => audioEngine.getState());
  const filePickerRef = useRef<HTMLInputElement>(null);
  const auditSupported = useRef(true);

  const setTab = useCallback((next: StudioTab) => {
    setTabState(next);
    const url = new URL(window.location.href);
    url.searchParams.set('tab', next);
    window.history.replaceState(null, '', url);
  }, []);

  const pushToast = useCallback((message: string, kind: 'ok' | 'err' = 'ok') => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, kind }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, kind === 'err' ? 7000 : 4500);
  }, []);

  useEffect(() => audioEngine.subscribe(setPlayer), []);

  const refreshState = useCallback(async () => {
    try {
      const snap = await api.state();
      setTracks(snap.tracks);
      setPlan(snap.plan);
      setLastRender(snap.last_render);
      setLastReview(snap.last_review ?? null);
      setModels(snap.models);
      if (snap.train_history.length > 0) setTrainHistory(snap.train_history);
      setLastTrain(snap.last_train ?? null);
      if (snap.training_data) setTrainingData(snap.training_data);
      setSelectedTrackId((prev) => {
        if (prev && snap.tracks.some((t) => t.track_id === prev)) return prev;
        return snap.tracks[0]?.track_id ?? null;
      });
      // Primeira carga sem ?tab: abre onde o trabalho está
      setTabState((cur) => cur ?? (snap.plan ? 'mix' : 'library'));
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Falha ao sincronizar estado', 'err');
      setTabState((cur) => cur ?? 'library');
    }
  }, [pushToast]);

  useEffect(() => {
    void api.health().then(setHealth).catch(() => {});
    void refreshState();
  }, [refreshState]);

  // Forma de onda da música selecionada (sob demanda)
  useEffect(() => {
    if (!selectedTrackId || waveformCache[selectedTrackId]) return;
    let cancelled = false;
    void api
      .trackWaveform(selectedTrackId)
      .then((wf) => {
        if (!cancelled) setWaveformCache((prev) => ({ ...prev, [selectedTrackId]: wf }));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedTrackId, waveformCache]);

  // Auditoria automática do mix (some sozinha se o servidor não tiver o endpoint)
  const planYaml = plan?.yaml ?? null;
  useEffect(() => {
    if (!planYaml || !auditSupported.current) {
      setAudit(null);
      return;
    }
    let cancelled = false;
    const t = setTimeout(() => {
      api
        .auditPlan()
        .then((a) => {
          if (!cancelled) setAudit(a);
        })
        .catch((err) => {
          if (cancelled) return;
          setAudit(null);
          if (err instanceof ApiError && (err.status === 404 || err.status === 405)) auditSupported.current = false;
        });
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [planYaml]);

  // Na etapa Mix, a música selecionada segue a posição escolhida quando o plano muda
  // (reordenar, aplicar mix.yaml). Só no Mix, para não mexer no seletor da tela Efeitos.
  useEffect(() => {
    if (tab !== 'mix' || mixSelection.kind !== 'track') return;
    const tid = plan?.tracks[mixSelection.index]?.track_id;
    if (tid) setSelectedTrackId(tid);
  }, [tab, plan, mixSelection]);

  const trackJob = useCallback(
    async (jobId: string, onDone?: (job: JobStatus) => void) => {
      try {
        const finalJob = await pollJob(jobId, (j) => {
          setActiveJob(j);
          if (j.kind === 'train' && Array.isArray(j.extra?.history)) {
            setTrainHistory(j.extra.history as TrainEpochPoint[]);
          }
        });
        if (finalJob.status === 'error') {
          pushToast(finalJob.error ?? 'Erro no processamento', 'err');
        } else {
          pushToast(finalJob.message || 'Concluído', 'ok');
          onDone?.(finalJob);
        }
        await refreshState();
      } catch (err) {
        pushToast(err instanceof Error ? err.message : 'Erro acompanhando tarefa', 'err');
      } finally {
        setTimeout(() => setActiveJob((cur) => (cur?.id === jobId ? null : cur)), 1400);
      }
    },
    [pushToast, refreshState]
  );

  /* ---------------- Importação (janela nativa + navegador) ---------------- */

  const handlePickFiles = async () => {
    const bridge = getNativeBridge();
    if (bridge) {
      const paths = await bridge.pick_audio_files();
      if (paths && paths.length > 0) {
        const { job_id } = await api.importPaths(paths);
        void trackJob(job_id);
      }
      return;
    }
    filePickerRef.current?.click();
  };

  const handlePickFolder = async () => {
    const bridge = getNativeBridge();
    if (bridge) {
      const dirs = await bridge.pick_audio_folder();
      if (dirs && dirs.length > 0) {
        const { job_id } = await api.importPaths(dirs);
        void trackJob(job_id);
      }
      return;
    }
    const raw = window.prompt('Caminho completo da pasta de músicas:');
    if (raw && raw.trim()) {
      try {
        const { job_id } = await api.importPaths([raw.trim()]);
        void trackJob(job_id);
      } catch (err) {
        pushToast(err instanceof Error ? err.message : 'Pasta inválida', 'err');
      }
    }
  };

  const handleUploadFiles = async (files: File[]) => {
    try {
      const { job_id } = await api.uploadFiles(files);
      void trackJob(job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao enviar arquivos', 'err');
    }
  };

  const handleLoadDemo = async () => {
    try {
      const { job_id } = await api.loadDemoPack();
      void trackJob(job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao gerar músicas demo', 'err');
    }
  };

  const handleDeleteTrack = async (trackId: string) => {
    try {
      await api.deleteTrack(trackId);
      setTracks((prev) => prev.filter((t) => t.track_id !== trackId));
      if (selectedTrackId === trackId) setSelectedTrackId(null);
      pushToast('Música removida');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao remover música', 'err');
    }
  };

  /* ---------------- Reprodução ---------------- */

  const playSource = (meta: AudioSourceMeta, startSec = 0) => {
    void audioEngine.loadAndPlay(meta, startSec);
  };

  const handlePlayTrack = (track: TrackSummary, sec?: number) => {
    const url = `/api/audio/track/${encodeURIComponent(track.track_id)}`;
    if (sec === undefined && player.meta?.url === url && player.playing) {
      audioEngine.pause();
      return;
    }
    const cachedWf = waveformCache[track.track_id];
    playSource(
      {
        id: `track-${track.track_id}`,
        title: track.name,
        subtitle: `${track.bpm.toFixed(1)} BPM · ${track.key} (${track.key_name})`,
        url,
        badge: 'Música',
        deckLabel: 'DECK',
        accent: 'cyan',
        bpm: track.bpm,
        musicalKey: track.key,
        trackId: track.track_id,
        waveform: cachedWf?.waveform,
      },
      sec ?? 0
    );
    if (!cachedWf) {
      void api
        .trackWaveform(track.track_id)
        .then((wf) => {
          setWaveformCache((prev) => ({ ...prev, [track.track_id]: wf }));
          audioEngine.updateMeta({ waveform: wf.waveform }, url);
        })
        .catch(() => {});
    }
  };

  const handlePlayFullMix = (startSec = 0) => {
    if (!lastRender) return;
    playSource(
      {
        id: `master-${lastRender.audio_url}`,
        title: 'Master do Set',
        subtitle: `${lastRender.lufs.toFixed(1)} LUFS · pico ${lastRender.true_peak_db.toFixed(1)} dBTP`,
        url: lastRender.audio_url,
        badge: 'Mix',
        deckLabel: 'MASTER',
        accent: 'mint',
        waveform: lastRender.waveform,
        transitionSpans: lastRender.transition_spans_sec,
      },
      startSec
    );
  };

  const handlePlayTransitionsPreview = () => {
    if (!lastRender?.preview_url) return;
    playSource({
      id: `preview-${lastRender.preview_url}`,
      title: 'Só as transições',
      subtitle: 'Trechos costurados das transições do mix exportado',
      url: lastRender.preview_url,
      badge: 'Prévia',
      deckLabel: 'PRÉVIA',
      accent: 'violet',
    });
  };

  /* ---------------- Mix, transições e exportação ---------------- */

  const handleCreateMix = async (opts: CreateMixOptions) => {
    try {
      const { job_id } = await api.createAutoPlan(opts);
      void trackJob(job_id, () => {
        setMixSelection({ kind: 'transition', index: 0 });
        setTab('mix');
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao criar o mix', 'err');
    }
  };

  const handleReviewPlan = async (opts: {
    model_id: string | null;
    api_key: string | null;
    max_turns: number;
    ddsp_steps: number;
    allow_reorder: boolean;
    allow_audio_audit: boolean;
    include_diagnostic_image: boolean;
    user_instructions: string | null;
  }) => {
    try {
      const { job_id } = await api.reviewPlan(opts);
      void trackJob(job_id, () => {
        setReviewOpen(true);
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao iniciar a revisão com IA', 'err');
    }
  };

  const handleLoadYaml = async () => {
    const bridge = getNativeBridge();
    const path = bridge ? await bridge.pick_mixplan() : window.prompt('Caminho do arquivo mix.yaml:');
    if (!path) return;
    try {
      const res = await api.loadPlan(path);
      setPlan(res.plan);
      setMixSelection({ kind: 'transition', index: 0 });
      pushToast(`Mix aberto: ${path}`);
      if (res.job_id) void trackJob(res.job_id);
      else await refreshState();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível abrir o mix.yaml', 'err');
    }
  };

  const handleSaveYaml = async () => {
    const bridge = getNativeBridge();
    let dest: string | null = null;
    if (bridge) {
      dest = await bridge.save_mixplan_dialog('mix.yaml');
      if (!dest) return;
    }
    try {
      const res = await api.savePlan(dest);
      pushToast(`mix.yaml salvo em ${res.saved_path}`);
      await refreshState();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao salvar o mix.yaml', 'err');
    }
  };

  const handleApplyYaml = async (yamlText: string) => {
    try {
      const res = await api.updateYaml(yamlText);
      setPlan(res.plan);
      pushToast('Alterações do mix.yaml aplicadas');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'mix.yaml inválido', 'err');
    }
  };

  const handleUpdatePlanTrack = async (trackIndex: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updatePlanTrack(trackIndex, patch);
      setPlan(res.plan);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao atualizar a música', 'err');
    }
  };

  const handleReorderPlan = async (order: string[]) => {
    try {
      const res = await api.reorderPlanTracks(order);
      setPlan(res.plan);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao reordenar', 'err');
    }
  };

  const handleUpdateTransition = async (idx: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updateTransition(idx, patch);
      setPlan(res.plan);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao atualizar a transição', 'err');
    }
  };

  const handleOptimizeTransition = async (idx: number, steps: number, style?: TransitionStyle) => {
    try {
      const res = await api.optimizeTransition(idx, steps, style);
      setPlan(res.plan);
      const imp = res.ddsp_metrics.improvement_pct ?? 0;
      pushToast(`Transição otimizada: ${imp >= 0 ? '+' : ''}${imp.toFixed(0)}% melhor que um crossfade simples`);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao otimizar a transição', 'err');
    }
  };

  const handleAuditionTransition = async (idx: number): Promise<TransitionAudition | null> => {
    try {
      const aud = await api.auditionTransition(idx);
      const tr = plan?.transitions[idx];
      await refreshState();
      playSource({
        id: `tr-${idx}-${aud.audio_url}`,
        title: tr ? `${tr.from_name} → ${tr.to_name}` : `Transição ${idx + 1}`,
        subtitle: tr ? `${TRANSITION_STYLE_META[tr.style].title} · ${tr.beats} batidas` : 'Prévia da transição',
        url: aud.audio_url,
        badge: 'Transição',
        deckLabel: 'A → B',
        accent: 'violet',
        bpm: tr?.bpm_a,
        musicalKey: tr ? `${tr.key_a} → ${tr.key_b}` : undefined,
        fromTitle: tr?.from_name,
        toTitle: tr?.to_name,
        highlightStart: aud.transition_start_sec,
        highlightEnd: aud.transition_end_sec,
      });
      return aud;
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao preparar a prévia da transição', 'err');
      return null;
    }
  };

  const handleRenderMix = async (opts: { format: string; output_path: string | null; include_preview: boolean }) => {
    try {
      const { job_id } = await api.renderMix(opts);
      void trackJob(job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao exportar o mix', 'err');
    }
  };

  const handleStartTrain = async (payload: {
    output_name: string;
    epochs: number;
    n_pairs: number;
    batch_size: number;
    lr: number;
    device: string;
    use_reviewed: boolean;
  }) => {
    try {
      setTrainHistory([]);
      const { job_id } = await api.startTraining(payload);
      void trackJob(job_id, (doneJob) => {
        const res = doneJob.result as { checkpoint_path?: string } | null;
        if (res?.checkpoint_path) setActiveModelPath(res.checkpoint_path);
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao iniciar o treino', 'err');
    }
  };

  const selectInMix = (sel: MixSelection) => {
    setMixSelection(sel);
    if (sel.kind === 'track') {
      const tid = plan?.tracks[sel.index]?.track_id;
      if (tid) setSelectedTrackId(tid);
    }
  };

  const openFxForTrack = (trackId: string) => {
    setSelectedTrackId(trackId);
    setTab('fxlab');
  };

  const selectedTrack = tracks.find((t) => t.track_id === selectedTrackId) ?? tracks[0] ?? null;
  const selectedWaveform = selectedTrack ? waveformCache[selectedTrack.track_id] ?? null : null;
  const isBusy = activeJob !== null && (activeJob.status === 'queued' || activeJob.status === 'running');
  const isTraining = isBusy && activeJob?.kind === 'train';
  const isRendering = isBusy && activeJob?.kind === 'render';
  const playingUrl = player.meta?.url ?? null;
  const currentTab: StudioTab = tab ?? 'library';

  return (
    <div className="h-screen w-screen flex flex-col bg-base text-fg overflow-hidden">
      <input
        ref={filePickerRef}
        type="file"
        multiple
        accept=".wav,.mp3,.flac,.m4a,.ogg,.aiff,.aif,audio/*"
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          if (files.length > 0) void handleUploadFiles(files);
          e.target.value = '';
        }}
      />

      <TopBar
        activeTab={currentTab}
        onSelectTab={setTab}
        trackCount={tracks.length}
        transitionCount={plan?.transitions.length ?? 0}
        hasPlan={plan !== null}
        hasRender={lastRender !== null}
        onLoadYaml={() => void handleLoadYaml()}
        onSaveYaml={() => void handleSaveYaml()}
      />

      <main className="flex-1 min-h-0 relative overflow-hidden">
        {tab === null ? null : (
          <>
            {tab === 'library' && (
              <LibraryView
                tracks={tracks}
                plan={plan}
                playingUrl={playingUrl}
                isPlaying={player.playing}
                isBusy={isBusy}
                models={models}
                activeModelPath={activeModelPath}
                llmHealth={health?.llm_review}
                onPlayTrack={(t) => handlePlayTrack(t)}
                onDeleteTrack={(tid) => void handleDeleteTrack(tid)}
                onPickFiles={() => void handlePickFiles()}
                onPickFolder={() => void handlePickFolder()}
                onUploadFiles={(files) => void handleUploadFiles(files)}
                onLoadDemo={() => void handleLoadDemo()}
                onCreateMix={(opts) => void handleCreateMix(opts)}
                onGoToMix={() => setTab('mix')}
              />
            )}

            {tab === 'mix' && (
              <MixView
                plan={plan}
                tracks={tracks}
                audit={audit}
                lastReview={lastReview}
                llmHealth={health?.llm_review}
                selection={mixSelection}
                onSelect={selectInMix}
                waveform={selectedWaveform}
                playingUrl={playingUrl}
                isPlaying={player.playing}
                playheadSec={player.currentTime}
                isBusy={isBusy}
                onPlayTrackAt={(t, sec) => handlePlayTrack(t, sec)}
                onPause={() => audioEngine.pause()}
                onUpdatePlanTrack={handleUpdatePlanTrack}
                onReorder={(order) => void handleReorderPlan(order)}
                onUpdateTransition={handleUpdateTransition}
                onOptimize={handleOptimizeTransition}
                onAudition={handleAuditionTransition}
                onOpenFxForTrack={openFxForTrack}
                onOpenReview={() => setReviewOpen(true)}
                onGoToExport={() => setTab('export')}
                onGoToLibrary={() => setTab('library')}
              />
            )}

            {tab === 'export' && (
              <ExportView
                plan={plan}
                lastRender={lastRender}
                hasFfmpeg={health?.has_ffmpeg ?? false}
                isBusy={isBusy}
                isRendering={isRendering}
                isPlayingMaster={Boolean(player.playing && lastRender && playingUrl === lastRender.audio_url)}
                masterPlayheadSec={lastRender && playingUrl === lastRender.audio_url ? player.currentTime : null}
                onRender={(opts) => void handleRenderMix(opts)}
                onPlayMaster={(sec) => handlePlayFullMix(sec)}
                onPause={() => audioEngine.pause()}
                onPlayTransitionsPreview={handlePlayTransitionsPreview}
                onOpenDiagnostic={() => setDiagnosticUrl(lastRender?.diagnostic_url ?? null)}
                onGoToMix={() => setTab(plan ? 'mix' : 'library')}
              />
            )}

            {tab === 'camelot' && (
              <CamelotWheel
                tracks={tracks}
                plan={plan}
                onSelectTrack={(tid) => {
                  setSelectedTrackId(tid);
                  const idx = plan?.tracks.findIndex((t) => t.track_id === tid) ?? -1;
                  if (idx >= 0) {
                    setMixSelection({ kind: 'track', index: idx });
                    setTab('mix');
                  } else {
                    setTab('library');
                  }
                }}
                onPlayTrack={(t) => handlePlayTrack(t)}
              />
            )}

            {tab === 'fxlab' && (
              <FxLabView
                tracks={tracks}
                selectedTrackId={selectedTrack?.track_id ?? null}
                waveform={selectedWaveform}
                plan={plan}
                onSelectTrack={(tid) => setSelectedTrackId(tid)}
                onPlayUrl={(meta) => playSource(meta, 0)}
                onPlanUpdated={setPlan}
                onToast={pushToast}
              />
            )}

            {tab === 'trainer' && (
              <TrainerView
                tracks={tracks}
                models={models}
                activeModelPath={activeModelPath}
                history={trainHistory}
                lastTrain={lastTrain}
                trainingData={trainingData}
                isTraining={isTraining}
                trainProgress={activeJob?.progress ?? 0}
                trainMessage={activeJob?.message ?? ''}
                deviceDefault={health?.device ?? 'cpu'}
                onStartTrain={handleStartTrain}
                onSelectActiveModel={(p) => {
                  setActiveModelPath(p);
                  pushToast(p ? 'Modelo treinado ativado para os próximos mixes' : 'Voltando ao modelo padrão');
                }}
              />
            )}

            {tab === 'yaml' && (
              <YamlEditorView
                plan={plan}
                onApplyYaml={handleApplyYaml}
                onSaveYaml={handleSaveYaml}
                onLoadYaml={() => void handleLoadYaml()}
              />
            )}
          </>
        )}

        {/* Tarefa em andamento. O log técnico da última etapa fica só na dica (title). */}
        {activeJob && (
          <div
            role="status"
            aria-live="polite"
            title={activeJob.logs.length > 0 ? activeJob.logs[activeJob.logs.length - 1] : undefined}
            className="animate-fade-in absolute bottom-4 right-4 w-[340px] rounded-xl bg-raised border border-line-strong p-3.5 shadow-[0_12px_32px_-8px_rgba(0,0,0,0.7)] z-30"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                {activeJob.status === 'error' ? (
                  <AlertCircle className="w-4 h-4 text-bad shrink-0" aria-hidden />
                ) : activeJob.status === 'done' ? (
                  <CheckCircle2 className="w-4 h-4 text-ok shrink-0" aria-hidden />
                ) : (
                  <Loader2 className="w-4 h-4 text-accent animate-spin shrink-0" aria-hidden />
                )}
                <span className="text-[13px] font-medium text-fg truncate">{activeJob.message}</span>
              </div>
              <span className="text-xs text-muted tabular-nums shrink-0">{Math.round(activeJob.progress * 100)}%</span>
            </div>
            <div className="mt-2.5 h-1 rounded-full bg-hover overflow-hidden">
              <div
                className="h-full rounded-full bg-accent transition-[width] duration-300"
                style={{ width: `${Math.max(3, Math.round(activeJob.progress * 100))}%` }}
              />
            </div>
          </div>
        )}

        {/* Avisos */}
        {toasts.length > 0 && (
          <div className="absolute top-4 right-4 z-40 space-y-2 w-[360px]" aria-live="polite">
            {toasts.map((t) => (
              <div
                key={t.id}
                role={t.kind === 'err' ? 'alert' : 'status'}
                className="animate-fade-in flex items-start gap-2.5 pl-3.5 pr-1.5 py-2 rounded-xl bg-raised border border-line-strong shadow-[0_12px_32px_-8px_rgba(0,0,0,0.7)]"
              >
                {t.kind === 'err' ? (
                  <AlertCircle className="w-4 h-4 mt-1.5 text-bad shrink-0" aria-hidden />
                ) : (
                  <CheckCircle2 className="w-4 h-4 mt-1.5 text-ok shrink-0" aria-hidden />
                )}
                <span className="flex-1 py-1 text-[13px] text-fg leading-snug break-words">{t.message}</span>
                <IconButton label="Fechar aviso" onClick={() => setToasts((prev) => prev.filter((x) => x.id !== t.id))} className="w-7 h-7">
                  <X className="w-3.5 h-3.5" />
                </IconButton>
              </div>
            ))}
          </div>
        )}
      </main>

      <TransportDock player={player} />

      <ReviewModal
        open={reviewOpen}
        isBusy={isBusy}
        llmHealth={health?.llm_review}
        lastReview={lastReview}
        onClose={() => setReviewOpen(false)}
        onRunReview={(opts) => void handleReviewPlan(opts)}
      />

      <DiagnosticLightbox url={diagnosticUrl} onClose={() => setDiagnosticUrl(null)} />
    </div>
  );
}

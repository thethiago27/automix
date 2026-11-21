import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Loader2, X } from 'lucide-react';
import { api, getNativeBridge, pollJob } from './api/client';
import { audioEngine, type AudioSourceMeta, type PlayerState } from './audio/player';
import { CamelotWheel } from './components/CamelotWheel';
import { FxLabView } from './components/FxLabView';
import { LibrarySidebar } from './components/LibrarySidebar';
import { AutoMixModal, DiagnosticLightbox, RenderModal } from './components/Modals';
import { StudioWorkspace } from './components/StudioWorkspace';
import { TopBar } from './components/TopBar';
import { TrainerView } from './components/TrainerView';
import { TransitionEditor } from './components/TransitionEditor';
import { TransportDock } from './components/TransportDock';
import { YamlEditorView } from './components/YamlEditorView';
import type {
  EnergyArc,
  HealthInfo,
  JobStatus,
  MixPlanData,
  ModelInfo,
  RenderResultData,
  StudioTab,
  TrackSummary,
  TrackWaveformData,
  TrainEpochPoint,
  TransitionAudition,
  TransitionStyle,
} from './types/studio';

interface ToastItem {
  id: number;
  message: string;
  kind: 'ok' | 'err';
}

const VALID_TABS: StudioTab[] = ['studio', 'transitions', 'camelot', 'fxlab', 'trainer', 'yaml'];

export default function App() {
  const [tab, setTab] = useState<StudioTab>(() => {
    const q = new URLSearchParams(window.location.search).get('tab') as StudioTab | null;
    return q && VALID_TABS.includes(q) ? q : 'studio';
  });
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [plan, setPlan] = useState<MixPlanData | null>(null);
  const [lastRender, setLastRender] = useState<RenderResultData | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [activeModelPath, setActiveModelPath] = useState<string | null>(null);

  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null);
  const [selectedTransitionIdx, setSelectedTransitionIdx] = useState<number>(0);
  const [waveformCache, setWaveformCache] = useState<Record<string, TrackWaveformData>>({});

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [trainHistory, setTrainHistory] = useState<TrainEpochPoint[]>([]);

  const [autoMixOpen, setAutoMixOpen] = useState(false);
  const [renderOpen, setRenderOpen] = useState(false);
  const [diagnosticUrl, setDiagnosticUrl] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const [player, setPlayer] = useState<PlayerState>(() => audioEngine.getState());
  const filePickerRef = useRef<HTMLInputElement>(null);

  const pushToast = useCallback((message: string, kind: 'ok' | 'err' = 'ok') => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, kind }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  // Subscribe to Web Audio Player
  useEffect(() => audioEngine.subscribe(setPlayer), []);

  // Refresh studio snapshot
  const refreshState = useCallback(async () => {
    try {
      const snap = await api.state();
      setTracks(snap.tracks);
      setPlan(snap.plan);
      setLastRender(snap.last_render);
      setModels(snap.models);
      if (snap.train_history.length > 0) setTrainHistory(snap.train_history);
      setSelectedTrackId((prev) => {
        if (prev && snap.tracks.some((t) => t.track_id === prev)) return prev;
        return snap.tracks[0]?.track_id ?? null;
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Falha ao sincronizar estado', 'err');
    }
  }, [pushToast]);

  // Initial load
  useEffect(() => {
    void api.health().then(setHealth).catch(() => {});
    void refreshState();
  }, [refreshState]);

  // Fetch RGB waveform on demand for selected track
  useEffect(() => {
    if (!selectedTrackId || waveformCache[selectedTrackId]) return;
    let cancelled = false;
    void api
      .trackWaveform(selectedTrackId)
      .then((wf) => {
        if (!cancelled) {
          setWaveformCache((prev) => ({ ...prev, [selectedTrackId]: wf }));
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedTrackId, waveformCache]);

  // Helper to track async job with live progress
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
          pushToast(finalJob.message || 'Concluído!', 'ok');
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

  // --- Track Import Handlers (Native pywebview + Browser Fallback) ---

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
    const raw = window.prompt('Informe o caminho absoluto da pasta de músicas:');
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
      pushToast(err instanceof Error ? err.message : 'Erro no upload', 'err');
    }
  };

  const handleLoadDemo = async () => {
    try {
      const { job_id } = await api.loadDemoPack();
      void trackJob(job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao gerar demo', 'err');
    }
  };

  const handleDeleteTrack = async (trackId: string) => {
    try {
      await api.deleteTrack(trackId);
      setTracks((prev) => prev.filter((t) => t.track_id !== trackId));
      if (selectedTrackId === trackId) setSelectedTrackId(null);
      pushToast('Faixa removida da biblioteca');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao remover faixa', 'err');
    }
  };

  // --- Playback Helpers ---

  const playSource = (meta: AudioSourceMeta, startSec = 0) => {
    void audioEngine.loadAndPlay(meta, startSec);
  };

  const handlePlayTrack = (track: TrackSummary, sec?: number) => {
    const url = `/api/audio/track/${encodeURIComponent(track.track_id)}`;
    if (sec === undefined && player.meta?.url === url && player.playing) {
      audioEngine.pause();
      return;
    }
    playSource(
      {
        id: `track-${track.track_id}`,
        title: track.name,
        subtitle: `${track.bpm.toFixed(1)} BPM · ${track.key} (${track.key_short}) · ${track.lufs.toFixed(1)} LUFS`,
        url,
        badge: 'TRACK',
        accent: 'cyan',
      },
      sec ?? 0
    );
  };

  const handlePlayFullMix = () => {
    if (!lastRender) return;
    playSource({
      id: `master-${lastRender.audio_url}`,
      title: 'AutoMix Set Masterizado',
      subtitle: `${lastRender.lufs.toFixed(1)} LUFS · True Peak ${lastRender.true_peak_db.toFixed(1)} dBTP`,
      url: lastRender.audio_url,
      badge: 'MASTER',
      accent: 'mint',
    });
  };

  const handlePlayTransitionsPreview = () => {
    if (!lastRender?.preview_url) return;
    playSource({
      id: `preview-${lastRender.preview_url}`,
      title: 'Prévia Rápida das Viradas',
      subtitle: 'Recorte sequencial das transições masterizadas',
      url: lastRender.preview_url,
      badge: 'VIRADAS',
      accent: 'violet',
    });
  };

  // --- MixPlan, Transitions & Render Handlers ---

  const handleCreateAutoPlan = async (opts: {
    energy_arc: EnergyArc;
    target_lufs: number;
    transition_beats: number | null;
    allow_pitch_shift: boolean;
    use_stems: boolean;
    add_track_fx: boolean;
    ddsp_steps: number;
    model_path: string | null;
  }) => {
    try {
      const { job_id } = await api.createAutoPlan(opts);
      void trackJob(job_id, () => {
        setSelectedTransitionIdx(0);
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao planejar AutoMix', 'err');
    }
  };

  const handleLoadYaml = async () => {
    const bridge = getNativeBridge();
    let path: string | null = null;
    if (bridge) {
      path = await bridge.pick_mixplan();
    } else {
      path = window.prompt('Caminho do arquivo mix.yaml:');
    }
    if (!path) return;
    try {
      const res = await api.loadPlan(path);
      setPlan(res.plan);
      setSelectedTransitionIdx(0);
      pushToast(`Roteiro carregado: ${path}`);
      if (res.job_id) void trackJob(res.job_id);
      else await refreshState();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Falha ao carregar YAML', 'err');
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
      pushToast(`Roteiro salvo em: ${res.saved_path}`);
      await refreshState();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao salvar YAML', 'err');
    }
  };

  const handleApplyYaml = async (yamlText: string) => {
    try {
      const res = await api.updateYaml(yamlText);
      setPlan(res.plan);
      pushToast('mix.yaml validado e aplicado ao estúdio!');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'YAML inválido', 'err');
    }
  };

  const handleUpdatePlanTrack = async (trackIndex: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updatePlanTrack(trackIndex, patch);
      setPlan(res.plan);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao atualizar faixa', 'err');
    }
  };

  const handleReorderPlan = async (order: string[]) => {
    try {
      const res = await api.reorderPlanTracks(order);
      setPlan(res.plan);
      pushToast('Ordem do setlist atualizada!');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao reordenar', 'err');
    }
  };

  const handleUpdateTransition = async (idx: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updateTransition(idx, patch);
      setPlan(res.plan);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao atualizar transição', 'err');
    }
  };

  const handleOptimizeTransition = async (idx: number, steps: number, style?: TransitionStyle) => {
    try {
      const res = await api.optimizeTransition(idx, steps, style);
      setPlan(res.plan);
      const imp = res.ddsp_metrics.improvement_pct ?? 0;
      pushToast(`DDSP otimizado! Ganho psicoacústico: ${imp >= 0 ? '+' : ''}${imp.toFixed(1)}%`);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro na otimização DDSP', 'err');
    }
  };

  const handleAuditionTransition = async (idx: number): Promise<TransitionAudition | null> => {
    try {
      const aud = await api.auditionTransition(idx);
      const tr = plan?.transitions[idx];
      await refreshState();
      playSource({
        id: `tr-${idx}-${aud.audio_url}`,
        title: tr ? `${tr.from_name} → ${tr.to_name}` : `Transição #${idx + 1}`,
        subtitle: tr
          ? `${tr.style} · ${tr.beats}B · Kick sync ${aud.kick_shift_ms >= 0 ? '+' : ''}${aud.kick_shift_ms}ms`
          : 'Prévia de transição',
        url: aud.audio_url,
        badge: 'VIRADA',
        accent: 'violet',
        highlightStart: aud.transition_start_sec,
        highlightEnd: aud.transition_end_sec,
      });
      return aud;
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao renderizar prévia da virada', 'err');
      return null;
    }
  };

  const handleRenderMix = async (opts: {
    format: string;
    output_path: string | null;
    include_preview: boolean;
  }) => {
    try {
      const { job_id } = await api.renderMix(opts);
      void trackJob(job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao renderizar set', 'err');
    }
  };

  const handleStartTrain = async (payload: {
    output_name: string;
    epochs: number;
    n_pairs: number;
    batch_size: number;
    lr: number;
    device: string;
  }) => {
    try {
      setTrainHistory([]);
      const { job_id } = await api.startTraining(payload);
      void trackJob(job_id, (doneJob) => {
        const res = doneJob.result as { checkpoint_path?: string } | null;
        if (res?.checkpoint_path) setActiveModelPath(res.checkpoint_path);
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao iniciar treino', 'err');
    }
  };

  const selectedTrack = tracks.find((t) => t.track_id === selectedTrackId) ?? tracks[0] ?? null;
  const selectedWaveform = selectedTrack ? waveformCache[selectedTrack.track_id] ?? null : null;
  const isBusy = activeJob !== null && (activeJob.status === 'queued' || activeJob.status === 'running');
  const isTraining = isBusy && activeJob?.kind === 'train';

  return (
    <div className="h-screen w-screen flex flex-col bg-[#07090e] text-[#eef2ff] studio-ambient overflow-hidden">
      {/* Hidden browser file input */}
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

      {/* Top Studio Bar */}
      <TopBar
        activeTab={tab}
        onSelectTab={setTab}
        health={health}
        trackCount={tracks.length}
        plan={plan}
        isBusy={isBusy}
        onOpenAutoMix={() => setAutoMixOpen(true)}
        onOpenRender={() => setRenderOpen(true)}
        onLoadYaml={() => void handleLoadYaml()}
      />

      {/* Main Middle Area: Library Sidebar + Active Workbench */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <LibrarySidebar
          tracks={tracks}
          plan={plan}
          selectedTrackId={selectedTrack?.track_id ?? null}
          playingUrl={player.meta?.url ?? null}
          isPlaying={player.playing}
          isBusy={isBusy}
          onSelectTrack={(tid) => setSelectedTrackId(tid)}
          onPlayTrack={(t) => handlePlayTrack(t)}
          onDeleteTrack={(tid) => void handleDeleteTrack(tid)}
          onPickFiles={() => void handlePickFiles()}
          onPickFolder={() => void handlePickFolder()}
          onUploadFiles={(files) => void handleUploadFiles(files)}
          onLoadDemo={() => void handleLoadDemo()}
        />

        <main className="flex-1 min-w-0 h-full overflow-hidden relative">
          {tab === 'studio' && (
            <StudioWorkspace
              tracks={tracks}
              selectedTrack={selectedTrack}
              waveform={selectedWaveform}
              plan={plan}
              lastRender={lastRender}
              playingUrl={player.meta?.url ?? null}
              isPlaying={player.playing}
              playheadSec={player.currentTime}
              isBusy={isBusy}
              onSelectTrack={(tid) => setSelectedTrackId(tid)}
              onPlayTrackAt={(t, sec) => handlePlayTrack(t, sec)}
              onUpdatePlanTrack={handleUpdatePlanTrack}
              onEditTransition={(idx) => {
                setSelectedTransitionIdx(idx);
                setTab('transitions');
              }}
              onReorderPlan={(order) => void handleReorderPlan(order)}
              onOpenFxForTrack={(tid) => {
                setSelectedTrackId(tid);
                setTab('fxlab');
              }}
              onPickFiles={() => void handlePickFiles()}
              onPickFolder={() => void handlePickFolder()}
              onLoadDemo={() => void handleLoadDemo()}
              onOpenAutoMix={() => setAutoMixOpen(true)}
              onPlayFullMix={handlePlayFullMix}
              onPlayTransitionsPreview={handlePlayTransitionsPreview}
              onOpenDiagnostic={() => setDiagnosticUrl(lastRender?.diagnostic_url ?? null)}
            />
          )}

          {tab === 'transitions' && (
            <TransitionEditor
              plan={plan}
              selectedIndex={selectedTransitionIdx}
              onSelectIndex={setSelectedTransitionIdx}
              onUpdateTransition={handleUpdateTransition}
              onOptimize={handleOptimizeTransition}
              onAudition={handleAuditionTransition}
              playingUrl={player.meta?.url ?? null}
              playheadSec={player.currentTime}
            />
          )}

          {tab === 'camelot' && (
            <CamelotWheel
              tracks={tracks}
              plan={plan}
              onSelectTrack={(tid) => {
                setSelectedTrackId(tid);
                setTab('studio');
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
              isTraining={isTraining}
              trainProgress={activeJob?.progress ?? 0}
              trainMessage={activeJob?.message ?? ''}
              deviceDefault={health?.device ?? 'cpu'}
              onStartTrain={handleStartTrain}
              onSelectActiveModel={(p) => {
                setActiveModelPath(p);
                pushToast(p ? `Modelo neural ativado para AutoMix AI` : 'Modo Zero-Shot DDSP restaurado');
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

          {/* Floating Active Job Progress HUD */}
          {activeJob && (
            <div className="absolute bottom-4 right-4 w-[360px] studio-panel rounded-2xl p-3.5 border border-cyan-400/35 shadow-[0_14px_40px_rgba(0,0,0,0.75)] z-30">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <Loader2 className="w-4 h-4 text-cyan-300 animate-spin shrink-0" />
                  <span className="text-xs font-semibold text-white truncate">{activeJob.message}</span>
                </div>
                <span className="text-[11px] font-mono-studio text-cyan-300 shrink-0">
                  {Math.round(activeJob.progress * 100)}%
                </span>
              </div>
              <div className="mt-2 h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-violet-400 to-rose-400 transition-all duration-300"
                  style={{ width: `${Math.max(4, Math.round(activeJob.progress * 100))}%` }}
                />
              </div>
              {activeJob.logs.length > 0 && (
                <p className="mt-1.5 text-[10px] font-mono-studio text-slate-400 truncate">
                  {activeJob.logs[activeJob.logs.length - 1]}
                </p>
              )}
            </div>
          )}

          {/* Toast Stack */}
          {toasts.length > 0 && (
            <div className="absolute top-4 right-4 z-40 space-y-2 max-w-[380px]">
              {toasts.map((t) => (
                <div
                  key={t.id}
                  className={`flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl border text-xs shadow-xl backdrop-blur-xl ${
                    t.kind === 'err'
                      ? 'bg-rose-950/90 border-rose-400/40 text-rose-100'
                      : 'bg-[#0e1526]/95 border-emerald-400/35 text-slate-100'
                  }`}
                >
                  {t.kind === 'err' ? (
                    <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  )}
                  <span className="flex-1 leading-snug">{t.message}</span>
                  <button
                    onClick={() => setToasts((prev) => prev.filter((x) => x.id !== t.id))}
                    className="text-slate-400 hover:text-white cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </main>
      </div>

      {/* Bottom Persistent Transport & Real-Time FFT Dock */}
      <TransportDock
        player={player}
        masterLufs={lastRender?.lufs ?? plan?.master.target_lufs ?? null}
        masterPeak={lastRender?.true_peak_db ?? null}
      />

      {/* Modals */}
      <AutoMixModal
        open={autoMixOpen}
        trackCount={tracks.length}
        models={models}
        activeModelPath={activeModelPath}
        onClose={() => setAutoMixOpen(false)}
        onSubmit={(opts) => void handleCreateAutoPlan(opts)}
      />

      <RenderModal
        open={renderOpen}
        hasFfmpeg={health?.has_ffmpeg ?? false}
        lastRender={lastRender}
        onClose={() => setRenderOpen(false)}
        onRender={(opts) => void handleRenderMix(opts)}
        onPlayMaster={handlePlayFullMix}
      />

      <DiagnosticLightbox url={diagnosticUrl} onClose={() => setDiagnosticUrl(null)} />
    </div>
  );
}

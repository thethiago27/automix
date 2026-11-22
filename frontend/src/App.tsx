import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, AlertTriangle, Ban, CheckCircle2, Loader2, X } from 'lucide-react';
import { api, ApiError, getNativeBridge, isPlanConflict, pollJob } from './api/client';
import { djConsole } from './audio/djConsole';
import { audioEngine, type AudioSourceMeta, type PlayerState } from './audio/player';
import { CamelotWheel } from './components/CamelotWheel';
import type { CreateMixOptions } from './components/CreateMixPanel';
import { DjConsoleView } from './components/DjConsoleView';
import { ExportView } from './components/ExportView';
import { FxLabView } from './components/FxLabView';
import { LibraryView } from './components/LibraryView';
import { MixView } from './components/MixView';
import { DiagnosticLightbox } from './components/Modals';
import { ProjectsModal } from './components/ProjectsModal';
import { ReviewModal } from './components/ReviewModal';
import { TopBar } from './components/TopBar';
import { TrainerView } from './components/TrainerView';
import { TransportDock } from './components/TransportDock';
import { Button, IconButton } from './components/ui';
import { YamlEditorView } from './components/YamlEditorView';
import type {
  AbTestClip,
  AbTestData,
  AbVoteResult,
  HealthInfo,
  JobStatus,
  ListeningSummary,
  LlmReviewHealth,
  MixAuditData,
  MixPlanData,
  MixSelection,
  ModelInfo,
  PendingReviewData,
  ProjectSummary,
  ProjectUiState,
  RenderResultData,
  ReviewReportData,
  StudioSnapshot,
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

const VALID_TABS: StudioTab[] = ['library', 'mix', 'export', 'console', 'camelot', 'fxlab', 'trainer', 'yaml'];
/** Links antigos (?tab=studio, ?tab=transitions) continuam funcionando. */
const LEGACY_TABS: Record<string, StudioTab> = { studio: 'mix', transitions: 'mix' };

function tabFromUrl(): StudioTab | null {
  const q = new URLSearchParams(window.location.search).get('tab');
  if (!q) return null;
  if (VALID_TABS.includes(q as StudioTab)) return q as StudioTab;
  return LEGACY_TABS[q] ?? null;
}

function isValidTab(val: unknown): val is StudioTab {
  return typeof val === 'string' && VALID_TABS.includes(val as StudioTab);
}

function basenameOf(path: string): string {
  const parts = path.split(/[/\\]/);
  return parts[parts.length - 1] || path;
}

export default function App() {
  const initialUrlTab = useRef<StudioTab | null>(tabFromUrl());
  const [tab, setTabState] = useState<StudioTab | null>(initialUrlTab.current);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [studioRoot, setStudioRoot] = useState<string | null>(null);
  const [project, setProject] = useState<ProjectSummary | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [missingFiles, setMissingFiles] = useState<string[]>([]);

  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [plan, setPlan] = useState<MixPlanData | null>(null);
  const [lastRender, setLastRender] = useState<RenderResultData | null>(null);
  const [lastReview, setLastReview] = useState<ReviewReportData | null>(null);
  const [pendingReview, setPendingReview] = useState<PendingReviewData | null>(null);
  const [listening, setListening] = useState<ListeningSummary | null>(null);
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
  const [projectsOpen, setProjectsOpen] = useState(false);
  const [projectsStartCreating, setProjectsStartCreating] = useState(false);
  const [diagnosticUrl, setDiagnosticUrl] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const [player, setPlayer] = useState<PlayerState>(() => audioEngine.getState());
  const filePickerRef = useRef<HTMLInputElement>(null);
  const auditSupported = useRef(true);
  const hydratedProjectIdRef = useRef<string | null>(null);
  const lastPersistedUiRef = useRef<string>('');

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

  useEffect(() => {
    document.title = project ? `${project.name} — AutoMix Studio` : 'AutoMix Studio';
  }, [project]);

  const applySnapshot = useCallback(
    (snap: StudioSnapshot, opts?: { restoreUi?: boolean; useUrlTab?: boolean }) => {
      const restoreUi = opts?.restoreUi ?? false;
      const useUrlTab = opts?.useUrlTab ?? false;

      setStudioRoot(snap.studio_root ?? null);
      setProject(snap.project ?? null);
      setProjects(snap.projects ?? []);
      setMissingFiles(snap.missing_files ?? []);
      setTracks(snap.tracks);
      setPlan(snap.plan);
      setLastRender(snap.last_render);
      setLastReview(snap.last_review ?? null);
      setPendingReview(snap.pending_review ?? null);
      setListening(snap.listening_tests ?? null);
      setModels(snap.models);
      setActiveModelPath(snap.active_model_path ?? null);
      setTrainHistory(snap.train_history);
      setLastTrain(snap.last_train ?? null);
      if (snap.training_data) setTrainingData(snap.training_data);

      const ui = snap.ui_state ?? {};
      if (restoreUi) {
        const nextTrackId =
          ui.selected_track_id && snap.tracks.some((t) => t.track_id === ui.selected_track_id)
            ? ui.selected_track_id
            : snap.tracks[0]?.track_id ?? null;
        setSelectedTrackId(nextTrackId);

        let nextMixSel: MixSelection = { kind: 'transition', index: 0 };
        if (
          ui.mix_selection &&
          (ui.mix_selection.kind === 'track' || ui.mix_selection.kind === 'transition') &&
          typeof ui.mix_selection.index === 'number'
        ) {
          nextMixSel = ui.mix_selection;
        }
        setMixSelection(nextMixSel);

        const preferredTab: StudioTab =
          (useUrlTab && initialUrlTab.current) ||
          (isValidTab(ui.active_tab) ? ui.active_tab : null) ||
          (snap.plan ? 'mix' : 'library');
        setTabState(preferredTab);
        const url = new URL(window.location.href);
        url.searchParams.set('tab', preferredTab);
        window.history.replaceState(null, '', url);

        if (snap.project) {
          hydratedProjectIdRef.current = snap.project.id;
          lastPersistedUiRef.current = JSON.stringify({
            active_tab: preferredTab,
            selected_track_id: nextTrackId,
            mix_selection: nextMixSel,
          });
        }
      } else {
        setSelectedTrackId((prev) => {
          if (prev && snap.tracks.some((t) => t.track_id === prev)) return prev;
          return snap.tracks[0]?.track_id ?? null;
        });
        setTabState((cur) => cur ?? (snap.plan ? 'mix' : 'library'));
      }
    },
    []
  );

  const refreshState = useCallback(
    async (opts?: { restoreUi?: boolean; useUrlTab?: boolean }) => {
      try {
        const snap = await api.state();
        applySnapshot(snap, opts);
      } catch (err) {
        pushToast(err instanceof Error ? err.message : 'Falha ao sincronizar estado', 'err');
        setTabState((cur) => cur ?? 'library');
      }
    },
    [applySnapshot, pushToast]
  );

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await api.health());
    } catch {
      // ignora erro silencioso ao atualizar status
    }
  }, []);

  const handleLlmHealthChange = useCallback((next: LlmReviewHealth) => {
    setHealth((prev) => (prev ? { ...prev, llm_review: next } : prev));
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshState({ restoreUi: true, useUrlTab: true });
  }, [refreshHealth, refreshState]);

  // Salva automaticamente a aba e seleção no projeto ativo (debounced)
  const activeProjectId = project?.id ?? null;
  useEffect(() => {
    if (!activeProjectId || !tab || hydratedProjectIdRef.current !== activeProjectId) return;
    const payload: ProjectUiState = {
      active_tab: tab,
      selected_track_id: selectedTrackId,
      mix_selection: mixSelection,
    };
    const serialized = JSON.stringify(payload);
    if (serialized === lastPersistedUiRef.current) return;

    const timer = window.setTimeout(() => {
      lastPersistedUiRef.current = serialized;
      void api.updateProject(activeProjectId, { ui_state: payload }).catch(() => {});
    }, 600);
    return () => window.clearTimeout(timer);
  }, [activeProjectId, tab, selectedTrackId, mixSelection]);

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
        } else if (finalJob.status === 'cancelled') {
          pushToast(finalJob.message || 'Tarefa cancelada', 'ok');
        } else if ((finalJob.result as { conflict?: boolean } | null)?.conflict) {
          pushToast(finalJob.message || 'O mix mudou durante a revisão', 'err');
          onDone?.(finalJob);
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

  const cancelActiveJob = async () => {
    if (!activeJob) return;
    try {
      setActiveJob(await api.cancelJob(activeJob.id));
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível cancelar a tarefa', 'err');
    }
  };

  /** Erro numa mudança do plano. Em conflito de versão (412/409), recarrega o mix atual. */
  const handlePlanError = useCallback(
    (err: unknown, fallback: string) => {
      pushToast(err instanceof Error ? err.message : fallback, 'err');
      if (isPlanConflict(err)) void refreshState();
    },
    [pushToast, refreshState]
  );

  /* ---------------- Gestão de Projetos ---------------- */

  const resetForProjectSwitch = () => {
    audioEngine.pause();
    djConsole.pauseAll();
    setWaveformCache({});
    setAudit(null);
    setReviewOpen(false);
    setDiagnosticUrl(null);
  };

  const handleCreateProject = async (payload: {
    name: string;
    directory?: string | null;
    description?: string;
  }): Promise<boolean> => {
    try {
      const res = await api.createProject(payload);
      resetForProjectSwitch();
      applySnapshot(res, { restoreUi: true });
      pushToast(`Projeto criado: ${res.project.name}`);
      if (res.job_id) void trackJob(res.job_id);
      return true;
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível criar o projeto', 'err');
      return false;
    }
  };

  const handleOpenProject = async (projectId: string) => {
    if (projectId === project?.id) return;
    try {
      const res = await api.openProject(projectId);
      resetForProjectSwitch();
      applySnapshot(res, { restoreUi: true });
      pushToast(`Projeto aberto: ${res.project.name}`);
      if (res.job_id) void trackJob(res.job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível abrir o projeto', 'err');
    }
  };

  const handleOpenProjectFolder = async () => {
    const bridge = getNativeBridge();
    const picked = bridge
      ? await bridge.pick_project_folder()
      : window.prompt('Caminho completo da pasta do projeto:');
    if (!picked || !picked.trim()) return;
    try {
      const res = await api.openProjectPath(picked.trim());
      resetForProjectSwitch();
      applySnapshot(res, { restoreUi: true });
      setProjectsOpen(false);
      pushToast(`Projeto aberto: ${res.project.name}`);
      if (res.job_id) void trackJob(res.job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível abrir a pasta como projeto', 'err');
    }
  };

  const handleRenameProject = async (projectId: string, name: string, description?: string): Promise<boolean> => {
    try {
      const res = await api.updateProject(projectId, {
        name,
        ...(description !== undefined ? { description } : {}),
      });
      setProjects(res.projects);
      if (res.project.id === project?.id) setProject(res.project);
      pushToast(`Projeto renomeado para "${res.project.name}"`);
      return true;
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível renomear o projeto', 'err');
      return false;
    }
  };

  const handleDuplicateProject = async (projectId: string) => {
    try {
      const res = await api.duplicateProject(projectId, { switch: true });
      resetForProjectSwitch();
      applySnapshot(res, { restoreUi: true });
      pushToast(`Projeto duplicado: ${res.project.name}`);
      if (res.job_id) void trackJob(res.job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível duplicar o projeto', 'err');
    }
  };

  const handleDeleteProject = async (projectId: string, deleteFiles: boolean) => {
    const wasActive = projectId === project?.id;
    try {
      const res = await api.deleteProject(projectId, deleteFiles);
      if (wasActive) resetForProjectSwitch();
      applySnapshot(res, { restoreUi: wasActive });
      pushToast(deleteFiles ? 'Projeto e pasta apagados' : 'Projeto removido da lista');
      if (res.job_id) void trackJob(res.job_id);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível remover o projeto', 'err');
    }
  };

  const handleDismissMissingFiles = async () => {
    setMissingFiles([]);
    try {
      await api.dismissMissingFiles();
    } catch {
      // ignora erro silencioso
    }
  };

  const handleSelectActiveModel = (modelPath: string | null) => {
    setActiveModelPath(modelPath);
    if (project) {
      void api
        .updateProject(
          project.id,
          modelPath ? { active_model_path: modelPath } : { clear_active_model: true }
        )
        .then(() => refreshState())
        .catch(() => {});
    }
    pushToast(modelPath ? 'Modelo treinado ativado para este projeto' : 'Voltando ao modelo padrão');
  };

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
    djConsole.pauseAll();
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
      if (opts.auto_review && opts.save_review_api_key && opts.review_api_key) {
        void refreshHealth();
      }
      void trackJob(job_id, (doneJob) => {
        setMixSelection({ kind: 'transition', index: 0 });
        setTab('mix');
        if ((doneJob.result as { conflict?: boolean } | null)?.conflict) {
          setReviewOpen(true);
        }
      });
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Erro ao criar o mix', 'err');
    }
  };

  const handleReviewPlan = async (opts: {
    model_id: string | null;
    api_key: string | null;
    save_api_key?: boolean;
    max_turns: number;
    ddsp_steps: number;
    allow_reorder: boolean;
    allow_audio_audit: boolean;
    include_diagnostic_image: boolean;
    user_instructions: string | null;
  }) => {
    try {
      const { job_id } = await api.reviewPlan(opts);
      if (opts.save_api_key && opts.api_key) {
        void refreshHealth();
      }
      void trackJob(job_id, () => {
        setReviewOpen(true);
      });
    } catch (err) {
      handlePlanError(err, 'Erro ao iniciar a revisão com IA');
    }
  };

  const handleApplyPendingReview = async (overwrite: boolean) => {
    try {
      const res = await api.applyPendingReview(overwrite);
      setPlan(res.plan);
      setLastReview(res.review);
      setPendingReview(null);
      pushToast('Revisão da IA aplicada ao mix');
      await refreshState();
    } catch (err) {
      // 409: o mix mudou de novo; o estado recarregado mostra a lista nova de mudanças
      handlePlanError(err, 'Não foi possível aplicar a revisão');
    }
  };

  const handleDiscardPendingReview = async () => {
    try {
      await api.discardPendingReview();
      setPendingReview(null);
      pushToast('Revisão descartada; o mix continua como está');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível descartar a revisão', 'err');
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
      pushToast(`mix.yaml importado para o projeto`);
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
      handlePlanError(err, 'mix.yaml inválido');
    }
  };

  const handleUpdatePlanTrack = async (trackIndex: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updatePlanTrack(trackIndex, patch);
      setPlan(res.plan);
    } catch (err) {
      handlePlanError(err, 'Erro ao atualizar a música');
    }
  };

  const handleReorderPlan = async (order: string[]) => {
    try {
      const res = await api.reorderPlanTracks(order);
      setPlan(res.plan);
    } catch (err) {
      handlePlanError(err, 'Erro ao reordenar');
    }
  };

  const handleUpdateTransition = async (idx: number, patch: Record<string, unknown>) => {
    try {
      const res = await api.updateTransition(idx, patch);
      setPlan(res.plan);
    } catch (err) {
      handlePlanError(err, 'Erro ao atualizar a transição');
    }
  };

  const handleOptimizeTransition = async (idx: number, steps: number, style?: TransitionStyle) => {
    try {
      const res = await api.optimizeTransition(idx, steps, style);
      setPlan(res.plan);
      const imp = res.ddsp_metrics.improvement_pct ?? 0;
      pushToast(`Transição otimizada: ${imp >= 0 ? '+' : ''}${imp.toFixed(0)}% melhor que um crossfade simples`);
    } catch (err) {
      handlePlanError(err, 'Erro ao otimizar a transição');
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
      const res = await api.renderMix(opts);
      if (res.plan) setPlan(res.plan);
      void trackJob(res.job_id);
    } catch (err) {
      handlePlanError(err, 'Erro ao exportar o mix');
    }
  };

  const handleRunAbTest = (idx: number) =>
    new Promise<AbTestData | null>((resolve) => {
      api
        .startAbTest(idx)
        .then(({ job_id }) => trackJob(job_id, (job) => resolve((job.result as AbTestData | null) ?? null)))
        .then(() => resolve(null))
        .catch((err) => {
          pushToast(err instanceof Error ? err.message : 'Não foi possível preparar a comparação', 'err');
          resolve(null);
        });
    });

  const handlePlayAbClip = (slot: 'a' | 'b', clip: AbTestClip, idx: number) => {
    const tr = plan?.transitions[idx];
    playSource({
      id: `ab-${slot}-${clip.audio_url}`,
      title: `Versão ${slot.toUpperCase()}`,
      subtitle: tr ? `${tr.from_name} → ${tr.to_name} · comparação às cegas` : 'Comparação às cegas',
      url: clip.audio_url,
      badge: 'Às cegas',
      deckLabel: slot.toUpperCase(),
      accent: 'violet',
      highlightStart: clip.transition_start_sec,
      highlightEnd: clip.transition_end_sec,
    });
  };

  const handleVoteAbTest = async (testId: string, choice: 'a' | 'b' | 'same'): Promise<AbVoteResult | null> => {
    try {
      const res = await api.voteAbTest(testId, choice);
      setListening(res.listening_tests);
      return res;
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Não foi possível registrar o voto', 'err');
      return null;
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
    include_flag_forced: boolean;
  }) => {
    try {
      setTrainHistory([]);
      const { job_id } = await api.startTraining(payload);
      void trackJob(job_id, (doneJob) => {
        const res = doneJob.result as { checkpoint_path?: string } | null;
        if (res?.checkpoint_path) {
          setActiveModelPath(res.checkpoint_path);
          if (project) {
            void api.updateProject(project.id, { active_model_path: res.checkpoint_path }).catch(() => {});
          }
        }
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

  const ensureWaveform = useCallback(
    async (trackId: string): Promise<TrackWaveformData | null> => {
      if (waveformCache[trackId]) return waveformCache[trackId];
      try {
        const wf = await api.trackWaveform(trackId);
        setWaveformCache((prev) => ({ ...prev, [trackId]: wf }));
        return wf;
      } catch {
        return null;
      }
    },
    [waveformCache]
  );

  const openConsoleWithTrack = (trackId: string) => {
    const trk = tracks.find((t) => t.track_id === trackId);
    if (!trk) return;
    const planEntry = plan?.tracks.find((e) => e.track_id === trackId);
    const startSec = planEntry?.cue_in_sec ?? 0;
    const wf = waveformCache[trackId] ?? null;
    void djConsole.loadTrack('A', trk, wf, { startSec, cueSec: startSec });
    if (!wf) {
      void ensureWaveform(trackId).then((loaded) => {
        if (loaded) djConsole.updateDeckWaveform('A', trackId, loaded);
      });
    }
    setTab('console');
  };

  const openConsoleWithTransition = (idx: number) => {
    const tr = plan?.transitions[idx];
    if (!tr || !plan) {
      setTab('console');
      return;
    }
    const entryA = plan.tracks.find((e) => e.id === tr.from_id);
    const entryB = plan.tracks.find((e) => e.id === tr.to_id);
    const trackA = entryA?.track_id ? tracks.find((t) => t.track_id === entryA.track_id) : undefined;
    const trackB = entryB?.track_id ? tracks.find((t) => t.track_id === entryB.track_id) : undefined;
    if (trackA && trackB) {
      const preRollSec = Math.max(6, (tr.beats + 8) * (60 / Math.max(60, trackA.bpm)));
      const startA = Math.max(0, (entryA?.cue_out_sec ?? trackA.duration * 0.75) - preRollSec);
      const startB = Math.max(0, entryB?.cue_in_sec ?? 0);
      djConsole.pauseAll();
      djConsole.setCrossfader(-1);
      djConsole.setMasterDeck('A');
      const wfA = waveformCache[trackA.track_id] ?? null;
      const wfB = waveformCache[trackB.track_id] ?? null;
      void Promise.all([
        djConsole.loadTrack('A', trackA, wfA, { startSec: startA, cueSec: startA }),
        djConsole.loadTrack('B', trackB, wfB, { startSec: startB, cueSec: startB }),
      ]).then(() => djConsole.syncDeckToOther('B'));
      if (!wfA) {
        void ensureWaveform(trackA.track_id).then((w) => w && djConsole.updateDeckWaveform('A', trackA.track_id, w));
      }
      if (!wfB) {
        void ensureWaveform(trackB.track_id).then((w) => w && djConsole.updateDeckWaveform('B', trackB.track_id, w));
      }
    }
    setTab('console');
  };

  const selectedTrack = tracks.find((t) => t.track_id === selectedTrackId) ?? tracks[0] ?? null;
  const selectedWaveform = selectedTrack ? waveformCache[selectedTrack.track_id] ?? null : null;
  const isBusy = activeJob !== null && (activeJob.status === 'queued' || activeJob.status === 'running');
  const isTraining = isBusy && activeJob?.kind === 'train';
  const isRendering = isBusy && activeJob?.kind === 'render';
  const playingUrl = player.meta?.url ?? null;
  const currentTab: StudioTab = tab ?? 'library';
  const otherProjectsCount = projects.filter((p) => p.id !== project?.id && p.exists).length;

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
        isBusy={isBusy}
        project={project}
        projects={projects}
        onOpenProject={(pid) => void handleOpenProject(pid)}
        onNewProject={() => {
          setProjectsStartCreating(true);
          setProjectsOpen(true);
        }}
        onOpenProjectFolder={() => void handleOpenProjectFolder()}
        onManageProjects={() => {
          setProjectsStartCreating(false);
          setProjectsOpen(true);
        }}
        onRenameActiveProject={(name) => (project ? handleRenameProject(project.id, name) : Promise.resolve(false))}
        onLoadYaml={() => void handleLoadYaml()}
        onSaveYaml={() => void handleSaveYaml()}
      />

      {missingFiles.length > 0 && (
        <div
          role="alert"
          className="shrink-0 px-4 py-2 bg-warn/10 border-b border-warn/30 flex items-center justify-between gap-3 text-xs text-warn"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden />
            <span className="truncate">
              {missingFiles.length === 1
                ? `1 arquivo deste projeto não foi encontrado no disco: ${basenameOf(missingFiles[0])}`
                : `${missingFiles.length} arquivos deste projeto não foram encontrados no disco: ${missingFiles
                    .slice(0, 3)
                    .map(basenameOf)
                    .join(', ')}${missingFiles.length > 3 ? '…' : ''}`}
            </span>
          </div>
          <IconButton label="Fechar aviso" onClick={() => void handleDismissMissingFiles()} className="w-6 h-6 text-warn hover:text-fg">
            <X className="w-3.5 h-3.5" />
          </IconButton>
        </div>
      )}

      <main className="flex-1 min-h-0 relative overflow-hidden">
        {tab === null ? null : (
          <>
            {tab === 'library' && (
              <LibraryView
                projectName={project?.name}
                otherProjectsCount={otherProjectsCount}
                tracks={tracks}
                plan={plan}
                playingUrl={playingUrl}
                isPlaying={player.playing}
                isBusy={isBusy}
                models={models}
                activeModelPath={activeModelPath}
                llmHealth={health?.llm_review}
                onLlmHealthChange={handleLlmHealthChange}
                onPlayTrack={(t) => handlePlayTrack(t)}
                onDeleteTrack={(tid) => void handleDeleteTrack(tid)}
                onPickFiles={() => void handlePickFiles()}
                onPickFolder={() => void handlePickFolder()}
                onUploadFiles={(files) => void handleUploadFiles(files)}
                onLoadDemo={() => void handleLoadDemo()}
                onCreateMix={(opts) => void handleCreateMix(opts)}
                onGoToMix={() => setTab('mix')}
                onOpenProjects={() => {
                  setProjectsStartCreating(false);
                  setProjectsOpen(true);
                }}
              />
            )}

            {tab === 'mix' && (
              <MixView
                plan={plan}
                tracks={tracks}
                audit={audit}
                lastReview={lastReview}
                pendingReview={pendingReview}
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
                onOpenConsoleWithTransition={openConsoleWithTransition}
                onOpenConsoleWithTrack={openConsoleWithTrack}
                onOpenReview={() => setReviewOpen(true)}
                onGoToExport={() => setTab('export')}
                onGoToLibrary={() => setTab('library')}
                abTest={{
                  hasModel: Boolean(activeModelPath),
                  isBusy,
                  onRun: handleRunAbTest,
                  onPlay: handlePlayAbClip,
                  onVote: handleVoteAbTest,
                }}
              />
            )}

            {tab === 'console' && (
              <DjConsoleView
                tracks={tracks}
                plan={plan}
                waveformCache={waveformCache}
                onEnsureWaveform={ensureWaveform}
                onUpdatePlanTrack={handleUpdatePlanTrack}
                onToast={pushToast}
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
                onPlanConflict={() => void refreshState()}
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
                listening={listening}
                isTraining={isTraining}
                trainProgress={activeJob?.progress ?? 0}
                trainMessage={activeJob?.message ?? ''}
                deviceDefault={health?.device ?? 'cpu'}
                onStartTrain={handleStartTrain}
                onSelectActiveModel={handleSelectActiveModel}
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
                ) : activeJob.status === 'cancelled' ? (
                  <Ban className="w-4 h-4 text-muted shrink-0" aria-hidden />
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
            {(activeJob.status === 'queued' || activeJob.status === 'running') && (
              <div className="mt-2.5 flex justify-end">
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={activeJob.cancel_requested}
                  onClick={() => void cancelActiveJob()}
                  icon={<Ban className="w-3.5 h-3.5" />}
                >
                  {activeJob.cancel_requested ? 'Cancelando…' : 'Cancelar'}
                </Button>
              </div>
            )}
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

      <ProjectsModal
        open={projectsOpen}
        startCreating={projectsStartCreating}
        studioRoot={studioRoot}
        projects={projects}
        isBusy={isBusy}
        onClose={() => setProjectsOpen(false)}
        onCreateProject={handleCreateProject}
        onOpenProject={handleOpenProject}
        onOpenProjectFolder={handleOpenProjectFolder}
        onRenameProject={handleRenameProject}
        onDuplicateProject={handleDuplicateProject}
        onDeleteProject={handleDeleteProject}
      />

      <ReviewModal
        open={reviewOpen}
        isBusy={isBusy}
        llmHealth={health?.llm_review}
        lastReview={lastReview}
        pendingReview={pendingReview}
        onLlmHealthChange={handleLlmHealthChange}
        onApplyPending={handleApplyPendingReview}
        onDiscardPending={handleDiscardPendingReview}
        onClose={() => setReviewOpen(false)}
        onRunReview={(opts) => void handleReviewPlan(opts)}
      />

      <DiagnosticLightbox url={diagnosticUrl} onClose={() => setDiagnosticUrl(null)} />
    </div>
  );
}

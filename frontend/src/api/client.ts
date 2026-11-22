import type {
  AbVoteResult,
  AutomationCurves,
  CamelotMatrixData,
  CreativityLevel,
  EffectKind,
  EnergyArc,
  FxPreviewData,
  HealthInfo,
  JobStatus,
  LlmReviewHealth,
  MixAuditData,
  MixMode,
  MixPlanData,
  PendingReviewData,
  ProjectSnapshotResponse,
  ProjectSummary,
  ProjectUiState,
  RampCurve,
  SavedReviewDetail,
  SavedReviewSummary,
  StemMode,
  StudioSnapshot,
  TrackWaveformData,
  ReviewReportData,
  TransitionAudition,
  TransitionStyle,
} from '../types/studio';

interface NativeBridgeApi {
  is_native(): Promise<boolean>;
  pick_audio_files(): Promise<string[]>;
  pick_audio_folder(): Promise<string[]>;
  pick_project_folder(): Promise<string | null>;
  pick_mixplan(): Promise<string | null>;
  save_mixplan_dialog(defaultName?: string): Promise<string | null>;
  save_audio_dialog(defaultName?: string): Promise<string | null>;
  pick_model_file(): Promise<string | null>;
  reveal_in_finder(path: string): Promise<boolean>;
}

declare global {
  interface Window {
    pywebview?: {
      api?: NativeBridgeApi;
    };
  }
}

export function getNativeBridge(): NativeBridgeApi | null {
  return window.pywebview?.api ?? null;
}

export class ApiError extends Error {
  status: number;
  /** Corpo estruturado do erro (ex.: 409 com `user_changes`), quando o servidor manda um. */
  data: Record<string, unknown> | null;
  constructor(message: string, status: number, data: Record<string, unknown> | null = null) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

/** 412: o mix mudou desde que a tela foi carregada. 409: mudou enquanto a mudança era calculada. */
export function isPlanConflict(err: unknown): err is ApiError {
  return err instanceof ApiError && (err.status === 412 || err.status === 409);
}

// ETag da última versão do plano que esta tela recebeu. Vai em `If-Match` nas mudanças do plano: se outra
// coisa (ex.: a revisão da IA) trocou o plano no meio, o servidor recusa com 412 em vez de sobrescrever.
let planEtag: string | null = null;

function rememberPlan(data: unknown) {
  if (!data || typeof data !== 'object' || !('plan' in data)) return;
  const plan = (data as { plan: MixPlanData | null }).plan;
  if (plan === null) planEtag = null;
  else if (plan && typeof plan.etag === 'string') planEtag = plan.etag;
}

async function request<T>(url: string, init?: RequestInit & { ifMatch?: boolean }): Promise<T> {
  const { ifMatch, ...rest } = init ?? {};
  const res = await fetch(url, {
    ...rest,
    headers: {
      ...(rest.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(ifMatch && planEtag ? { 'If-Match': planEtag } : {}),
      ...(rest.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `Erro HTTP ${res.status}`;
    let data: Record<string, unknown> | null = null;
    try {
      const err = await res.json();
      if (typeof err?.detail === 'string') detail = err.detail;
      else if (err?.detail && typeof err.detail === 'object') {
        data = err.detail as Record<string, unknown>;
        detail = typeof data.message === 'string' ? data.message : JSON.stringify(err.detail);
      }
    } catch {
      // ignore json parse error
    }
    throw new ApiError(detail, res.status, data);
  }
  const body = (await res.json()) as T;
  rememberPlan(body);
  return body;
}

export const api = {
  health: () => request<HealthInfo>('/api/health'),
  state: () => request<StudioSnapshot>('/api/state'),
  job: (id: string) => request<JobStatus>(`/api/jobs/${id}`),
  cancelJob: (id: string) => request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),

  listProjects: () =>
    request<{ studio_root: string; active_project_id: string; projects: ProjectSummary[] }>('/api/projects'),

  createProject: (payload: { name: string; directory?: string | null; description?: string }) =>
    request<ProjectSnapshotResponse>('/api/projects', {
      method: 'POST',
      body: JSON.stringify({
        name: payload.name,
        directory: payload.directory ?? null,
        description: payload.description ?? '',
      }),
    }),

  openProject: (projectId: string) =>
    request<ProjectSnapshotResponse>(`/api/projects/${encodeURIComponent(projectId)}/open`, {
      method: 'POST',
    }),

  openProjectPath: (path: string, name?: string | null) =>
    request<ProjectSnapshotResponse>('/api/projects/open-path', {
      method: 'POST',
      body: JSON.stringify({ path, name: name ?? null }),
    }),

  updateProject: (
    projectId: string,
    payload: {
      name?: string;
      description?: string;
      active_model_path?: string | null;
      clear_active_model?: boolean;
      ui_state?: ProjectUiState;
    }
  ) =>
    request<{ project: ProjectSummary; projects: ProjectSummary[] }>(
      `/api/projects/${encodeURIComponent(projectId)}`,
      {
        method: 'PATCH',
        body: JSON.stringify(payload),
      }
    ),

  duplicateProject: (projectId: string, payload?: { name?: string | null; switch?: boolean }) =>
    request<ProjectSnapshotResponse>(`/api/projects/${encodeURIComponent(projectId)}/duplicate`, {
      method: 'POST',
      body: JSON.stringify({ name: payload?.name ?? null, switch: payload?.switch ?? true }),
    }),

  deleteProject: (projectId: string, deleteFiles = false) =>
    request<ProjectSnapshotResponse>(
      `/api/projects/${encodeURIComponent(projectId)}?delete_files=${deleteFiles ? 'true' : 'false'}`,
      { method: 'DELETE' }
    ),

  dismissMissingFiles: () =>
    request<{ missing_files: string[] }>('/api/projects/active/dismiss-missing', { method: 'POST' }),

  importPaths: (paths: string[], opts?: { reanalyze?: boolean; use_stems?: boolean; no_neural?: boolean }) =>
    request<{ job_id: string; count: number }>('/api/tracks/import', {
      method: 'POST',
      body: JSON.stringify({
        paths,
        reanalyze: opts?.reanalyze ?? false,
        use_stems: opts?.use_stems ?? false,
        no_neural: opts?.no_neural ?? true,
      }),
    }),

  uploadFiles: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    return request<{ job_id: string; count: number }>('/api/tracks/upload', {
      method: 'POST',
      body: fd,
    });
  },

  loadDemoPack: () =>
    request<{ job_id: string }>('/api/tracks/demo', { method: 'POST' }),

  deleteTrack: (trackId: string) =>
    request<{ removed: string }>(`/api/tracks/${encodeURIComponent(trackId)}`, { method: 'DELETE' }),

  trackWaveform: (trackId: string) =>
    request<TrackWaveformData>(`/api/tracks/${encodeURIComponent(trackId)}/waveform`),

  createAutoPlan: (payload: {
    track_ids?: string[];
    energy_arc: EnergyArc;
    mix_mode?: MixMode;
    creativity?: CreativityLevel;
    target_lufs: number;
    true_peak_db?: number;
    transition_beats?: number | null;
    allow_pitch_shift: boolean;
    use_stems: boolean;
    add_track_fx: boolean;
    allow_loops?: boolean;
    allow_cuts?: boolean;
    ddsp_steps: number;
    model_path?: string | null;
    auto_review?: boolean;
    review_model?: string | null;
    review_api_key?: string | null;
    save_review_api_key?: boolean;
    review_instructions?: string | null;
    review_allow_reorder?: boolean;
    review_audio_audit?: boolean;
  }) =>
    request<{ job_id: string }>('/api/plan/auto', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  auditPlan: () => request<MixAuditData>('/api/plan/audit'),

  reviewPlan: (payload: {
    model_id?: string | null;
    api_key?: string | null;
    save_api_key?: boolean;
    max_turns?: number;
    ddsp_steps?: number;
    allow_reorder?: boolean;
    allow_audio_audit?: boolean;
    include_diagnostic_image?: boolean;
    user_instructions?: string | null;
  }) =>
    request<{ job_id: string }>('/api/plan/review', {
      method: 'POST',
      ifMatch: true,
      body: JSON.stringify(payload),
    }),

  saveAiGatewayKey: (apiKey: string) =>
    request<{ llm_review: LlmReviewHealth }>('/api/settings/ai-gateway-key', {
      method: 'PUT',
      body: JSON.stringify({ api_key: apiKey }),
    }),

  deleteAiGatewayKey: () =>
    request<{ llm_review: LlmReviewHealth }>('/api/settings/ai-gateway-key', {
      method: 'DELETE',
    }),

  listReviews: () =>
    request<{ reviews_dir: string; reviews: SavedReviewSummary[] }>('/api/reviews'),

  getReview: (reviewId: string) =>
    request<SavedReviewDetail>(`/api/reviews/${encodeURIComponent(reviewId)}`),

  deleteReview: (reviewId: string) =>
    request<{ deleted: string }>(`/api/reviews/${encodeURIComponent(reviewId)}`, {
      method: 'DELETE',
    }),

  loadPlan: (path: string) =>
    request<{ plan: MixPlanData; job_id: string | null }>('/api/plan/load', {
      method: 'POST',
      body: JSON.stringify({ path }),
    }),

  savePlan: (path?: string | null) =>
    request<{ saved_path: string; yaml: string }>('/api/plan/save', {
      method: 'POST',
      body: JSON.stringify({ path: path ?? null }),
    }),

  updateYaml: (yamlText: string) =>
    request<{ plan: MixPlanData }>('/api/plan/yaml', {
      method: 'PUT',
      ifMatch: true,
      body: JSON.stringify({ yaml_text: yamlText }),
    }),

  updatePlanTrack: (
    trackIndex: number,
    patch: {
      cue_in?: number;
      cue_out?: number;
      pitch_shift_semitones?: number;
      gain_db?: number;
      fx?: unknown[];
      loops?: unknown[];
      cuts?: unknown[];
    }
  ) =>
    request<{ plan: MixPlanData }>(`/api/plan/tracks/${trackIndex}`, {
      method: 'PUT',
      ifMatch: true,
      body: JSON.stringify(patch),
    }),

  reorderPlanTracks: (order: string[]) =>
    request<{ plan: MixPlanData }>('/api/plan/reorder', {
      method: 'POST',
      ifMatch: true,
      body: JSON.stringify({ order }),
    }),

  updateTransition: (
    idx: number,
    patch: {
      style?: TransitionStyle;
      beats?: number;
      tempo_ramp?: RampCurve;
      use_stems?: boolean;
      stem_mode?: StemMode;
      fx_out?: unknown;
      fx_in?: unknown;
      loop_a?: unknown;
      loop_b?: unknown;
      clear_fx_out?: boolean;
      clear_fx_in?: boolean;
      clear_loop_a?: boolean;
      clear_loop_b?: boolean;
      curves?: AutomationCurves;
      template?: 'equal_power' | 'bass_swap';
    }
  ) =>
    request<{ plan: MixPlanData }>(`/api/plan/transitions/${idx}`, {
      method: 'PUT',
      ifMatch: true,
      body: JSON.stringify(patch),
    }),

  optimizeTransition: (idx: number, steps = 120, style?: TransitionStyle) =>
    request<{ plan: MixPlanData; ddsp_metrics: Record<string, number> }>(
      `/api/plan/transitions/${idx}/optimize`,
      {
        method: 'POST',
        ifMatch: true,
        body: JSON.stringify({ steps, style: style ?? null }),
      }
    ),

  applyPendingReview: (overwrite = false) =>
    request<{ plan: MixPlanData; review: ReviewReportData; pending_review: null }>('/api/plan/review/pending/apply', {
      method: 'POST',
      ifMatch: true,
      body: JSON.stringify({ overwrite }),
    }),

  discardPendingReview: () =>
    request<{ pending_review: PendingReviewData | null }>('/api/plan/review/pending/discard', { method: 'POST' }),

  startAbTest: (idx: number) =>
    request<{ job_id: string }>(`/api/plan/transitions/${idx}/ab-test`, { method: 'POST' }),

  voteAbTest: (testId: string, choice: 'a' | 'b' | 'same') =>
    request<AbVoteResult>(`/api/ab-tests/${encodeURIComponent(testId)}/vote`, {
      method: 'POST',
      body: JSON.stringify({ choice }),
    }),

  auditionTransition: (idx: number) =>
    request<TransitionAudition>(`/api/plan/transitions/${idx}/audition`, {
      method: 'POST',
    }),

  renderMix: (payload: {
    output_path?: string | null;
    format: string;
    include_preview: boolean;
    target_lufs?: number;
    true_peak_db?: number;
  }) =>
    request<{ job_id: string; plan?: MixPlanData }>('/api/render', {
      method: 'POST',
      ifMatch: true,
      body: JSON.stringify(payload),
    }),

  fxPreview: (payload: {
    track_id: string;
    kind: EffectKind;
    at_beat: number;
    duration_beats: number;
    params: Record<string, unknown>;
    margin_beats?: number;
  }) =>
    request<FxPreviewData>('/api/fx/preview', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  fxApplyToPlan: (payload: {
    track_id: string;
    kind: EffectKind;
    at_beat: number;
    duration_beats: number;
    params: Record<string, unknown>;
  }) =>
    request<{ plan: MixPlanData }>('/api/fx/apply-to-plan', {
      method: 'POST',
      ifMatch: true,
      body: JSON.stringify(payload),
    }),

  fxExport: (payload: {
    track_id: string;
    kind: EffectKind;
    at_beat: number;
    duration_beats: number;
    params: Record<string, unknown>;
    output_path?: string | null;
    lufs?: number;
  }) =>
    request<{ exported_path: string }>('/api/fx/export', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  camelotMatrix: () => request<CamelotMatrixData>('/api/camelot/matrix'),

  startTraining: (payload: {
    track_ids?: string[];
    output_name: string;
    epochs: number;
    n_pairs: number;
    batch_size: number;
    lr: number;
    device: string;
    use_reviewed?: boolean;
    include_flag_forced?: boolean;
  }) =>
    request<{ job_id: string }>('/api/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

/** Acompanha a tarefa até um estado final: concluída, com erro ou cancelada. */
export async function pollJob(
  jobId: string,
  onUpdate: (job: JobStatus) => void,
  intervalMs = 280
): Promise<JobStatus> {
  for (;;) {
    const job = await api.job(jobId);
    onUpdate(job);
    if (job.status === 'done' || job.status === 'error' || job.status === 'cancelled') {
      return job;
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

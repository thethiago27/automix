/** Etapas do fluxo principal: Músicas → Mix → Exportar. */
export type StudioStep = 'library' | 'mix' | 'export';
/** Ferramentas secundárias, acessadas pela barra superior. */
export type StudioTool = 'console' | 'camelot' | 'fxlab' | 'trainer' | 'yaml';
export type StudioTab = StudioStep | StudioTool;

/** O que está aberto no painel de detalhes da etapa Mix. */
export type MixSelection = { kind: 'track'; index: number } | { kind: 'transition'; index: number };

export type EnergyArc =
  | 'warmup_peak_cooldown'
  | 'ascending'
  | 'club_peak'
  | 'chill'
  | 'keep_order';

export type MixMode = 'full' | 'club' | 'quick_mix' | 'festival';
export type CreativityLevel = 'subtle' | 'club' | 'festival';
export type LoopMode = 'repeat' | 'ramp_hpf' | 'ramp_lpf' | 'roll_halving' | 'echo_fade';
export type LoopRole = 'solo_hook' | 'buildup_roll' | 'loop_out' | 'loop_in';

export type TransitionStyle =
  | 'bass_swap'
  | 'eq_blend'
  | 'filter_sweep'
  | 'echo_out'
  | 'stem_vocal_bridge'
  | 'drop_swap'
  | 'vinyl_brake_cut'
  | 'loop_out_blend'
  | 'backspin_cut'
  | 'riser_drop_swap';

export type EffectKind =
  | 'filter_sweep'
  | 'echo_out'
  | 'reverb_wash'
  | 'beat_repeat'
  | 'vinyl_brake'
  | 'flanger'
  | 'eq_kill'
  | 'backspin'
  | 'trans_gate'
  | 'phaser'
  | 'noise_riser'
  | 'spiral_echo'
  | 'bitcrush'
  | 'slip_roll'
  | 'sub_drop';

export type RampCurve = 'constant' | 'linear' | 's_curve';
export type StemMode = 'none' | 'vocal_duck_a' | 'vocal_bridge_a' | 'drum_swap';

export interface SectionInfo {
  start_beat: number;
  end_beat: number;
  label: 'intro' | 'verse' | 'buildup' | 'drop' | 'breakdown' | 'outro';
  energy: number;
}

export interface LoopCandidate {
  start_beat: number;
  length_beats: number;
  kind: 'instrumental_groove' | 'vocal_hook' | 'buildup_groove';
  score: number;
  vocal_mean: number;
  energy: number;
}

export interface HighlightSegment {
  start_beat: number;
  end_beat: number;
  label: string;
  score: number;
  energy: number;
}

export interface LoopSpec {
  at_beat: number;
  length_beats: number;
  repeats: number;
  mode: LoopMode;
  role: LoopRole;
  params?: Record<string, unknown>;
}

export interface BeatCut {
  start_beat: number;
  end_beat: number;
  reason?: string;
}

export interface EffectSpec {
  kind: EffectKind;
  at_beat: number;
  duration_beats: number;
  params?: Record<string, unknown>;
}

export interface TrackSummary {
  track_id: string;
  name: string;
  filename: string;
  path: string;
  bpm: number;
  duration: number;
  key: string;
  key_name: string;
  key_short: string;
  key_confidence: number;
  lufs: number;
  true_peak_db: number;
  mean_energy: number;
  vocal_density: number;
  beats_count: number;
  downbeats_count: number;
  drop: number | null;
  sections: SectionInfo[];
  cue_in_candidates: number[];
  cue_out_candidates: number[];
  loop_candidates?: LoopCandidate[];
  highlights?: HighlightSegment[];
  risers: [number, number][];
  hits: number[];
  has_waveform: boolean;
}

export interface RgbWaveform {
  amp: number[];
  low: number[];
  mid: number[];
  high: number[];
}

export interface TrackWaveformData {
  track_id: string;
  name: string;
  duration: number;
  bpm: number;
  key: string;
  key_name: string;
  lufs: number;
  audio_url: string;
  waveform: RgbWaveform;
  beats: number[];
  downbeats: number[];
  drop: number | null;
  hits: number[];
  risers: [number, number][];
  sections: SectionInfo[];
  cue_in_candidates: number[];
  cue_out_candidates: number[];
  loop_candidates?: LoopCandidate[];
  highlights?: HighlightSegment[];
  spectral: {
    energy: number[];
    vocal: number[];
    percussive: number[];
    low_db: number[];
    mid_db: number[];
    high_db: number[];
  };
}

export interface AutomationCurves {
  u: number[];
  gain_a: number[];
  gain_b: number[];
  eq_a_low: number[];
  eq_a_mid: number[];
  eq_a_high: number[];
  eq_b_low: number[];
  eq_b_mid: number[];
  eq_b_high: number[];
  filter_a_knob: number[];
  filter_b_knob: number[];
  fx_a_wet: number[];
  fx_b_wet: number[];
}

export interface TransitionAudition {
  audio_url: string;
  total_duration_sec: number;
  transition_start_sec: number;
  transition_end_sec: number;
  transition_duration_sec: number;
  kick_shift_samples: number;
  kick_shift_ms: number;
  kick_confidence: number;
  mel_spectrogram: number[][];
}

export interface PlanTrackEntry {
  index: number;
  id: string;
  track_id: string | null;
  name: string;
  filename: string;
  file: string;
  resolved_path: string;
  audio_url: string;
  bpm: number;
  key: string;
  lufs: number;
  cue_in: number;
  cue_out: number;
  cue_in_sec: number;
  cue_out_sec: number;
  duration_sec: number;
  playable_sec: number;
  total_beats: number;
  pitch_shift_semitones: number;
  gain_db: number;
  fx: EffectSpec[];
  loops: LoopSpec[];
  cuts: BeatCut[];
  sections: SectionInfo[];
  loop_candidates?: LoopCandidate[];
  highlights?: HighlightSegment[];
  drop: number | null;
  mean_energy: number;
}

export interface PlanTransition {
  index: number;
  from_id: string;
  to_id: string;
  from_name: string;
  to_name: string;
  from_track_id: string | null;
  to_track_id: string | null;
  bpm_a: number;
  bpm_b: number;
  key_a: string;
  key_b: string;
  style: TransitionStyle;
  beats: number;
  duration_sec: number;
  tempo_ramp: RampCurve;
  use_stems: boolean;
  stem_mode: StemMode;
  fx_out: EffectSpec | null;
  fx_in: EffectSpec | null;
  loop_a: LoopSpec | null;
  loop_b: LoopSpec | null;
  curves: AutomationCurves;
  metrics: Record<string, number>;
  camelot_relation: string;
  camelot_score: number;
  audition: TransitionAudition | null;
}

export interface MixPlanData {
  /** Versão do plano no servidor; sobe a cada mudança. */
  version: number;
  /** Validador forte enviado em `If-Match` nas mudanças (412 quando ficou velho). */
  etag: string;
  plan_path: string | null;
  master: {
    sample_rate: number;
    target_lufs: number;
    true_peak_db: number;
    energy_arc: EnergyArc;
    mix_mode?: MixMode;
    creativity?: CreativityLevel;
    crossover_low_hz: number;
    crossover_high_hz: number;
  };
  tracks: PlanTrackEntry[];
  transitions: PlanTransition[];
  notes: string[];
  estimated_duration_sec: number;
  yaml: string;
}

export interface RenderResultData {
  audio_url: string;
  preview_url: string | null;
  diagnostic_url: string | null;
  exported_path: string;
  duration_seconds: number;
  lufs: number;
  true_peak_db: number;
  sr: number;
  transition_spans_sec: [number, number][];
  waveform: RgbWaveform;
}

export interface FxPreviewData {
  track_id: string;
  track_name: string;
  kind: EffectKind;
  at_beat: number;
  duration_beats: number;
  params: Record<string, unknown>;
  wet_url: string;
  dry_url: string;
  window_start_beat: number;
  window_end_beat: number;
  fx_start_sec: number;
  fx_end_sec: number;
  duration_sec: number;
  mel_spectrogram: number[][];
}

export interface ModelInfo {
  name: string;
  path: string;
  size_kb: number;
  modified: number;
}

export interface TrainEpochPoint {
  epoch: number;
  loss: number;
  accuracy: number;
}

/** Transições aprovadas nas revisões por IA, guardadas como exemplos de treino. */
export interface TrainingDataSummary {
  reviewed_transitions: number;
  style_changed: number;
  /** Trocas de estilo em que a IA aplicou a regra do prompt para uma bandeira da auditoria. */
  flag_forced?: number;
  /** Trocas de estilo sem bandeira que mandasse aquele estilo. */
  free_changes?: number;
  /** Trocas de revisões antigas, gravadas antes do registro das bandeiras. */
  unknown_origin?: number;
}

/** Placar dos testes de escuta às cegas regra fixa × modelo. */
export interface ListeningScore {
  total: number;
  net_wins: number;
  rule_wins: number;
  ties: number;
}

export interface ListeningSummary {
  all: ListeningScore;
  model_path: string | null;
  model: ListeningScore | null;
}

export interface AbTestClip {
  audio_url: string;
  total_duration_sec: number;
  transition_start_sec: number;
  transition_end_sec: number;
}

/** Resultado da tarefa `ab_test`: duas versões às cegas, ou o aviso de que regra e modelo concordam. */
export type AbTestData =
  | { same_style: true; style: TransitionStyle; style_title: string }
  | {
      same_style: false;
      test_id: string;
      transition_index: number;
      from_name: string;
      to_name: string;
      a: AbTestClip;
      b: AbTestClip;
    };

export interface AbVoteResult {
  winner: 'rule' | 'net' | 'tie';
  a_is: 'rule' | 'net';
  b_is: 'rule' | 'net';
  rule_style: TransitionStyle;
  net_style: TransitionStyle;
  rule_style_title: string;
  net_style_title: string;
  listening_tests: ListeningSummary;
}

/** Revisão por IA que terminou com o mix já mudado pelo usuário: guardada sem sobrescrever nada. */
export interface PendingReviewData {
  review: ReviewReportData;
  created_at: number | null;
  /** O que o usuário mudou depois que a revisão começou (vazio: nada mudou, dá para aplicar direto). */
  user_changes: string[];
}

/** Resultado do último treino. Porcentagens de 0 a 100; `null` quando não há exemplos para medir. */
export interface TrainReportData {
  epochs: number;
  max_epochs?: number;
  best_epoch?: number | null;
  epoch_selection?: 'reviewed' | 'rule_val' | 'none';
  selection_curve?: number[];
  initial_loss: number;
  final_loss: number;
  style_accuracy: number;
  val_loss: number | null;
  /** Quanto o modelo imita a regra fixa em pares de músicas fora do treino (não mede as revisões). */
  val_style_accuracy: number | null;
  rule_val_examples?: number;
  rule_val_pairs?: number;
  reviewed_examples: number;
  reviewed_style_changed: number;
  reviewed_skipped: number;
  reviewed_forced?: number;
  reviewed_forced_excluded?: number;
  reviewed_free?: number;
  reviewed_unknown?: number;
  reviewed_val_scheme?: 'leave_one_pair_out' | 'group_kfold' | 'holdout' | null;
  reviewed_val_folds?: number;
  reviewed_val_examples: number;
  reviewed_val_pairs: number;
  reviewed_val_net_agreement: number | null;
  reviewed_val_rule_agreement: number | null;
  /** Intervalo de confiança de 95% (Clopper-Pearson), em %. */
  reviewed_val_net_ci?: [number, number] | null;
  reviewed_val_rule_ci?: [number, number] | null;
  reviewed_val_both?: number;
  reviewed_val_net_only?: number;
  reviewed_val_rule_only?: number;
  reviewed_val_neither?: number;
  class_weights?: Record<string, number>;
  checkpoint_path: string;
}

export interface JobStatus {
  id: string;
  kind: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  progress: number;
  message: string;
  logs: string[];
  extra: Record<string, unknown>;
  result: unknown;
  error: string | null;
  /** O usuário pediu para cancelar; a tarefa para no próximo ponto seguro. */
  cancel_requested?: boolean;
}

export interface LlmModelOption {
  id: string;
  label: string;
  note: string;
}

export interface LlmReviewHealth {
  available: boolean;
  provider: string;
  configured: boolean;
  env_var: string;
  key_source?: 'saved' | 'env' | 'oidc' | 'none';
  key_hint?: string | null;
  has_saved_key?: boolean;
  default_model: string;
  suggested_models: LlmModelOption[];
}

export interface AuditIssueData {
  severity: 'critical' | 'warning' | 'info';
  target: string;
  code: string;
  message: string;
  suggestion: string;
  resolved: boolean;
}

export interface MixAuditData {
  overall_score: number;
  energy_arc: string;
  arc_adherence_score: number;
  average_harmonic_compat: number;
  average_bpm_compat: number;
  average_transition_score: number;
  estimated_duration_seconds: number;
  critical_count: number;
  warning_count: number;
  info_count: number;
  issues: AuditIssueData[];
}

export interface ReviewChangeData {
  step: number;
  tool: string;
  target: string;
  summary: string;
  reason: string;
  score_before: number;
  score_after: number;
  metrics_before: Record<string, unknown>;
  metrics_after: Record<string, unknown>;
}

export interface ReviewReportData {
  review_id?: string;
  created_at?: number;
  duration_seconds?: number;
  user_instructions?: string | null;
  saved_log_path?: string | null;
  saved_markdown_path?: string | null;
  assistant_messages_count?: number;
  tool_calls_count?: number;
  has_reasoning?: boolean;
  model_id: string;
  verdict: 'impeccable' | 'improved' | 'approved' | 'needs_attention';
  summary: string;
  highlights: string[];
  remaining_recommendations: string[];
  score_before: number;
  score_after: number;
  score_delta: number;
  critical_before: number;
  critical_after: number;
  warning_before: number;
  warning_after: number;
  audit_before: MixAuditData;
  audit_after: MixAuditData;
  issues_before: AuditIssueData[];
  issues_after: AuditIssueData[];
  changes: ReviewChangeData[];
  /** Transições desta revisão guardadas para treinar o modelo (só no AutoMix Studio). */
  training_examples_saved?: number;
  turns_used: number;
  usage: {
    input_tokens?: number;
    output_tokens?: number;
    total_tokens?: number;
    reasoning_tokens?: number;
    cache_read_tokens?: number;
  };
  notes_added: string[];
}

export type LlmTranscriptPart =
  | { kind: 'text' | 'reasoning'; text: string }
  | {
      kind: 'tool_call' | 'builtin_tool_call';
      tool_call_id: string;
      tool_name: string;
      tool_args: unknown;
      tool_args_raw?: string;
    }
  | {
      kind: 'tool_result' | 'builtin_tool_return';
      tool_call_id: string;
      tool_name: string;
      is_error: boolean;
      result: unknown;
    }
  | {
      kind: 'file';
      media_type: string;
      filename?: string | null;
      size_bytes: number;
    };

export interface LlmTranscriptMessage {
  index: number;
  id?: string;
  role: 'system' | 'user' | 'assistant' | 'tool' | 'internal';
  phase: string;
  turn: number;
  parts: LlmTranscriptPart[];
  usage?: {
    input_tokens?: number;
    output_tokens?: number;
    total_tokens?: number;
    reasoning_tokens?: number;
    cache_read_tokens?: number;
    cache_write_tokens?: number;
  };
}

export interface SavedReviewSummary {
  review_id: string;
  created_at: number;
  duration_seconds: number;
  model_id: string;
  verdict: 'impeccable' | 'improved' | 'approved' | 'needs_attention';
  summary: string;
  score_before: number;
  score_after: number;
  score_delta: number;
  critical_before: number;
  critical_after: number;
  warning_before: number;
  warning_after: number;
  changes_count: number;
  turns_used: number;
  usage?: {
    input_tokens?: number;
    output_tokens?: number;
    total_tokens?: number;
    reasoning_tokens?: number;
    cache_read_tokens?: number;
  };
  user_instructions?: string | null;
  assistant_messages_count: number;
  tool_calls_count: number;
  has_reasoning: boolean;
  conflict: boolean;
  saved_log_path?: string | null;
  saved_markdown_path?: string | null;
}

export interface SavedReviewDetail extends ReviewReportData {
  review_id: string;
  created_at: number;
  duration_seconds: number;
  conflict?: boolean;
  project_id?: string;
  project_name?: string;
  plan_path?: string;
  transcript: LlmTranscriptMessage[];
  progress_logs: string[];
}

export interface ProjectUiState {
  active_tab?: StudioTab;
  selected_track_id?: string | null;
  mix_selection?: MixSelection;
}

export interface ProjectSummary {
  id: string;
  name: string;
  description: string;
  path: string;
  is_managed: boolean;
  exists: boolean;
  is_active: boolean;
  track_count: number;
  has_plan: boolean;
  transition_count: number;
  estimated_duration_sec: number | null;
  has_render: boolean;
  review_score: number | null;
  created_at: number;
  updated_at: number;
  last_opened_at: number;
}

export interface HealthInfo {
  status: string;
  version: string;
  device: string;
  studio_root: string;
  workspace: string;
  active_project_id?: string;
  has_ffmpeg: boolean;
  styles: TransitionStyle[];
  effects: EffectKind[];
  llm_review?: LlmReviewHealth;
}

export interface StudioSnapshot {
  version: string;
  studio_root: string;
  workspace: string;
  project: ProjectSummary;
  projects: ProjectSummary[];
  active_model_path: string | null;
  ui_state: ProjectUiState;
  missing_files: string[];
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  last_render: RenderResultData | null;
  last_review: ReviewReportData | null;
  pending_review?: PendingReviewData | null;
  fx_preview: FxPreviewData | null;
  models: ModelInfo[];
  jobs: JobStatus[];
  train_history: TrainEpochPoint[];
  last_train: TrainReportData | null;
  training_data: TrainingDataSummary;
  listening_tests?: ListeningSummary;
}

export interface ProjectSnapshotResponse extends StudioSnapshot {
  job_id: string | null;
}

export interface CamelotMatrixData {
  tracks: {
    track_id: string;
    name: string;
    bpm: number;
    key: string;
    key_short: string;
    camelot_num: number;
    camelot_letter: 'A' | 'B';
    energy: number;
  }[];
  compatible_pairs: {
    from_id: string;
    to_id: string;
    score: number;
    relation: string;
    pitch_shift: number;
  }[];
}

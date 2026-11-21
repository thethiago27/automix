export type StudioTab =
  | 'studio'
  | 'transitions'
  | 'camelot'
  | 'fxlab'
  | 'trainer'
  | 'yaml';

export type EnergyArc =
  | 'warmup_peak_cooldown'
  | 'ascending'
  | 'club_peak'
  | 'chill'
  | 'keep_order';

export type TransitionStyle =
  | 'bass_swap'
  | 'eq_blend'
  | 'filter_sweep'
  | 'echo_out'
  | 'stem_vocal_bridge'
  | 'drop_swap'
  | 'vinyl_brake_cut';

export type EffectKind =
  | 'filter_sweep'
  | 'echo_out'
  | 'reverb_wash'
  | 'beat_repeat'
  | 'vinyl_brake'
  | 'flanger'
  | 'eq_kill';

export type RampCurve = 'constant' | 'linear' | 's_curve';
export type StemMode = 'none' | 'vocal_duck_a' | 'vocal_bridge_a' | 'drum_swap';

export interface SectionInfo {
  start_beat: number;
  end_beat: number;
  label: 'intro' | 'verse' | 'buildup' | 'drop' | 'breakdown' | 'outro';
  energy: number;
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
  sections: SectionInfo[];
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
  curves: AutomationCurves;
  metrics: Record<string, number>;
  camelot_relation: string;
  camelot_score: number;
  audition: TransitionAudition | null;
}

export interface MixPlanData {
  plan_path: string | null;
  master: {
    sample_rate: number;
    target_lufs: number;
    true_peak_db: number;
    energy_arc: EnergyArc;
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

export interface JobStatus {
  id: string;
  kind: string;
  status: 'queued' | 'running' | 'done' | 'error';
  progress: number;
  message: string;
  logs: string[];
  extra: Record<string, unknown>;
  result: unknown;
  error: string | null;
}

export interface HealthInfo {
  status: string;
  version: string;
  device: string;
  workspace: string;
  has_ffmpeg: boolean;
  styles: TransitionStyle[];
  effects: EffectKind[];
}

export interface StudioSnapshot {
  version: string;
  workspace: string;
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  last_render: RenderResultData | null;
  fx_preview: FxPreviewData | null;
  models: ModelInfo[];
  jobs: JobStatus[];
  train_history: TrainEpochPoint[];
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

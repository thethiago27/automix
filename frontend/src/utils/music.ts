import type { EffectKind, EnergyArc, RampCurve, SectionInfo, StemMode, TransitionStyle } from '../types/studio';

/** Cores harmônicas oficiais da Roda de Camelot (1..12) */
export const CAMELOT_COLORS: Record<number, { hex: string; bg: string; text: string }> = {
  1: { hex: '#34d399', bg: 'rgba(52, 211, 153, 0.16)', text: '#6ee7b7' },
  2: { hex: '#10b981', bg: 'rgba(16, 185, 129, 0.16)', text: '#34d399' },
  3: { hex: '#2dd4bf', bg: 'rgba(45, 212, 191, 0.16)', text: '#5eead4' },
  4: { hex: '#22d3ee', bg: 'rgba(34, 211, 238, 0.16)', text: '#67e8f9' },
  5: { hex: '#38bdf8', bg: 'rgba(56, 189, 248, 0.16)', text: '#7dd3fc' },
  6: { hex: '#60a5fa', bg: 'rgba(96, 165, 250, 0.16)', text: '#93c5fd' },
  7: { hex: '#818cf8', bg: 'rgba(129, 140, 248, 0.16)', text: '#a5b4fc' },
  8: { hex: '#a78bfa', bg: 'rgba(167, 139, 250, 0.18)', text: '#c4b5fd' },
  9: { hex: '#e879f9', bg: 'rgba(232, 121, 249, 0.16)', text: '#f0abfc' },
  10: { hex: '#fb7185', bg: 'rgba(251, 113, 133, 0.18)', text: '#fda4af' },
  11: { hex: '#fb923c', bg: 'rgba(251, 146, 60, 0.18)', text: '#fdba74' },
  12: { hex: '#facc15', bg: 'rgba(250, 204, 21, 0.16)', text: '#fde047' },
};

export function parseCamelotNumber(key: string): number {
  const m = key.match(/^(\d{1,2})[ABab]/);
  return m ? Math.max(1, Math.min(12, parseInt(m[1], 10))) : 8;
}

export function camelotStyle(key: string): { hex: string; bg: string; text: string } {
  return CAMELOT_COLORS[parseCamelotNumber(key)] ?? CAMELOT_COLORS[8];
}

export const CAMELOT_KEYS_MAP: Record<string, string> = {
  '1A': 'Abm', '2A': 'Ebm', '3A': 'Bbm', '4A': 'Fm',
  '5A': 'Cm', '6A': 'Gm', '7A': 'Dm', '8A': 'Am',
  '9A': 'Em', '10A': 'Bm', '11A': 'F#m', '12A': 'C#m',
  '1B': 'B', '2B': 'F#', '3B': 'Db', '4B': 'Ab',
  '5B': 'Eb', '6B': 'Bb', '7B': 'F', '8B': 'C',
  '9B': 'G', '10B': 'D', '11B': 'A', '12B': 'E',
};

export const SECTION_META: Record<SectionInfo['label'], { label: string; color: string; fill: string }> = {
  intro: { label: 'INTRO', color: '#38bdf8', fill: 'rgba(56, 189, 248, 0.12)' },
  verse: { label: 'VERSE', color: '#818cf8', fill: 'rgba(129, 140, 248, 0.10)' },
  buildup: { label: 'BUILDUP', color: '#fbbf24', fill: 'rgba(251, 191, 36, 0.16)' },
  drop: { label: 'DROP', color: '#fb7185', fill: 'rgba(251, 113, 133, 0.16)' },
  breakdown: { label: 'BREAK', color: '#a78bfa', fill: 'rgba(167, 139, 250, 0.14)' },
  outro: { label: 'OUTRO', color: '#34d399', fill: 'rgba(52, 211, 153, 0.12)' },
};

export const TRANSITION_STYLE_META: Record<
  TransitionStyle,
  { title: string; dj: string; desc: string; color: string }
> = {
  bass_swap: {
    title: 'Troca de graves',
    dj: 'Bass Swap',
    desc: 'O grave de uma música é trocado pelo da outra num ponto exato, sem os dois tocarem juntos.',
    color: '#22d3ee',
  },
  eq_blend: {
    title: 'Mistura longa',
    dj: 'EQ Blend',
    desc: 'As duas músicas se misturam aos poucos, equilibrando graves, médios e agudos.',
    color: '#34d399',
  },
  filter_sweep: {
    title: 'Varredura de filtro',
    dj: 'Filter Sweep',
    desc: 'Um filtro afina a música que sai enquanto abre a que entra.',
    color: '#a78bfa',
  },
  echo_out: {
    title: 'Saída com eco',
    dj: 'Echo Out',
    desc: 'A música que sai termina num eco no ritmo enquanto a próxima entra.',
    color: '#fbbf24',
  },
  stem_vocal_bridge: {
    title: 'Ponte vocal',
    dj: 'Vocal Bridge',
    desc: 'Separa voz e instrumental para as vozes das duas músicas não se atropelarem.',
    color: '#f472b6',
  },
  drop_swap: {
    title: 'Troca no drop',
    dj: 'Drop Swap',
    desc: 'Corte direto no drop da próxima música. Curto e de alto impacto.',
    color: '#fb7185',
  },
  vinyl_brake_cut: {
    title: 'Freio de vinil',
    dj: 'Vinyl Brake',
    desc: 'A música para como um toca-discos freando e a próxima entra limpa.',
    color: '#fb923c',
  },
};

export const RAMP_LABELS: Record<RampCurve, string> = {
  s_curve: 'Suave (curva S)',
  linear: 'Linear',
  constant: 'Sem rampa',
};

export const STEM_MODE_LABELS: Record<StemMode, string> = {
  none: 'Desligada',
  vocal_duck_a: 'Abaixar a voz da música que sai',
  vocal_bridge_a: 'Ponte vocal',
  drum_swap: 'Trocar a bateria',
};

export const EFFECT_META: Record<
  EffectKind,
  { title: string; desc: string; color: string; defaults: Record<string, unknown> }
> = {
  beat_repeat: {
    title: 'Repetição de batida',
    desc: 'Repete trechos cada vez mais curtos para criar tensão antes do drop.',
    color: '#fb7185',
    defaults: { divisions: [0.5, 0.25, 0.125], hpf_start_hz: 160, hpf_end_hz: 2600 },
  },
  filter_sweep: {
    title: 'Varredura de filtro',
    desc: 'Filtro que abre ou fecha aos poucos: corta graves, agudos ou dá cor.',
    color: '#22d3ee',
    defaults: { mode: 'hp', start_hz: 80, end_hz: 4200, q: 1.4 },
  },
  echo_out: {
    title: 'Eco',
    desc: 'Eco no ritmo da música, alternando entre os lados.',
    color: '#fbbf24',
    defaults: { subdivision: 0.75, feedback: 0.55, wet_mix: 0.75, dry_fade_start: 0.35, tail_beats: 4 },
  },
  reverb_wash: {
    title: 'Reverb crescente',
    desc: 'Ambiência que cresce sem embolar o grave.',
    color: '#a78bfa',
    defaults: { room_size: 0.85, damping: 0.4, wet_start: 0.05, wet_end: 0.8, dry_end: 0.2 },
  },
  vinyl_brake: {
    title: 'Freio de vinil',
    desc: 'A música desacelera até parar, como um toca-discos.',
    color: '#fb923c',
    defaults: { curve_power: 2.2, end_fade_ratio: 0.12 },
  },
  flanger: {
    title: 'Flanger',
    desc: 'Varredura metálica no ritmo do compasso.',
    color: '#34d399',
    defaults: { period_beats: 4.0, feedback: 0.48, mix: 0.55 },
  },
  eq_kill: {
    title: 'Corte de frequência',
    desc: 'Tira totalmente os graves, os médios ou os agudos por um trecho.',
    color: '#38bdf8',
    defaults: { band: 'low', gain: 0.0 },
  },
};

export const ENERGY_ARCS: { value: EnergyArc; title: string; desc: string; curve: number[] }[] = [
  {
    value: 'warmup_peak_cooldown',
    title: 'Aquece, explode e desacelera',
    desc: 'Começa leve, chega ao pico no meio e fecha suave.',
    curve: [0.35, 0.58, 0.92, 1.0, 0.78, 0.45],
  },
  {
    value: 'ascending',
    title: 'Sempre subindo',
    desc: 'A energia cresce da primeira à última música.',
    curve: [0.25, 0.42, 0.58, 0.75, 0.9, 1.0],
  },
  {
    value: 'club_peak',
    title: 'Pista cheia',
    desc: 'Energia alta do começo ao fim.',
    curve: [0.78, 0.9, 0.96, 1.0, 0.94, 0.88],
  },
  {
    value: 'chill',
    title: 'Tranquilo',
    desc: 'Progressão leve, sem picos.',
    curve: [0.42, 0.48, 0.52, 0.48, 0.42, 0.35],
  },
  {
    value: 'keep_order',
    title: 'Manter a ordem',
    desc: 'Usa a ordem da sua lista e só cuida das transições.',
    curve: [0.55, 0.65, 0.55, 0.7, 0.6, 0.65],
  },
];

export function energyArcTitle(value: string): string {
  return ENERGY_ARCS.find((a) => a.value === value)?.title ?? value;
}

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export function formatTimePrecise(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00.0';
  const mins = Math.floor(seconds / 60);
  const rem = seconds % 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${mins}:${whole.toString().padStart(2, '0')}.${tenths}`;
}

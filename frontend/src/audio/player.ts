/** Motor de áudio Web Audio API em tempo real com EQ DJ de 3 bandas, Color Filter, Pitch/Key Lock, CUE, Loop e VU estéreo L/R. */

import type { RgbWaveform } from '../types/studio';

export interface AudioSourceMeta {
  id: string;
  title: string;
  subtitle: string;
  url: string;
  badge?: string;
  accent?: 'cyan' | 'coral' | 'violet' | 'mint' | 'amber';
  /** Opcional: janela de destaque dentro do áudio (ex.: região da transição ou FX) */
  highlightStart?: number;
  highlightEnd?: number;
  /** Telemetria DJ opcional para exibição no deck */
  bpm?: number;
  musicalKey?: string;
  trackId?: string;
  deckLabel?: string;
  waveform?: RgbWaveform;
  transitionSpans?: [number, number][];
  fromTitle?: string;
  toTitle?: string;
}

export interface LoopRegion {
  start: number;
  end: number;
  label: string;
  beats?: number;
}

export interface PlayerState {
  meta: AudioSourceMeta | null;
  playing: boolean;
  loading: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  muted: boolean;
  loop: boolean;
  cuePoint: number;
  loopRegion: LoopRegion | null;
  /** Variação de velocidade em porcentagem (-12 a +12) */
  pitchPct: number;
  /** Master Tempo / Key Lock (mantém o tom ao mudar velocidade) */
  keyLock: boolean;
  /** EQ de 3 bandas (-1 = corte forte, 0 = plano, +1 = +6 dB) */
  eqLow: number;
  eqMid: number;
  eqHigh: number;
  killLow: boolean;
  killMid: boolean;
  killHigh: boolean;
  /** Filtro de cor bipolar (-1 = LPF fechado, 0 = bypass, +1 = HPF aberto) */
  filterKnob: number;
}

type Listener = (state: PlayerState) => void;
type AudioWithWebkitPitch = HTMLAudioElement & {
  preservesPitch?: boolean;
  webkitPreservesPitch?: boolean;
  mozPreservesPitch?: boolean;
};

function eqKnobToDb(val: number, killed: boolean): number {
  if (killed) return -42;
  if (val >= 0) return val * 6;
  // Curva musical: corte suave no início e profundo perto de -1 (estilo DJM)
  return -28 * Math.pow(Math.abs(val), 1.35);
}

class StudioAudioEngine {
  private audio: AudioWithWebkitPitch;
  private ctx: AudioContext | null = null;
  private sourceNode: MediaElementAudioSourceNode | null = null;
  private lowEq: BiquadFilterNode | null = null;
  private midEq: BiquadFilterNode | null = null;
  private highEq: BiquadFilterNode | null = null;
  private colorFilter: BiquadFilterNode | null = null;
  private masterGain: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private analyserL: AnalyserNode | null = null;
  private analyserR: AnalyserNode | null = null;
  private freqBins: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(128));
  private timeL: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));
  private timeR: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));
  private listeners = new Set<Listener>();
  private rafId: number | null = null;
  private cueHoldActive = false;

  private state: PlayerState = {
    meta: null,
    playing: false,
    loading: false,
    currentTime: 0,
    duration: 0,
    volume: 0.9,
    muted: false,
    loop: false,
    cuePoint: 0,
    loopRegion: null,
    pitchPct: 0,
    keyLock: true,
    eqLow: 0,
    eqMid: 0,
    eqHigh: 0,
    killLow: false,
    killMid: false,
    killHigh: false,
    filterKnob: 0,
  };

  constructor() {
    this.audio = new Audio() as AudioWithWebkitPitch;
    this.audio.crossOrigin = 'anonymous';
    this.audio.preload = 'metadata';
    this.audio.volume = this.state.volume;
    this.applyPitchSettings();

    this.audio.addEventListener('loadedmetadata', () => {
      this.applyPitchSettings();
      this.patch({
        duration: Number.isFinite(this.audio.duration) ? this.audio.duration : 0,
        loading: false,
      });
    });
    this.audio.addEventListener('play', () => {
      this.applyPitchSettings();
      this.patch({ playing: true, loading: false });
      this.startTicker();
    });
    this.audio.addEventListener('pause', () => {
      this.patch({ playing: false });
      this.stopTicker();
    });
    this.audio.addEventListener('ended', () => {
      this.cueHoldActive = false;
      this.patch({ playing: false, currentTime: this.audio.duration || 0 });
      this.stopTicker();
    });
    this.audio.addEventListener('timeupdate', () => {
      this.patch({ currentTime: this.audio.currentTime });
    });
    this.audio.addEventListener('error', () => {
      this.cueHoldActive = false;
      this.patch({ playing: false, loading: false });
    });
  }

  private ensureWebAudio(): void {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      return;
    }
    const AudioCtx =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    try {
      this.ctx = new AudioCtx();
      this.sourceNode = this.ctx.createMediaElementSource(this.audio);

      // 3-Band DJ Isolator / EQ
      this.lowEq = this.ctx.createBiquadFilter();
      this.lowEq.type = 'lowshelf';
      this.lowEq.frequency.value = 250;

      this.midEq = this.ctx.createBiquadFilter();
      this.midEq.type = 'peaking';
      this.midEq.frequency.value = 1200;
      this.midEq.Q.value = 0.85;

      this.highEq = this.ctx.createBiquadFilter();
      this.highEq.type = 'highshelf';
      this.highEq.frequency.value = 3800;

      // Bipolar Color Filter (LPF <-> Bypass <-> HPF)
      this.colorFilter = this.ctx.createBiquadFilter();
      this.colorFilter.type = 'allpass';
      this.colorFilter.frequency.value = 1000;
      this.colorFilter.Q.value = 0.7;

      // Master Gain (pós-EQ para refletir no VU)
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.state.muted ? 0 : this.state.volume;
      this.audio.volume = 1;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.76;
      this.freqBins = new Uint8Array(new ArrayBuffer(this.analyser.frequencyBinCount));

      const splitter = this.ctx.createChannelSplitter(2);
      this.analyserL = this.ctx.createAnalyser();
      this.analyserR = this.ctx.createAnalyser();
      this.analyserL.fftSize = 256;
      this.analyserR.fftSize = 256;
      this.timeL = new Float32Array(new ArrayBuffer(256 * 4));
      this.timeR = new Float32Array(new ArrayBuffer(256 * 4));

      this.sourceNode.connect(this.lowEq);
      this.lowEq.connect(this.midEq);
      this.midEq.connect(this.highEq);
      this.highEq.connect(this.colorFilter);
      this.colorFilter.connect(this.masterGain);
      this.masterGain.connect(this.analyser);
      this.masterGain.connect(splitter);
      splitter.connect(this.analyserL, 0);
      splitter.connect(this.analyserR, 1);
      this.analyser.connect(this.ctx.destination);

      this.syncDspParams();
    } catch {
      // Fallback: continua tocando diretamente pelo HTMLAudioElement
    }
  }

  private syncDspParams(): void {
    const now = this.ctx?.currentTime ?? 0;
    const tau = 0.014;
    if (this.lowEq) {
      this.lowEq.gain.setTargetAtTime(eqKnobToDb(this.state.eqLow, this.state.killLow), now, tau);
    }
    if (this.midEq) {
      this.midEq.gain.setTargetAtTime(eqKnobToDb(this.state.eqMid, this.state.killMid), now, tau);
    }
    if (this.highEq) {
      this.highEq.gain.setTargetAtTime(eqKnobToDb(this.state.eqHigh, this.state.killHigh), now, tau);
    }
    if (this.colorFilter) {
      const f = this.state.filterKnob;
      if (Math.abs(f) < 0.035) {
        if (this.colorFilter.type !== 'allpass') this.colorFilter.type = 'allpass';
        this.colorFilter.frequency.setTargetAtTime(1000, now, tau);
        this.colorFilter.Q.setTargetAtTime(0.7, now, tau);
      } else if (f < 0) {
        if (this.colorFilter.type !== 'lowpass') this.colorFilter.type = 'lowpass';
        const t = (Math.abs(f) - 0.035) / 0.965;
        const hz = 18000 * Math.pow(145 / 18000, t);
        this.colorFilter.frequency.setTargetAtTime(hz, now, tau);
        this.colorFilter.Q.setTargetAtTime(1.0 + t * 2.4, now, tau);
      } else {
        if (this.colorFilter.type !== 'highpass') this.colorFilter.type = 'highpass';
        const t = (f - 0.035) / 0.965;
        const hz = 32 * Math.pow(6200 / 32, t);
        this.colorFilter.frequency.setTargetAtTime(hz, now, tau);
        this.colorFilter.Q.setTargetAtTime(1.0 + t * 2.4, now, tau);
      }
    }
    if (this.masterGain) {
      this.masterGain.gain.setTargetAtTime(this.state.muted ? 0 : this.state.volume, now, 0.01);
    } else {
      this.audio.volume = this.state.muted ? 0 : this.state.volume;
    }
  }

  private applyPitchSettings(): void {
    const rate = Math.max(0.5, Math.min(1.5, 1 + this.state.pitchPct / 100));
    this.audio.playbackRate = rate;
    const preserve = this.state.keyLock;
    try {
      this.audio.preservesPitch = preserve;
      this.audio.webkitPreservesPitch = preserve;
      this.audio.mozPreservesPitch = preserve;
    } catch {
      // ignore unsupported pitch preservation property
    }
  }

  private startTicker(): void {
    if (this.rafId !== null) return;
    const tick = () => {
      if (this.state.playing) {
        const reg = this.state.loopRegion;
        if (reg && this.audio.currentTime >= reg.end - 0.015) {
          this.audio.currentTime = reg.start;
        }
        this.state = { ...this.state, currentTime: this.audio.currentTime };
        this.emit();
        this.rafId = requestAnimationFrame(tick);
      } else {
        this.rafId = null;
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private stopTicker(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private patch(partial: Partial<PlayerState>): void {
    this.state = { ...this.state, ...partial };
    this.emit();
  }

  private emit(): void {
    const snap = this.state;
    this.listeners.forEach((fn) => fn(snap));
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    fn(this.state);
    return () => this.listeners.delete(fn);
  }

  getState(): PlayerState {
    return this.state;
  }

  /** Leitura direta de alta frequência (60fps) para Jog Wheel / Canvas sem re-render React. */
  getLivePlaybackPosition(): number {
    return Number.isFinite(this.audio.currentTime) ? this.audio.currentTime : this.state.currentTime;
  }

  /** Atualiza metadados da faixa atual (ex.: quando o waveform RGB termina de carregar). */
  updateMeta(partial: Partial<AudioSourceMeta>, matchUrl?: string): void {
    if (!this.state.meta) return;
    if (matchUrl && this.state.meta.url !== matchUrl) return;
    this.patch({ meta: { ...this.state.meta, ...partial } });
  }

  async loadAndPlay(meta: AudioSourceMeta, startAtSec = 0): Promise<void> {
    this.ensureWebAudio();
    this.cueHoldActive = false;
    const sameUrl = this.state.meta?.url === meta.url;
    const initialCue = meta.highlightStart !== undefined ? meta.highlightStart : startAtSec;

    if (!sameUrl) {
      this.audio.pause();
      this.audio.src = meta.url;
      this.audio.load();
      this.patch({
        meta,
        loading: true,
        currentTime: startAtSec,
        duration: 0,
        cuePoint: initialCue,
        loopRegion: null,
      });
    } else {
      this.patch({
        meta: { ...this.state.meta, ...meta },
        cuePoint: startAtSec > 0 ? startAtSec : this.state.cuePoint,
      });
    }

    if (startAtSec > 0) {
      const seekNow = () => {
        try {
          this.audio.currentTime = Math.min(startAtSec, Math.max(0, (this.audio.duration || startAtSec) - 0.05));
        } catch {
          // ignore
        }
      };
      if (this.audio.readyState >= 1) {
        seekNow();
      } else {
        this.audio.addEventListener('loadedmetadata', seekNow, { once: true });
      }
    }

    this.applyPitchSettings();
    try {
      await this.audio.play();
    } catch {
      this.patch({ playing: false, loading: false });
    }
  }

  async togglePlay(): Promise<void> {
    if (!this.state.meta) return;
    this.ensureWebAudio();
    this.cueHoldActive = false;
    if (this.audio.paused) {
      this.applyPitchSettings();
      try {
        await this.audio.play();
      } catch {
        // ignore
      }
    } else {
      this.audio.pause();
    }
  }

  pause(): void {
    this.cueHoldActive = false;
    this.audio.pause();
  }

  seek(seconds: number): void {
    if (!this.state.meta) return;
    const maxSec = this.audio.duration || this.state.duration || seconds;
    const clamped = Math.max(0, Math.min(seconds, maxSec));
    this.audio.currentTime = clamped;
    this.patch({ currentTime: clamped });
  }

  /* ---------------- Controles DJ: CUE, Beat Jump, Loop ---------------- */

  setCuePoint(sec?: number): void {
    if (!this.state.meta) return;
    const target = sec ?? this.getLivePlaybackPosition();
    const clamped = Math.max(0, Math.min(target, this.state.duration || target));
    this.patch({ cuePoint: clamped });
  }

  jumpToCue(): void {
    if (!this.state.meta) return;
    this.cueHoldActive = false;
    this.audio.pause();
    this.seek(this.state.cuePoint);
  }

  /** Comportamento autêntico CDJ CUE:
   * - Tocando: para e volta imediatamente ao CUE.
   * - Pausado longe do CUE: grava novo CUE na posição atual.
   * - Pausado no CUE: toca enquanto segurado (stutter preview) e retorna ao soltar.
   */
  triggerCueDown(): void {
    if (!this.state.meta) return;
    this.ensureWebAudio();
    if (this.state.playing) {
      this.jumpToCue();
      return;
    }
    const pos = this.getLivePlaybackPosition();
    if (Math.abs(pos - this.state.cuePoint) > 0.18) {
      this.setCuePoint(pos);
      return;
    }
    this.cueHoldActive = true;
    this.seek(this.state.cuePoint);
    this.applyPitchSettings();
    void this.audio.play().catch(() => {
      this.cueHoldActive = false;
    });
  }

  triggerCueUp(): void {
    if (!this.cueHoldActive) return;
    this.cueHoldActive = false;
    this.audio.pause();
    this.seek(this.state.cuePoint);
  }

  beatJump(deltaBeats: number): void {
    if (!this.state.meta || this.state.duration <= 0) return;
    const bpm = this.state.meta.bpm;
    const deltaSec = bpm && bpm > 0 ? deltaBeats * (60 / bpm) : deltaBeats * 0.5;
    this.seek(this.getLivePlaybackPosition() + deltaSec);
  }

  toggleHighlightLoop(): void {
    const meta = this.state.meta;
    if (!meta || meta.highlightStart === undefined || meta.highlightEnd === undefined) return;
    const current = this.state.loopRegion;
    if (
      current &&
      Math.abs(current.start - meta.highlightStart) < 0.05 &&
      Math.abs(current.end - meta.highlightEnd) < 0.05
    ) {
      this.patch({ loopRegion: null });
      return;
    }
    const start = Math.max(0, meta.highlightStart);
    const end = Math.max(start + 0.4, meta.highlightEnd);
    this.patch({ loopRegion: { start, end, label: 'Trecho' } });
    if (this.getLivePlaybackPosition() < start || this.getLivePlaybackPosition() >= end) {
      this.seek(start);
    }
  }

  setBeatLoop(beats: number): void {
    const meta = this.state.meta;
    if (!meta || !meta.bpm || meta.bpm <= 0 || this.state.duration <= 0) return;
    if (this.state.loopRegion?.beats === beats) {
      this.patch({ loopRegion: null });
      return;
    }
    const start = this.getLivePlaybackPosition();
    const span = beats * (60 / meta.bpm);
    const end = Math.min(this.state.duration, start + span);
    if (end - start < 0.25) return;
    this.patch({ loopRegion: { start, end, label: `${beats}b`, beats } });
  }

  clearLoopRegion(): void {
    if (this.state.loopRegion) this.patch({ loopRegion: null });
  }

  /* ---------------- Controles DJ: Mixer EQ, Filter, Pitch, Master ---------------- */

  setVolume(vol: number): void {
    const clamped = Math.max(0, Math.min(1, vol));
    this.patch({ volume: clamped, muted: clamped === 0 ? true : false });
    this.syncDspParams();
  }

  toggleMute(): void {
    const nextMuted = !this.state.muted;
    this.patch({ muted: nextMuted });
    this.syncDspParams();
  }

  toggleLoop(): void {
    const next = !this.state.loop;
    this.audio.loop = next;
    this.patch({ loop: next });
  }

  setPitchPct(pct: number): void {
    const clamped = Math.max(-12, Math.min(12, Math.round(pct * 10) / 10));
    this.patch({ pitchPct: clamped });
    this.applyPitchSettings();
  }

  resetPitch(): void {
    this.setPitchPct(0);
  }

  toggleKeyLock(): void {
    this.patch({ keyLock: !this.state.keyLock });
    this.applyPitchSettings();
  }

  setEq(band: 'low' | 'mid' | 'high', val: number): void {
    this.ensureWebAudio();
    const clamped = Math.max(-1, Math.min(1, val));
    if (band === 'low') this.patch({ eqLow: clamped });
    if (band === 'mid') this.patch({ eqMid: clamped });
    if (band === 'high') this.patch({ eqHigh: clamped });
    this.syncDspParams();
  }

  toggleKill(band: 'low' | 'mid' | 'high'): void {
    this.ensureWebAudio();
    if (band === 'low') this.patch({ killLow: !this.state.killLow });
    if (band === 'mid') this.patch({ killMid: !this.state.killMid });
    if (band === 'high') this.patch({ killHigh: !this.state.killHigh });
    this.syncDspParams();
  }

  setFilterKnob(val: number): void {
    this.ensureWebAudio();
    const clamped = Math.max(-1, Math.min(1, val));
    this.patch({ filterKnob: clamped });
    this.syncDspParams();
  }

  resetMixer(): void {
    this.patch({
      eqLow: 0,
      eqMid: 0,
      eqHigh: 0,
      killLow: false,
      killMid: false,
      killHigh: false,
      filterKnob: 0,
      pitchPct: 0,
    });
    this.applyPitchSettings();
    this.syncDspParams();
  }

  hasActiveDsp(): boolean {
    const s = this.state;
    return (
      Math.abs(s.eqLow) > 0.01 ||
      Math.abs(s.eqMid) > 0.01 ||
      Math.abs(s.eqHigh) > 0.01 ||
      s.killLow ||
      s.killMid ||
      s.killHigh ||
      Math.abs(s.filterKnob) >= 0.035 ||
      Math.abs(s.pitchPct) > 0.05
    );
  }

  /** Retorna espectro FFT normalizado [0..1], energia de grave [0..1] e níveis estéreo L/R RMS [0..1]. */
  sampleMeter(barCount = 32): { bars: number[]; rmsL: number; rmsR: number; bassEnergy: number } {
    const bars = new Array<number>(barCount).fill(0);
    if (!this.analyser || !this.state.playing) {
      return { bars, rmsL: 0, rmsR: 0, bassEnergy: 0 };
    }
    this.analyser.getByteFrequencyData(this.freqBins);
    const maxBin = this.freqBins.length - 1;
    for (let i = 0; i < barCount; i++) {
      const t0 = Math.pow(i / barCount, 1.5);
      const t1 = Math.pow((i + 1) / barCount, 1.5);
      const b0 = Math.min(maxBin, Math.floor(t0 * maxBin));
      const b1 = Math.min(maxBin, Math.max(b0 + 1, Math.ceil(t1 * maxBin)));
      let sum = 0;
      for (let b = b0; b < b1; b++) sum += this.freqBins[b];
      bars[i] = sum / ((b1 - b0) * 255);
    }

    const bassEnergy = (this.freqBins[0] + this.freqBins[1] + this.freqBins[2] + this.freqBins[3]) / (4 * 255);

    let rmsL = 0;
    let rmsR = 0;
    if (this.analyserL && this.analyserR) {
      this.analyserL.getFloatTimeDomainData(this.timeL);
      this.analyserR.getFloatTimeDomainData(this.timeR);
      let sL = 0;
      let sR = 0;
      for (let i = 0; i < this.timeL.length; i++) {
        sL += this.timeL[i] * this.timeL[i];
        sR += this.timeR[i] * this.timeR[i];
      }
      rmsL = Math.min(1, Math.sqrt(sL / this.timeL.length) * 2.8);
      rmsR = Math.min(1, Math.sqrt(sR / this.timeR.length) * 2.8);
    }
    return { bars, rmsL, rmsR, bassEnergy };
  }
}

export const audioEngine = new StudioAudioEngine();

/**
 * Motor Web Audio API Dual-Deck DJ Console em tempo real (estilo CDJ-3000 + DJM-A9).
 *
 * - 2 Decks independentes com `AudioBuffer` decodificado para loops sample-accurate sem cliques,
 *   Hot Cues instantâneos, Slip Roll, BPM Sync, Backspin reverso e Vinyl Brake real.
 * - Mixer central 2 canais: Crossfader (Smooth / Club / Scratch), faders por canal, Isolador EQ 3 bandas + Kill,
 *   Sound Color FX por canal (Filter / Crush / Jet / Noise) e unidade Beat FX (Echo / Reverb / Trans Gate /
 *   Phaser / Flanger / Spiral) atribuível a Deck A, Deck B ou Master.
 * - Sampler DJ integrado: Noise Riser 4-beat e Sub Drop 808 em tempo real.
 */

import type { RgbWaveform, SectionInfo, TrackSummary, TrackWaveformData } from '../types/studio';
import { audioEngine } from './player';

export type DeckId = 'A' | 'B';
export type ColorFxType = 'filter' | 'crush' | 'jet' | 'noise';
export type BeatFxType = 'echo' | 'reverb' | 'trans_gate' | 'phaser' | 'flanger' | 'spiral';
export type BeatFxTarget = 'A' | 'B' | 'MASTER';
export type CrossfaderCurve = 'smooth' | 'club' | 'scratch';

export interface HotCuePoint {
  index: number;
  label: string;
  sec: number;
  beat: number;
  color: string;
}

export interface DeckLoopState {
  startSec: number;
  endSec: number;
  beats: number;
  isSlipRoll: boolean;
}

export interface DeckState {
  id: DeckId;
  trackId: string | null;
  title: string;
  bpm: number;
  musicalKey: string;
  duration: number;
  currentTime: number;
  playing: boolean;
  loading: boolean;
  cuePoint: number;
  pitchPct: number;
  fader: number; // 0..1
  eqLow: number; // -1..1
  eqMid: number;
  eqHigh: number;
  killLow: boolean;
  killMid: boolean;
  killHigh: boolean;
  colorKnob: number; // -1..1
  loop: DeckLoopState | null;
  hotCues: HotCuePoint[];
  waveform: RgbWaveform | null;
  beats: number[];
  sections: SectionInfo[];
  drop: number | null;
  trickActive: 'backspin' | 'brake' | null;
}

export interface ConsoleState {
  decks: Record<DeckId, DeckState>;
  crossfader: number; // -1 (A) .. 0 (center) .. +1 (B)
  crossfaderCurve: CrossfaderCurve;
  colorFxType: ColorFxType;
  beatFxType: BeatFxType;
  beatFxTarget: BeatFxTarget;
  beatFxBeats: number;
  beatFxDepth: number; // 0..1
  beatFxOn: boolean;
  masterVolume: number; // 0..1
  masterDeck: DeckId;
  autoFading: boolean;
}

type ConsoleListener = (state: ConsoleState) => void;

const SECTION_COLORS: Record<string, string> = {
  intro: '#38bdf8',
  verse: '#818cf8',
  buildup: '#fbbf24',
  drop: '#fb7185',
  breakdown: '#a78bfa',
  outro: '#34d399',
  highlight: '#22d3ee',
  loop: '#06b6d4',
};

function eqToDb(val: number, killed: boolean): number {
  if (killed) return -42;
  if (val >= 0) return val * 6;
  return -28 * Math.pow(Math.abs(val), 1.35);
}

function makeCrushCurve(amount: number): Float32Array<ArrayBuffer> {
  const n = 2048;
  const curve = new Float32Array(new ArrayBuffer(n * 4));
  const steps = Math.max(4, Math.round(64 - amount * 56));
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / (n - 1) - 1;
    curve[i] = Math.round(x * steps) / steps;
  }
  return curve;
}

function createReverbIR(ctx: AudioContext, seconds = 2.4, decay = 2.6): AudioBuffer {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let ch = 0; ch < 2; ch++) {
    const data = buf.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      const env = Math.pow(1 - i / len, decay);
      data[i] = (Math.random() * 2 - 1) * env;
    }
  }
  return buf;
}

function createNoiseBuffer(ctx: AudioContext, seconds = 4.0): AudioBuffer {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let ch = 0; ch < 2; ch++) {
    const data = buf.getChannelData(ch);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.997 * b0 + w * 0.029;
      b1 = 0.985 * b1 + w * 0.032;
      b2 = 0.950 * b2 + w * 0.048;
      data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + w * 0.18) * 1.4));
    }
  }
  return buf;
}

function buildReverseBuffer(ctx: AudioContext, src: AudioBuffer): AudioBuffer {
  const rev = ctx.createBuffer(src.numberOfChannels, src.length, src.sampleRate);
  for (let ch = 0; ch < src.numberOfChannels; ch++) {
    const s = src.getChannelData(ch);
    const d = rev.getChannelData(ch);
    for (let i = 0, j = s.length - 1; i < s.length; i++, j--) {
      d[i] = s[j];
    }
  }
  return rev;
}

interface DeckGraph {
  input: GainNode;
  lowEq: BiquadFilterNode;
  midEq: BiquadFilterNode;
  highEq: BiquadFilterNode;
  colorFilter: BiquadFilterNode;
  crushDry: GainNode;
  crushWet: GainNode;
  crushShaper: WaveShaperNode;
  jetDelay: DelayNode;
  jetWet: GainNode;
  jetOsc: OscillatorNode;
  jetDepth: GainNode;
  noiseGain: GainNode;
  noiseFilter: BiquadFilterNode;
  channelFader: GainNode;
  xfadeGain: GainNode;
  fxSend: GainNode;
  dryBusGain: GainNode;
  analyser: AnalyserNode;
  timeBuf: Float32Array<ArrayBuffer>;
}

interface DeckRuntime {
  buffer: AudioBuffer | null;
  reverseBuffer: AudioBuffer | null;
  source: AudioBufferSourceNode | null;
  startCtxTime: number;
  startOffsetSec: number;
  slipOriginSec: number;
  slipStartCtxTime: number;
  cueHoldActive: boolean;
  trickTimer: number | null;
  graph: DeckGraph | null;
}

function makeInitialDeck(id: DeckId): DeckState {
  return {
    id,
    trackId: null,
    title: '',
    bpm: 124,
    musicalKey: '',
    duration: 0,
    currentTime: 0,
    playing: false,
    loading: false,
    cuePoint: 0,
    pitchPct: 0,
    fader: 0.9,
    eqLow: 0,
    eqMid: 0,
    eqHigh: 0,
    killLow: false,
    killMid: false,
    killHigh: false,
    colorKnob: 0,
    loop: null,
    hotCues: [],
    waveform: null,
    beats: [],
    sections: [],
    drop: null,
    trickActive: null,
  };
}

class DualDeckDjConsole {
  private ctx: AudioContext | null = null;
  private bufferCache = new Map<string, AudioBuffer>();
  private noiseBuf: AudioBuffer | null = null;
  private reverbIR: AudioBuffer | null = null;

  private masterDrySum: GainNode | null = null;
  private fxReturnGain: GainNode | null = null;
  private fxInputBus: GainNode | null = null;
  private masterGain: GainNode | null = null;
  private masterLimiter: DynamicsCompressorNode | null = null;
  private masterAnalyserL: AnalyserNode | null = null;
  private masterAnalyserR: AnalyserNode | null = null;
  private masterBufL: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));
  private masterBufR: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));

  // Beat FX nodes
  private fxDelay: DelayNode | null = null;
  private fxDelayFb: GainNode | null = null;
  private fxDelayFilter: BiquadFilterNode | null = null;
  private fxEchoOut: GainNode | null = null;
  private fxReverb: ConvolverNode | null = null;
  private fxReverbOut: GainNode | null = null;
  private fxPhaserFilters: BiquadFilterNode[] = [];
  private fxPhaserLfo: OscillatorNode | null = null;
  private fxPhaserLfoGain: GainNode | null = null;
  private fxPhaserOut: GainNode | null = null;
  private fxFlangerDelay: DelayNode | null = null;
  private fxFlangerFb: GainNode | null = null;
  private fxFlangerLfo: OscillatorNode | null = null;
  private fxFlangerLfoGain: GainNode | null = null;
  private fxFlangerOut: GainNode | null = null;
  private fxGateGain: GainNode | null = null;
  private fxGateOut: GainNode | null = null;

  private runtimes: Record<DeckId, DeckRuntime> = {
    A: {
      buffer: null,
      reverseBuffer: null,
      source: null,
      startCtxTime: 0,
      startOffsetSec: 0,
      slipOriginSec: 0,
      slipStartCtxTime: 0,
      cueHoldActive: false,
      trickTimer: null,
      graph: null,
    },
    B: {
      buffer: null,
      reverseBuffer: null,
      source: null,
      startCtxTime: 0,
      startOffsetSec: 0,
      slipOriginSec: 0,
      slipStartCtxTime: 0,
      cueHoldActive: false,
      trickTimer: null,
      graph: null,
    },
  };

  private state: ConsoleState = {
    decks: {
      A: makeInitialDeck('A'),
      B: makeInitialDeck('B'),
    },
    crossfader: 0,
    crossfaderCurve: 'smooth',
    colorFxType: 'filter',
    beatFxType: 'echo',
    beatFxTarget: 'MASTER',
    beatFxBeats: 0.75,
    beatFxDepth: 0.55,
    beatFxOn: false,
    masterVolume: 0.9,
    masterDeck: 'A',
    autoFading: false,
  };

  private listeners = new Set<ConsoleListener>();
  private rafId: number | null = null;
  private autoFadeRaf: number | null = null;

  subscribe(fn: ConsoleListener): () => void {
    this.listeners.add(fn);
    fn(this.state);
    return () => this.listeners.delete(fn);
  }

  getState(): ConsoleState {
    return this.state;
  }

  private emit(): void {
    const snap = this.state;
    this.listeners.forEach((fn) => fn(snap));
  }

  private patchState(partial: Partial<ConsoleState>): void {
    this.state = { ...this.state, ...partial };
    this.emit();
  }

  private patchDeck(id: DeckId, partial: Partial<DeckState>): void {
    this.state = {
      ...this.state,
      decks: {
        ...this.state.decks,
        [id]: { ...this.state.decks[id], ...partial },
      },
    };
    this.emit();
  }

  private ensureContext(): AudioContext {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') void this.ctx.resume();
      return this.ctx;
    }
    const AudioCtx =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    this.ctx = ctx;
    this.noiseBuf = createNoiseBuffer(ctx, 4.0);
    this.reverbIR = createReverbIR(ctx, 2.2, 2.4);

    this.masterDrySum = ctx.createGain();
    this.fxInputBus = ctx.createGain();
    this.fxReturnGain = ctx.createGain();
    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.state.masterVolume;

    this.masterLimiter = ctx.createDynamicsCompressor();
    this.masterLimiter.threshold.value = -1.5;
    this.masterLimiter.knee.value = 3;
    this.masterLimiter.ratio.value = 18;
    this.masterLimiter.attack.value = 0.002;
    this.masterLimiter.release.value = 0.08;

    const splitter = ctx.createChannelSplitter(2);
    this.masterAnalyserL = ctx.createAnalyser();
    this.masterAnalyserR = ctx.createAnalyser();
    this.masterAnalyserL.fftSize = 256;
    this.masterAnalyserR.fftSize = 256;

    this.masterDrySum.connect(this.masterGain);
    this.fxReturnGain.connect(this.masterGain);
    this.masterGain.connect(this.masterLimiter);
    this.masterLimiter.connect(ctx.destination);
    this.masterLimiter.connect(splitter);
    splitter.connect(this.masterAnalyserL, 0);
    splitter.connect(this.masterAnalyserR, 1);

    // Setup Beat FX parallel branches fed by fxInputBus
    // 1. Echo / Spiral branch
    this.fxDelay = ctx.createDelay(4.0);
    this.fxDelay.delayTime.value = 0.375;
    this.fxDelayFilter = ctx.createBiquadFilter();
    this.fxDelayFilter.type = 'bandpass';
    this.fxDelayFilter.frequency.value = 1400;
    this.fxDelayFilter.Q.value = 0.7;
    this.fxDelayFb = ctx.createGain();
    this.fxDelayFb.gain.value = 0.52;
    this.fxEchoOut = ctx.createGain();
    this.fxEchoOut.gain.value = 0;

    this.fxInputBus.connect(this.fxDelay);
    this.fxDelay.connect(this.fxDelayFilter);
    this.fxDelayFilter.connect(this.fxDelayFb);
    this.fxDelayFb.connect(this.fxDelay);
    this.fxDelayFilter.connect(this.fxEchoOut);
    this.fxEchoOut.connect(this.fxReturnGain);

    // 2. Reverb branch (pre-HPF 220Hz + Convolver)
    const revHp = ctx.createBiquadFilter();
    revHp.type = 'highpass';
    revHp.frequency.value = 220;
    this.fxReverb = ctx.createConvolver();
    this.fxReverb.buffer = this.reverbIR;
    this.fxReverbOut = ctx.createGain();
    this.fxReverbOut.gain.value = 0;
    this.fxInputBus.connect(revHp);
    revHp.connect(this.fxReverb);
    this.fxReverb.connect(this.fxReverbOut);
    this.fxReverbOut.connect(this.fxReturnGain);

    // 3. Phaser branch (4 cascaded allpass + LFO)
    this.fxPhaserFilters = [];
    let prev: AudioNode = this.fxInputBus;
    this.fxPhaserLfo = ctx.createOscillator();
    this.fxPhaserLfo.frequency.value = 0.5;
    this.fxPhaserLfoGain = ctx.createGain();
    this.fxPhaserLfoGain.gain.value = 1100;
    this.fxPhaserLfo.connect(this.fxPhaserLfoGain);
    for (let i = 0; i < 4; i++) {
      const ap = ctx.createBiquadFilter();
      ap.type = 'allpass';
      ap.frequency.value = 1300;
      ap.Q.value = 1.6;
      this.fxPhaserLfoGain.connect(ap.frequency);
      prev.connect(ap);
      prev = ap;
      this.fxPhaserFilters.push(ap);
    }
    this.fxPhaserOut = ctx.createGain();
    this.fxPhaserOut.gain.value = 0;
    prev.connect(this.fxPhaserOut);
    this.fxPhaserOut.connect(this.fxReturnGain);
    this.fxPhaserLfo.start();

    // 4. Flanger branch (modulated short delay + feedback)
    this.fxFlangerDelay = ctx.createDelay(0.05);
    this.fxFlangerDelay.delayTime.value = 0.003;
    this.fxFlangerFb = ctx.createGain();
    this.fxFlangerFb.gain.value = 0.55;
    this.fxFlangerLfo = ctx.createOscillator();
    this.fxFlangerLfo.frequency.value = 0.45;
    this.fxFlangerLfoGain = ctx.createGain();
    this.fxFlangerLfoGain.gain.value = 0.0022;
    this.fxFlangerLfo.connect(this.fxFlangerLfoGain);
    this.fxFlangerLfoGain.connect(this.fxFlangerDelay.delayTime);
    this.fxFlangerOut = ctx.createGain();
    this.fxFlangerOut.gain.value = 0;
    this.fxInputBus.connect(this.fxFlangerDelay);
    this.fxFlangerDelay.connect(this.fxFlangerFb);
    this.fxFlangerFb.connect(this.fxFlangerDelay);
    this.fxFlangerDelay.connect(this.fxFlangerOut);
    this.fxFlangerOut.connect(this.fxReturnGain);
    this.fxFlangerLfo.start();

    // 5. Trans Gate branch (rhythmic chopper controlled in ticker)
    this.fxGateGain = ctx.createGain();
    this.fxGateGain.gain.value = 1.0;
    this.fxGateOut = ctx.createGain();
    this.fxGateOut.gain.value = 0;
    this.fxInputBus.connect(this.fxGateGain);
    this.fxGateGain.connect(this.fxGateOut);
    this.fxGateOut.connect(this.fxReturnGain);

    // Create Deck A & Deck B channel strips
    this.runtimes.A.graph = this.createDeckGraph(ctx);
    this.runtimes.B.graph = this.createDeckGraph(ctx);
    this.syncMixerDsp();
    this.startTicker();
    return ctx;
  }

  private createDeckGraph(ctx: AudioContext): DeckGraph {
    const input = ctx.createGain();

    const lowEq = ctx.createBiquadFilter();
    lowEq.type = 'lowshelf';
    lowEq.frequency.value = 250;

    const midEq = ctx.createBiquadFilter();
    midEq.type = 'peaking';
    midEq.frequency.value = 1200;
    midEq.Q.value = 0.85;

    const highEq = ctx.createBiquadFilter();
    highEq.type = 'highshelf';
    highEq.frequency.value = 3800;

    // Sound Color FX chain: Filter + Crush + Jet + Noise
    const colorFilter = ctx.createBiquadFilter();
    colorFilter.type = 'allpass';
    colorFilter.frequency.value = 1000;
    colorFilter.Q.value = 0.7;

    const crushDry = ctx.createGain();
    crushDry.gain.value = 1;
    const crushWet = ctx.createGain();
    crushWet.gain.value = 0;
    const crushShaper = ctx.createWaveShaper();
    crushShaper.curve = makeCrushCurve(0.7);
    crushShaper.oversample = 'none';

    const jetDelay = ctx.createDelay(0.03);
    jetDelay.delayTime.value = 0.004;
    const jetWet = ctx.createGain();
    jetWet.gain.value = 0;
    const jetOsc = ctx.createOscillator();
    jetOsc.frequency.value = 0.7;
    const jetDepth = ctx.createGain();
    jetDepth.gain.value = 0.0025;
    jetOsc.connect(jetDepth);
    jetDepth.connect(jetDelay.delayTime);
    jetOsc.start();

    // Continuous noise synth for DJM Noise Color FX
    const noiseSrc = ctx.createBufferSource();
    noiseSrc.buffer = this.noiseBuf!;
    noiseSrc.loop = true;
    const noiseFilter = ctx.createBiquadFilter();
    noiseFilter.type = 'bandpass';
    noiseFilter.frequency.value = 1200;
    noiseFilter.Q.value = 2.6;
    const noiseGain = ctx.createGain();
    noiseGain.gain.value = 0;
    noiseSrc.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseSrc.start();

    const colorSum = ctx.createGain();
    const channelFader = ctx.createGain();
    const xfadeGain = ctx.createGain();
    const fxSend = ctx.createGain();
    const dryBusGain = ctx.createGain();
    dryBusGain.gain.value = 1;

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;

    input.connect(lowEq);
    lowEq.connect(midEq);
    midEq.connect(highEq);
    highEq.connect(colorFilter);

    colorFilter.connect(crushDry);
    crushDry.connect(colorSum);
    colorFilter.connect(crushShaper);
    crushShaper.connect(crushWet);
    crushWet.connect(colorSum);

    colorFilter.connect(jetDelay);
    jetDelay.connect(jetWet);
    jetWet.connect(colorSum);
    noiseGain.connect(colorSum);

    colorSum.connect(channelFader);
    channelFader.connect(analyser);
    channelFader.connect(xfadeGain);
    xfadeGain.connect(dryBusGain);
    dryBusGain.connect(this.masterDrySum!);
    xfadeGain.connect(fxSend);
    fxSend.connect(this.fxInputBus!);

    return {
      input,
      lowEq,
      midEq,
      highEq,
      colorFilter,
      crushDry,
      crushWet,
      crushShaper,
      jetDelay,
      jetWet,
      jetOsc,
      jetDepth,
      noiseGain,
      noiseFilter,
      channelFader,
      xfadeGain,
      fxSend,
      dryBusGain,
      analyser,
      timeBuf: new Float32Array(new ArrayBuffer(256 * 4)),
    };
  }

  private getEffectiveBpm(id: DeckId): number {
    const d = this.state.decks[id];
    return Math.max(40, d.bpm * (1 + d.pitchPct / 100));
  }

  private getPlaybackRate(id: DeckId): number {
    return Math.max(0.5, Math.min(1.5, 1 + this.state.decks[id].pitchPct / 100));
  }

  private getReferenceBpm(): number {
    const m = this.state.decks[this.state.masterDeck];
    if (m.trackId && m.bpm > 0) return this.getEffectiveBpm(this.state.masterDeck);
    const other: DeckId = this.state.masterDeck === 'A' ? 'B' : 'A';
    return this.getEffectiveBpm(other);
  }

  private computeCrossfaderGains(): [number, number] {
    const x = Math.max(-1, Math.min(1, this.state.crossfader));
    const t = (x + 1) * 0.5; // 0 = A, 1 = B
    if (this.state.crossfaderCurve === 'scratch') {
      const gA = t > 0.9 ? (1 - t) * 10 : 1;
      const gB = t < 0.1 ? t * 10 : 1;
      return [Math.max(0, Math.min(1, gA)), Math.max(0, Math.min(1, gB))];
    }
    if (this.state.crossfaderCurve === 'club') {
      const gA = Math.pow(Math.cos(0.5 * Math.PI * t), 0.7);
      const gB = Math.pow(Math.sin(0.5 * Math.PI * t), 0.7);
      return [gA, gB];
    }
    // smooth equal-power
    return [Math.cos(0.5 * Math.PI * t), Math.sin(0.5 * Math.PI * t)];
  }

  private syncMixerDsp(): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const now = ctx.currentTime;
    const tau = 0.015;
    const [xfA, xfB] = this.computeCrossfaderGains();

    for (const id of ['A', 'B'] as const) {
      const d = this.state.decks[id];
      const g = this.runtimes[id].graph;
      if (!g) continue;

      g.lowEq.gain.setTargetAtTime(eqToDb(d.eqLow, d.killLow), now, tau);
      g.midEq.gain.setTargetAtTime(eqToDb(d.eqMid, d.killMid), now, tau);
      g.highEq.gain.setTargetAtTime(eqToDb(d.eqHigh, d.killHigh), now, tau);
      g.channelFader.gain.setTargetAtTime(d.fader, now, tau);
      g.xfadeGain.gain.setTargetAtTime(id === 'A' ? xfA : xfB, now, tau);

      // Sound Color FX routing
      const k = d.colorKnob;
      const absK = Math.abs(k);
      const active = absK >= 0.035;
      const cfx = this.state.colorFxType;

      // Filter
      if (cfx === 'filter' && active) {
        if (k < 0) {
          if (g.colorFilter.type !== 'lowpass') g.colorFilter.type = 'lowpass';
          const amt = (absK - 0.035) / 0.965;
          g.colorFilter.frequency.setTargetAtTime(18000 * Math.pow(130 / 18000, amt), now, tau);
          g.colorFilter.Q.setTargetAtTime(1.1 + amt * 2.5, now, tau);
        } else {
          if (g.colorFilter.type !== 'highpass') g.colorFilter.type = 'highpass';
          const amt = (absK - 0.035) / 0.965;
          g.colorFilter.frequency.setTargetAtTime(34 * Math.pow(6400 / 34, amt), now, tau);
          g.colorFilter.Q.setTargetAtTime(1.1 + amt * 2.5, now, tau);
        }
      } else {
        if (g.colorFilter.type !== 'allpass') g.colorFilter.type = 'allpass';
        g.colorFilter.frequency.setTargetAtTime(1000, now, tau);
        g.colorFilter.Q.setTargetAtTime(0.7, now, tau);
      }

      // Crush
      if (cfx === 'crush' && active) {
        const amt = (absK - 0.035) / 0.965;
        g.crushShaper.curve = makeCrushCurve(amt);
        g.crushWet.gain.setTargetAtTime(amt * 0.9, now, tau);
        g.crushDry.gain.setTargetAtTime(1 - amt * 0.75, now, tau);
      } else {
        g.crushWet.gain.setTargetAtTime(0, now, tau);
        g.crushDry.gain.setTargetAtTime(1, now, tau);
      }

      // Jet (Flanger)
      if (cfx === 'jet' && active) {
        const amt = (absK - 0.035) / 0.965;
        g.jetWet.gain.setTargetAtTime(amt * 0.75, now, tau);
        g.jetOsc.frequency.setTargetAtTime(0.35 + amt * 2.2, now, tau);
      } else {
        g.jetWet.gain.setTargetAtTime(0, now, tau);
      }

      // Noise Color FX
      if (cfx === 'noise' && active) {
        const amt = (absK - 0.035) / 0.965;
        const hz = k > 0 ? 400 * Math.pow(7500 / 400, amt) : 2200 * Math.pow(180 / 2200, amt);
        g.noiseFilter.frequency.setTargetAtTime(hz, now, tau);
        g.noiseGain.gain.setTargetAtTime(amt * 0.28, now, tau);
      } else {
        g.noiseGain.gain.setTargetAtTime(0, now, tau);
      }

      // Beat FX send + dry duck for insert effects (trans_gate)
      const isTarget = this.state.beatFxTarget === 'MASTER' || this.state.beatFxTarget === id;
      const fxSendLevel = this.state.beatFxOn && isTarget ? 1.0 : 0.0;
      g.fxSend.gain.setTargetAtTime(fxSendLevel, now, tau);
      const isGateInsert = this.state.beatFxOn && isTarget && this.state.beatFxType === 'trans_gate';
      g.dryBusGain.gain.setTargetAtTime(isGateInsert ? Math.max(0.05, 1 - this.state.beatFxDepth) : 1.0, now, tau);
    }

    // Master & Beat FX branch gains
    if (this.masterGain) {
      this.masterGain.gain.setTargetAtTime(this.state.masterVolume, now, tau);
    }

    const bpm = this.getReferenceBpm();
    const beatSec = 60 / bpm;
    const depth = this.state.beatFxDepth;
    const fxOn = this.state.beatFxOn;
    const fxType = this.state.beatFxType;

    if (this.fxDelay && this.fxDelayFb && this.fxDelayFilter && this.fxEchoOut) {
      const delayT = Math.max(0.04, Math.min(3.5, this.state.beatFxBeats * beatSec));
      this.fxDelay.delayTime.setTargetAtTime(delayT, now, 0.03);
      const isSpiral = fxType === 'spiral';
      this.fxDelayFb.gain.setTargetAtTime(isSpiral ? Math.min(0.84, 0.45 + depth * 0.38) : Math.min(0.76, 0.3 + depth * 0.45), now, tau);
      this.fxDelayFilter.frequency.setTargetAtTime(isSpiral ? 2400 : 1400, now, tau);
      this.fxDelayFilter.Q.setTargetAtTime(isSpiral ? 2.4 : 0.8, now, tau);
      this.fxEchoOut.gain.setTargetAtTime(fxOn && (fxType === 'echo' || fxType === 'spiral') ? depth * 0.95 : 0, now, tau);
    }
    if (this.fxReverbOut) {
      this.fxReverbOut.gain.setTargetAtTime(fxOn && fxType === 'reverb' ? depth * 0.95 : 0, now, tau);
    }
    if (this.fxPhaserOut && this.fxPhaserLfo) {
      this.fxPhaserLfo.frequency.setTargetAtTime(1 / Math.max(0.5, this.state.beatFxBeats * 4 * beatSec), now, 0.05);
      this.fxPhaserOut.gain.setTargetAtTime(fxOn && fxType === 'phaser' ? depth * 0.9 : 0, now, tau);
    }
    if (this.fxFlangerOut && this.fxFlangerLfo) {
      this.fxFlangerLfo.frequency.setTargetAtTime(1 / Math.max(0.5, this.state.beatFxBeats * 4 * beatSec), now, 0.05);
      this.fxFlangerOut.gain.setTargetAtTime(fxOn && fxType === 'flanger' ? depth * 0.85 : 0, now, tau);
    }
    if (this.fxGateOut) {
      this.fxGateOut.gain.setTargetAtTime(fxOn && fxType === 'trans_gate' ? depth : 0, now, tau);
    }
  }

  private startTicker(): void {
    if (this.rafId !== null) return;
    const tick = () => {
      const ctx = this.ctx;
      let dirty = false;

      if (ctx) {
        // Real-time BPM-synced Trans Gate LFO modulation
        if (this.state.beatFxOn && this.state.beatFxType === 'trans_gate' && this.fxGateGain) {
          const bpm = this.getReferenceBpm();
          const stepSec = Math.max(0.05, this.state.beatFxBeats * 0.5 * (60 / bpm));
          const phase = (ctx.currentTime / stepSec) % 1;
          const open = phase < 0.48 ? 1.0 : 0.04;
          this.fxGateGain.gain.setTargetAtTime(open, ctx.currentTime, 0.006);
        }

        for (const id of ['A', 'B'] as const) {
          const d = this.state.decks[id];
          if (d.playing && !d.trickActive) {
            const pos = this.getLiveDeckPosition(id);
            if (Math.abs(pos - d.currentTime) > 0.03) {
              this.state.decks[id] = { ...d, currentTime: pos };
              dirty = true;
            }
            if (!d.loop && pos >= d.duration - 0.02 && d.duration > 0) {
              this.pauseDeck(id);
              this.patchDeck(id, { currentTime: d.duration });
              dirty = false;
            }
          }
        }
      }

      if (dirty) this.emit();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  getLiveDeckPosition(id: DeckId): number {
    const rt = this.runtimes[id];
    const d = this.state.decks[id];
    if (!d.playing || !this.ctx || !rt.source) return d.currentTime;
    const rate = this.getPlaybackRate(id);
    const elapsed = (this.ctx.currentTime - rt.startCtxTime) * rate;
    let pos = rt.startOffsetSec + elapsed;
    if (d.loop) {
      const span = Math.max(0.05, d.loop.endSec - d.loop.startSec);
      if (pos >= d.loop.startSec) {
        pos = d.loop.startSec + ((pos - d.loop.startSec) % span);
      }
    }
    return Math.max(0, Math.min(d.duration || pos, pos));
  }

  /** Carrega uma música (decodifica em AudioBuffer para loops e hot cues com latência zero). */
  async loadTrack(
    id: DeckId,
    track: TrackSummary,
    wf: TrackWaveformData | null,
    opts?: { startSec?: number; cueSec?: number }
  ): Promise<void> {
    this.stopDeckSource(id);
    const ctx = this.ensureContext();
    const url = `/api/audio/track/${encodeURIComponent(track.track_id)}`;

    const hotCues = this.buildHotCues(track, wf);
    const startSec = opts?.startSec ?? 0;
    const cueSec = opts?.cueSec ?? startSec;

    this.patchDeck(id, {
      trackId: track.track_id,
      title: track.name,
      bpm: track.bpm,
      musicalKey: track.key,
      duration: track.duration,
      currentTime: startSec,
      cuePoint: cueSec,
      playing: false,
      loading: true,
      loop: null,
      hotCues,
      waveform: wf?.waveform ?? null,
      beats: wf?.beats ?? [],
      sections: track.sections,
      drop: track.drop,
      trickActive: null,
    });

    try {
      let buf = this.bufferCache.get(url);
      if (!buf) {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const arr = await res.arrayBuffer();
        buf = await ctx.decodeAudioData(arr);
        this.bufferCache.set(url, buf);
      }
      // Garante que o usuário não trocou de faixa enquanto decodificava
      if (this.state.decks[id].trackId !== track.track_id) return;
      this.runtimes[id].buffer = buf;
      this.runtimes[id].reverseBuffer = null;
      this.patchDeck(id, {
        duration: buf.duration,
        currentTime: Math.min(startSec, buf.duration),
        cuePoint: Math.min(cueSec, buf.duration),
        loading: false,
      });
    } catch {
      this.patchDeck(id, { loading: false });
    }
  }

  updateDeckWaveform(id: DeckId, trackId: string, wf: TrackWaveformData): void {
    const d = this.state.decks[id];
    if (d.trackId !== trackId) return;
    this.patchDeck(id, {
      waveform: wf.waveform,
      beats: wf.beats,
      sections: wf.sections,
      drop: wf.drop,
    });
  }

  private buildHotCues(track: TrackSummary, wf: TrackWaveformData | null): HotCuePoint[] {
    const beats = wf?.beats ?? [];
    const beatToSec = (b: number) => {
      if (beats.length > 0) {
        const idx = Math.max(0, Math.min(beats.length - 1, Math.round(b)));
        return beats[idx];
      }
      return (b * 60) / Math.max(1, track.bpm);
    };

    const cues: HotCuePoint[] = [];
    const usedBeats = new Set<number>();

    // Prioriza Drop, Highlights e Seções principais (até 8 Hot Cues estilo CDJ)
    if (track.drop !== null) {
      usedBeats.add(track.drop);
      cues.push({
        index: cues.length,
        label: 'DROP',
        beat: track.drop,
        sec: beatToSec(track.drop),
        color: SECTION_COLORS.drop,
      });
    }
    for (const hl of track.highlights ?? []) {
      if (cues.length >= 8) break;
      if (usedBeats.has(hl.start_beat)) continue;
      usedBeats.add(hl.start_beat);
      cues.push({
        index: cues.length,
        label: hl.label === 'buildup_to_drop' ? 'BUILD→DROP' : 'HIGHLIGHT',
        beat: hl.start_beat,
        sec: beatToSec(hl.start_beat),
        color: SECTION_COLORS.highlight,
      });
    }
    for (const sec of track.sections) {
      if (cues.length >= 8) break;
      if (usedBeats.has(sec.start_beat)) continue;
      usedBeats.add(sec.start_beat);
      cues.push({
        index: cues.length,
        label: sec.label.toUpperCase(),
        beat: sec.start_beat,
        sec: beatToSec(sec.start_beat),
        color: SECTION_COLORS[sec.label] ?? '#94a3b8',
      });
    }
    cues.sort((a, b) => a.sec - b.sec);
    return cues.slice(0, 8).map((c, idx) => ({ ...c, index: idx }));
  }

  private stopDeckSource(id: DeckId): void {
    const rt = this.runtimes[id];
    if (rt.trickTimer !== null) {
      window.clearTimeout(rt.trickTimer);
      rt.trickTimer = null;
    }
    if (rt.source) {
      try {
        rt.source.onended = null;
        rt.source.stop();
        rt.source.disconnect();
      } catch {
        // ignore
      }
      rt.source = null;
    }
  }

  private startDeckSource(id: DeckId, offsetSec: number, loop: DeckLoopState | null): void {
    const ctx = this.ensureContext();
    const rt = this.runtimes[id];
    if (!rt.buffer || !rt.graph) return;
    this.stopDeckSource(id);

    // Pausa o player simples da dock para não tocar duas fontes ao mesmo tempo
    if (audioEngine.getState().playing) audioEngine.pause();

    const src = ctx.createBufferSource();
    src.buffer = rt.buffer;
    src.playbackRate.value = this.getPlaybackRate(id);
    if (loop) {
      src.loop = true;
      src.loopStart = Math.max(0, Math.min(rt.buffer.duration - 0.05, loop.startSec));
      src.loopEnd = Math.max(src.loopStart + 0.04, Math.min(rt.buffer.duration, loop.endSec));
    }
    src.connect(rt.graph.input);
    const safeOffset = Math.max(0, Math.min(rt.buffer.duration - 0.01, offsetSec));
    src.start(0, safeOffset);

    rt.source = src;
    rt.startCtxTime = ctx.currentTime;
    rt.startOffsetSec = safeOffset;
  }

  playDeck(id: DeckId): void {
    const rt = this.runtimes[id];
    const d = this.state.decks[id];
    if (!rt.buffer || d.loading) return;
    const startAt = d.currentTime >= d.duration - 0.05 ? 0 : d.currentTime;
    this.startDeckSource(id, startAt, d.loop);
    this.patchDeck(id, { playing: true, currentTime: startAt, trickActive: null });
    this.syncMixerDsp();
  }

  pauseDeck(id: DeckId): void {
    const pos = this.getLiveDeckPosition(id);
    this.runtimes[id].cueHoldActive = false;
    this.stopDeckSource(id);
    this.patchDeck(id, { playing: false, currentTime: pos, trickActive: null });
  }

  togglePlayDeck(id: DeckId): void {
    if (this.state.decks[id].playing) this.pauseDeck(id);
    else this.playDeck(id);
  }

  pauseAll(): void {
    if (this.state.decks.A.playing) this.pauseDeck('A');
    if (this.state.decks.B.playing) this.pauseDeck('B');
  }

  seekDeck(id: DeckId, sec: number): void {
    const d = this.state.decks[id];
    const clamped = Math.max(0, Math.min(d.duration || sec, sec));
    if (d.playing && this.runtimes[id].buffer) {
      const nextLoop = d.loop && (clamped < d.loop.startSec || clamped > d.loop.endSec) ? null : d.loop;
      this.startDeckSource(id, clamped, nextLoop);
      this.patchDeck(id, { currentTime: clamped, loop: nextLoop });
    } else {
      this.patchDeck(id, { currentTime: clamped });
    }
  }

  setCuePoint(id: DeckId, sec?: number): void {
    const pos = sec ?? this.getLiveDeckPosition(id);
    this.patchDeck(id, { cuePoint: Math.max(0, Math.min(this.state.decks[id].duration || pos, pos)) });
  }

  triggerCueDown(id: DeckId): void {
    const d = this.state.decks[id];
    if (!this.runtimes[id].buffer) return;
    if (d.playing) {
      this.pauseDeck(id);
      this.patchDeck(id, { currentTime: d.cuePoint });
      return;
    }
    const pos = this.getLiveDeckPosition(id);
    if (Math.abs(pos - d.cuePoint) > 0.15) {
      this.setCuePoint(id, pos);
      return;
    }
    this.runtimes[id].cueHoldActive = true;
    this.startDeckSource(id, d.cuePoint, null);
    this.patchDeck(id, { playing: true, currentTime: d.cuePoint });
  }

  triggerCueUp(id: DeckId): void {
    if (!this.runtimes[id].cueHoldActive) return;
    this.runtimes[id].cueHoldActive = false;
    this.stopDeckSource(id);
    this.patchDeck(id, { playing: false, currentTime: this.state.decks[id].cuePoint });
  }

  jumpToHotCue(id: DeckId, sec: number): void {
    const d = this.state.decks[id];
    if (!this.runtimes[id].buffer) return;
    const clamped = Math.max(0, Math.min(d.duration - 0.02, sec));
    if (d.playing) {
      this.startDeckSource(id, clamped, null);
      this.patchDeck(id, { currentTime: clamped, loop: null });
    } else {
      this.startDeckSource(id, clamped, null);
      this.patchDeck(id, { playing: true, currentTime: clamped, loop: null });
    }
  }

  beatJump(id: DeckId, deltaBeats: number): void {
    const d = this.state.decks[id];
    const pos = this.getLiveDeckPosition(id);
    const deltaSec = deltaBeats * (60 / Math.max(40, d.bpm));
    this.seekDeck(id, pos + deltaSec);
  }

  /* ---------------- Loops & Slip Roll (Sample-Accurate!) ---------------- */

  setBeatLoop(id: DeckId, beats: number): void {
    const d = this.state.decks[id];
    const rt = this.runtimes[id];
    if (!rt.buffer || d.bpm <= 0) return;

    if (d.loop && !d.loop.isSlipRoll && Math.abs(d.loop.beats - beats) < 0.01) {
      this.clearLoop(id);
      return;
    }

    const pos = this.getLiveDeckPosition(id);
    // Encaixa no beat mais próximo se tivermos a grade
    let startSec = pos;
    if (d.beats.length > 0) {
      let best = pos;
      let minDist = Infinity;
      for (const bt of d.beats) {
        const dist = Math.abs(bt - pos);
        if (dist < minDist) {
          minDist = dist;
          best = bt;
        }
      }
      if (minDist < 0.14) startSec = best;
    }

    const span = beats * (60 / d.bpm);
    const endSec = Math.min(rt.buffer.duration - 0.01, startSec + span);
    if (endSec - startSec < 0.05) return;

    const loop: DeckLoopState = { startSec, endSec, beats, isSlipRoll: false };
    if (d.playing) {
      this.startDeckSource(id, pos >= startSec && pos < endSec ? pos : startSec, loop);
    }
    this.patchDeck(id, { loop });
  }

  halveLoop(id: DeckId): void {
    const lp = this.state.decks[id].loop;
    if (!lp || lp.beats <= 0.125) return;
    const nextBeats = lp.beats / 2;
    const span = nextBeats * (60 / Math.max(40, this.state.decks[id].bpm));
    const nextLoop: DeckLoopState = {
      startSec: lp.startSec,
      endSec: lp.startSec + span,
      beats: nextBeats,
      isSlipRoll: lp.isSlipRoll,
    };
    const pos = this.getLiveDeckPosition(id);
    if (this.state.decks[id].playing) {
      const clamped = pos >= nextLoop.startSec && pos < nextLoop.endSec ? pos : nextLoop.startSec;
      this.startDeckSource(id, clamped, nextLoop);
    }
    this.patchDeck(id, { loop: nextLoop });
  }

  doubleLoop(id: DeckId): void {
    const d = this.state.decks[id];
    const lp = d.loop;
    if (!lp || lp.beats >= 32) return;
    const nextBeats = lp.beats * 2;
    const span = nextBeats * (60 / Math.max(40, d.bpm));
    const nextLoop: DeckLoopState = {
      startSec: lp.startSec,
      endSec: Math.min(d.duration - 0.01, lp.startSec + span),
      beats: nextBeats,
      isSlipRoll: lp.isSlipRoll,
    };
    if (d.playing) {
      this.startDeckSource(id, this.getLiveDeckPosition(id), nextLoop);
    }
    this.patchDeck(id, { loop: nextLoop });
  }

  clearLoop(id: DeckId): void {
    const d = this.state.decks[id];
    if (!d.loop) return;
    const pos = this.getLiveDeckPosition(id);
    if (d.playing) {
      this.startDeckSource(id, pos, null);
    }
    this.patchDeck(id, { loop: null, currentTime: pos });
  }

  /** Segure para travar Slip Roll (loop ultra-curto); ao soltar, volta exatamente no tempo onde a música estaria! */
  startSlipRoll(id: DeckId, beats: number): void {
    const d = this.state.decks[id];
    const rt = this.runtimes[id];
    if (!rt.buffer || !d.playing || !this.ctx) return;

    const pos = this.getLiveDeckPosition(id);
    rt.slipOriginSec = pos;
    rt.slipStartCtxTime = this.ctx.currentTime;

    const span = Math.max(0.05, beats * (60 / Math.max(40, d.bpm)));
    const endSec = Math.min(rt.buffer.duration - 0.01, pos + span);
    const loop: DeckLoopState = { startSec: pos, endSec, beats, isSlipRoll: true };
    this.startDeckSource(id, pos, loop);
    this.patchDeck(id, { loop });
  }

  stopSlipRoll(id: DeckId): void {
    const d = this.state.decks[id];
    const rt = this.runtimes[id];
    if (!d.loop?.isSlipRoll || !this.ctx) return;
    const elapsed = (this.ctx.currentTime - rt.slipStartCtxTime) * this.getPlaybackRate(id);
    const targetSec = Math.min(d.duration - 0.02, rt.slipOriginSec + elapsed);
    if (d.playing) {
      this.startDeckSource(id, targetSec, null);
    }
    this.patchDeck(id, { loop: null, currentTime: targetSec });
  }

  /* ---------------- Turntable Tricks: Backspin & Vinyl Brake ---------------- */

  triggerBackspin(id: DeckId): void {
    const rt = this.runtimes[id];
    if (!rt.buffer || !rt.graph) return;
    const ctx = this.ensureContext();
    const pos = this.getLiveDeckPosition(id);
    this.stopDeckSource(id);

    if (!rt.reverseBuffer) {
      rt.reverseBuffer = buildReverseBuffer(ctx, rt.buffer);
    }

    const src = ctx.createBufferSource();
    src.buffer = rt.reverseBuffer;
    const now = ctx.currentTime;
    const dur = 0.65;
    src.playbackRate.setValueAtTime(0.85, now);
    src.playbackRate.exponentialRampToValueAtTime(4.8, now + dur);

    const env = ctx.createGain();
    env.gain.setValueAtTime(1.0, now);
    env.gain.setValueAtTime(1.0, now + dur * 0.72);
    env.gain.exponentialRampToValueAtTime(0.001, now + dur);

    src.connect(env);
    env.connect(rt.graph.input);
    const revOffset = Math.max(0, Math.min(rt.reverseBuffer.duration - 0.05, rt.reverseBuffer.duration - pos));
    src.start(now, revOffset, dur);
    rt.source = src;
    this.patchDeck(id, { playing: true, trickActive: 'backspin', loop: null });

    rt.trickTimer = window.setTimeout(() => {
      this.stopDeckSource(id);
      this.patchDeck(id, { playing: false, trickActive: null, currentTime: Math.max(0, pos - 1.4) });
    }, dur * 1000 + 25);
  }

  triggerVinylBrake(id: DeckId): void {
    const rt = this.runtimes[id];
    const d = this.state.decks[id];
    if (!rt.buffer || !rt.graph) return;
    const ctx = this.ensureContext();
    const pos = this.getLiveDeckPosition(id);
    if (!d.playing) this.startDeckSource(id, pos, null);
    if (!rt.source) return;

    const now = ctx.currentTime;
    const dur = 0.78;
    rt.source.playbackRate.cancelScheduledValues(now);
    rt.source.playbackRate.setValueAtTime(this.getPlaybackRate(id), now);
    rt.source.playbackRate.exponentialRampToValueAtTime(0.04, now + dur);
    this.patchDeck(id, { trickActive: 'brake', loop: null });

    rt.trickTimer = window.setTimeout(() => {
      this.stopDeckSource(id);
      this.patchDeck(id, { playing: false, trickActive: null, currentTime: Math.min(d.duration, pos + 0.35) });
    }, dur * 1000 + 20);
  }

  /* ---------------- Sampler DJ One-Shots (Noise Riser + Sub Drop 808) ---------------- */

  triggerNoiseRiser(beats = 4): void {
    const ctx = this.ensureContext();
    if (!this.noiseBuf || !this.masterGain) return;
    const bpm = this.getReferenceBpm();
    const dur = Math.max(0.8, Math.min(8.0, beats * (60 / bpm)));
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    src.loop = true;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 3.2;
    bp.frequency.setValueAtTime(260, now);
    bp.frequency.exponentialRampToValueAtTime(8400, now + dur);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.exponentialRampToValueAtTime(0.36, now + dur * 0.94);
    g.gain.linearRampToValueAtTime(0.0001, now + dur);

    src.connect(bp);
    bp.connect(g);
    g.connect(this.masterGain);
    src.start(now);
    src.stop(now + dur + 0.04);
  }

  triggerSubDrop(): void {
    const ctx = this.ensureContext();
    if (!this.masterGain) return;
    const now = ctx.currentTime;
    const dur = 1.45;

    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(96, now);
    osc.frequency.exponentialRampToValueAtTime(34, now + 0.55);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.55, now + 0.01);
    g.gain.exponentialRampToValueAtTime(0.001, now + dur);

    osc.connect(g);
    g.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.04);
  }

  /* ---------------- Pitch, Sync, Mixer Controls ---------------- */

  setPitchPct(id: DeckId, pct: number): void {
    const clamped = Math.max(-12, Math.min(12, Math.round(pct * 10) / 10));
    const pos = this.getLiveDeckPosition(id);
    const rt = this.runtimes[id];
    if (rt.source && this.ctx) {
      rt.startOffsetSec = pos;
      rt.startCtxTime = this.ctx.currentTime;
      rt.source.playbackRate.setTargetAtTime(1 + clamped / 100, this.ctx.currentTime, 0.01);
    }
    this.patchDeck(id, { pitchPct: clamped, currentTime: pos });
    this.syncMixerDsp();
  }

  syncDeckToOther(id: DeckId): void {
    const other: DeckId = id === 'A' ? 'B' : 'A';
    const d = this.state.decks[id];
    const targetBpm = this.getEffectiveBpm(other);
    if (d.bpm <= 0 || targetBpm <= 0) return;
    let ratio = targetBpm / d.bpm;
    // Considera half/double time se necessário
    if (ratio > 1.45) ratio /= 2;
    if (ratio < 0.68) ratio *= 2;
    const pct = (ratio - 1) * 100;
    this.setPitchPct(id, pct);
  }

  setMasterDeck(id: DeckId): void {
    this.patchState({ masterDeck: id });
    this.syncMixerDsp();
  }

  setDeckFader(id: DeckId, val: number): void {
    this.patchDeck(id, { fader: Math.max(0, Math.min(1, val)) });
    this.syncMixerDsp();
  }

  setDeckEq(id: DeckId, band: 'low' | 'mid' | 'high', val: number): void {
    const v = Math.max(-1, Math.min(1, val));
    if (band === 'low') this.patchDeck(id, { eqLow: v });
    if (band === 'mid') this.patchDeck(id, { eqMid: v });
    if (band === 'high') this.patchDeck(id, { eqHigh: v });
    this.syncMixerDsp();
  }

  toggleDeckKill(id: DeckId, band: 'low' | 'mid' | 'high'): void {
    const d = this.state.decks[id];
    if (band === 'low') this.patchDeck(id, { killLow: !d.killLow });
    if (band === 'mid') this.patchDeck(id, { killMid: !d.killMid });
    if (band === 'high') this.patchDeck(id, { killHigh: !d.killHigh });
    this.syncMixerDsp();
  }

  setDeckColorKnob(id: DeckId, val: number): void {
    this.ensureContext();
    this.patchDeck(id, { colorKnob: Math.max(-1, Math.min(1, val)) });
    this.syncMixerDsp();
  }

  setColorFxType(kind: ColorFxType): void {
    this.patchState({ colorFxType: kind });
    this.syncMixerDsp();
  }

  setCrossfader(val: number): void {
    if (this.autoFadeRaf !== null) {
      cancelAnimationFrame(this.autoFadeRaf);
      this.autoFadeRaf = null;
    }
    this.patchState({ crossfader: Math.max(-1, Math.min(1, val)), autoFading: false });
    this.syncMixerDsp();
  }

  setCrossfaderCurve(curve: CrossfaderCurve): void {
    this.patchState({ crossfaderCurve: curve });
    this.syncMixerDsp();
  }

  autoFadeTo(target: -1 | 1, durationSec = 4.5): void {
    if (this.autoFadeRaf !== null) cancelAnimationFrame(this.autoFadeRaf);
    const startVal = this.state.crossfader;
    const startMs = performance.now();
    this.patchState({ autoFading: true });

    const step = (nowMs: number) => {
      const u = Math.min(1, (nowMs - startMs) / (durationSec * 1000));
      const eased = 0.5 - 0.5 * Math.cos(Math.PI * u);
      const val = startVal + (target - startVal) * eased;
      this.state = { ...this.state, crossfader: val, autoFading: u < 1 };
      this.syncMixerDsp();
      this.emit();
      if (u < 1) {
        this.autoFadeRaf = requestAnimationFrame(step);
      } else {
        this.autoFadeRaf = null;
      }
    };
    this.autoFadeRaf = requestAnimationFrame(step);
  }

  setBeatFxType(kind: BeatFxType): void {
    this.patchState({ beatFxType: kind });
    this.syncMixerDsp();
  }

  setBeatFxTarget(target: BeatFxTarget): void {
    this.patchState({ beatFxTarget: target });
    this.syncMixerDsp();
  }

  setBeatFxBeats(beats: number): void {
    this.patchState({ beatFxBeats: beats });
    this.syncMixerDsp();
  }

  setBeatFxDepth(depth: number): void {
    this.patchState({ beatFxDepth: Math.max(0, Math.min(1, depth)) });
    this.syncMixerDsp();
  }

  toggleBeatFx(): void {
    this.ensureContext();
    this.patchState({ beatFxOn: !this.state.beatFxOn });
    this.syncMixerDsp();
  }

  setMasterVolume(vol: number): void {
    this.patchState({ masterVolume: Math.max(0, Math.min(1, vol)) });
    this.syncMixerDsp();
  }

  resetDeckEq(id: DeckId): void {
    this.patchDeck(id, {
      eqLow: 0,
      eqMid: 0,
      eqHigh: 0,
      killLow: false,
      killMid: false,
      killHigh: false,
      colorKnob: 0,
    });
    this.syncMixerDsp();
  }

  /** Níveis RMS em tempo real para os VU meters da mesa (Deck A, Deck B, Master L/R). */
  sampleMeters(): { deckA: number; deckB: number; masterL: number; masterR: number } {
    const rmsFrom = (an: AnalyserNode | null, buf: Float32Array<ArrayBuffer>): number => {
      if (!an) return 0;
      an.getFloatTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      return Math.min(1, Math.sqrt(sum / buf.length) * 3.1);
    };

    const gA = this.runtimes.A.graph;
    const gB = this.runtimes.B.graph;
    return {
      deckA: this.state.decks.A.playing && gA ? rmsFrom(gA.analyser, gA.timeBuf) : 0,
      deckB: this.state.decks.B.playing && gB ? rmsFrom(gB.analyser, gB.timeBuf) : 0,
      masterL: rmsFrom(this.masterAnalyserL, this.masterBufL),
      masterR: rmsFrom(this.masterAnalyserR, this.masterBufR),
    };
  }
}

export const djConsole = new DualDeckDjConsole();

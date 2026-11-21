/** Motor de áudio Web Audio API em tempo real com analisador FFT + medidor estéreo L/R VU. */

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
}

export interface PlayerState {
  meta: AudioSourceMeta | null;
  playing: boolean;
  loading: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  loop: boolean;
}

type Listener = (state: PlayerState) => void;

class StudioAudioEngine {
  private audio: HTMLAudioElement;
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private analyserL: AnalyserNode | null = null;
  private analyserR: AnalyserNode | null = null;
  private sourceNode: MediaElementAudioSourceNode | null = null;
  private freqBins: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(64));
  private timeL: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));
  private timeR: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(256 * 4));
  private listeners = new Set<Listener>();
  private rafId: number | null = null;

  private state: PlayerState = {
    meta: null,
    playing: false,
    loading: false,
    currentTime: 0,
    duration: 0,
    volume: 0.9,
    loop: false,
  };

  constructor() {
    this.audio = new Audio();
    this.audio.crossOrigin = 'anonymous';
    this.audio.preload = 'metadata';
    this.audio.volume = this.state.volume;

    this.audio.addEventListener('loadedmetadata', () => {
      this.patch({ duration: Number.isFinite(this.audio.duration) ? this.audio.duration : 0, loading: false });
    });
    this.audio.addEventListener('play', () => {
      this.patch({ playing: true, loading: false });
      this.startTicker();
    });
    this.audio.addEventListener('pause', () => {
      this.patch({ playing: false });
      this.stopTicker();
    });
    this.audio.addEventListener('ended', () => {
      this.patch({ playing: false, currentTime: this.audio.duration || 0 });
      this.stopTicker();
    });
    this.audio.addEventListener('timeupdate', () => {
      this.patch({ currentTime: this.audio.currentTime });
    });
    this.audio.addEventListener('error', () => {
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
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    try {
      this.ctx = new AudioCtx();
      this.sourceNode = this.ctx.createMediaElementSource(this.audio);

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.78;
      this.freqBins = new Uint8Array(new ArrayBuffer(this.analyser.frequencyBinCount));

      const splitter = this.ctx.createChannelSplitter(2);
      this.analyserL = this.ctx.createAnalyser();
      this.analyserR = this.ctx.createAnalyser();
      this.analyserL.fftSize = 256;
      this.analyserR.fftSize = 256;
      this.timeL = new Float32Array(new ArrayBuffer(256 * 4));
      this.timeR = new Float32Array(new ArrayBuffer(256 * 4));

      this.sourceNode.connect(this.analyser);
      this.sourceNode.connect(splitter);
      splitter.connect(this.analyserL, 0);
      splitter.connect(this.analyserR, 1);
      this.analyser.connect(this.ctx.destination);
    } catch {
      // Fallback: continua tocando diretamente pelo HTMLAudioElement
    }
  }

  private startTicker(): void {
    if (this.rafId !== null) return;
    const tick = () => {
      if (this.state.playing) {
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

  async loadAndPlay(meta: AudioSourceMeta, startAtSec = 0): Promise<void> {
    this.ensureWebAudio();
    const sameUrl = this.state.meta?.url === meta.url;
    if (!sameUrl) {
      this.audio.pause();
      this.audio.src = meta.url;
      this.audio.load();
      this.patch({ meta, loading: true, currentTime: startAtSec, duration: 0 });
    } else {
      this.patch({ meta });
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
    try {
      await this.audio.play();
    } catch {
      this.patch({ playing: false, loading: false });
    }
  }

  async togglePlay(): Promise<void> {
    if (!this.state.meta) return;
    this.ensureWebAudio();
    if (this.audio.paused) {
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
    this.audio.pause();
  }

  seek(seconds: number): void {
    if (!this.state.meta) return;
    const clamped = Math.max(0, Math.min(seconds, this.audio.duration || seconds));
    this.audio.currentTime = clamped;
    this.patch({ currentTime: clamped });
  }

  setVolume(vol: number): void {
    const clamped = Math.max(0, Math.min(1, vol));
    this.audio.volume = clamped;
    this.patch({ volume: clamped });
  }

  toggleLoop(): void {
    const next = !this.state.loop;
    this.audio.loop = next;
    this.patch({ loop: next });
  }

  /** Retorna espectro FFT normalizado [0..1] (barCount barras) e níveis estéreo L/R RMS [0..1]. */
  sampleMeter(barCount = 36): { bars: number[]; rmsL: number; rmsR: number } {
    const bars = new Array<number>(barCount).fill(0);
    if (!this.analyser || !this.state.playing) {
      return { bars, rmsL: 0, rmsR: 0 };
    }
    this.analyser.getByteFrequencyData(this.freqBins);
    // Distribuição logarítmica para dar destaque musical a graves/médios/agudos
    const maxBin = this.freqBins.length - 1;
    for (let i = 0; i < barCount; i++) {
      const t0 = Math.pow(i / barCount, 1.55);
      const t1 = Math.pow((i + 1) / barCount, 1.55);
      const b0 = Math.min(maxBin, Math.floor(t0 * maxBin));
      const b1 = Math.min(maxBin, Math.max(b0 + 1, Math.ceil(t1 * maxBin)));
      let sum = 0;
      for (let b = b0; b < b1; b++) sum += this.freqBins[b];
      bars[i] = sum / ((b1 - b0) * 255);
    }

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
      rmsL = Math.min(1, Math.sqrt(sL / this.timeL.length) * 2.6);
      rmsR = Math.min(1, Math.sqrt(sR / this.timeR.length) * 2.6);
    }
    return { bars, rmsL, rmsR };
  }
}

export const audioEngine = new StudioAudioEngine();

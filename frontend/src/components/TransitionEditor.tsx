import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Waves,
} from 'lucide-react';
import type {
  AutomationCurves,
  MixPlanData,
  PlanTransition,
  RampCurve,
  StemMode,
  TransitionAudition,
  TransitionStyle,
} from '../types/studio';
import { TRANSITION_STYLE_META, camelotStyle } from '../utils/music';

type CurveKey =
  | 'gain_a'
  | 'gain_b'
  | 'eq_a_low'
  | 'eq_b_low'
  | 'eq_a_mid'
  | 'eq_b_mid'
  | 'eq_a_high'
  | 'eq_b_high'
  | 'filter_a_knob'
  | 'filter_b_knob';

const CURVE_DEFS: {
  key: CurveKey;
  label: string;
  color: string;
  dashed?: boolean;
  bipolar?: boolean;
  defaultOn: boolean;
}[] = [
  { key: 'gain_a', label: 'Fader A', color: '#22d3ee', defaultOn: true },
  { key: 'gain_b', label: 'Fader B', color: '#fb7185', defaultOn: true },
  { key: 'eq_a_low', label: 'EQ Low A', color: '#34d399', dashed: true, defaultOn: true },
  { key: 'eq_b_low', label: 'EQ Low B', color: '#a78bfa', dashed: true, defaultOn: true },
  { key: 'eq_a_mid', label: 'EQ Mid A', color: '#7dd3fc', defaultOn: false },
  { key: 'eq_b_mid', label: 'EQ Mid B', color: '#fda4af', defaultOn: false },
  { key: 'eq_a_high', label: 'EQ High A', color: '#bae6fd', defaultOn: false },
  { key: 'eq_b_high', label: 'EQ High B', color: '#fed7aa', defaultOn: false },
  { key: 'filter_a_knob', label: 'Filter A', color: '#fbbf24', bipolar: true, defaultOn: true },
  { key: 'filter_b_knob', label: 'Filter B', color: '#f97316', bipolar: true, defaultOn: true },
];

interface TransitionEditorProps {
  plan: MixPlanData | null;
  selectedIndex: number;
  onSelectIndex: (idx: number) => void;
  onUpdateTransition: (idx: number, patch: Record<string, unknown>) => Promise<void>;
  onOptimize: (idx: number, steps: number, style?: TransitionStyle) => Promise<void>;
  onAudition: (idx: number) => Promise<TransitionAudition | null>;
  playingUrl: string | null;
  playheadSec: number;
}

export function TransitionEditor({
  plan,
  selectedIndex,
  onSelectIndex,
  onUpdateTransition,
  onOptimize,
  onAudition,
  playingUrl,
  playheadSec,
}: TransitionEditorProps) {
  const tr: PlanTransition | null = plan?.transitions[selectedIndex] ?? null;

  const [visible, setVisible] = useState<Record<CurveKey, boolean>>(() => {
    const init = {} as Record<CurveKey, boolean>;
    CURVE_DEFS.forEach((c) => (init[c.key] = c.defaultOn));
    return init;
  });
  const [editKey, setEditKey] = useState<CurveKey>('eq_a_low');
  const [draftCurves, setDraftCurves] = useState<AutomationCurves | null>(null);
  const [optimizing, setOptimizing] = useState(false);
  const [auditioning, setAuditioning] = useState(false);
  const [saving, setSaving] = useState(false);
  const [ddspSteps, setDdspSteps] = useState(120);

  const curveCanvasRef = useRef<HTMLCanvasElement>(null);
  const specCanvasRef = useRef<HTMLCanvasElement>(null);
  const drawingRef = useRef(false);
  const lastIdxRef = useRef<number | null>(null);
  const lastValRef = useRef<number | null>(null);

  useEffect(() => {
    setDraftCurves(tr ? structuredClone(tr.curves) : null);
  }, [tr?.from_id, tr?.to_id, tr?.curves]);

  const activeCurves = draftCurves ?? tr?.curves ?? null;

  // Normalized transition playhead u in [0, 1] if currently playing this transition's audition
  const trPlayheadU = useMemo(() => {
    if (!tr?.audition || !playingUrl || playingUrl !== tr.audition.audio_url) return null;
    const { transition_start_sec, transition_end_sec } = tr.audition;
    const dur = Math.max(0.05, transition_end_sec - transition_start_sec);
    if (playheadSec < transition_start_sec || playheadSec > transition_end_sec) return null;
    return (playheadSec - transition_start_sec) / dur;
  }, [tr?.audition, playingUrl, playheadSec]);

  // Draw Interactive Curves Canvas
  useEffect(() => {
    const canvas = curveCanvasRef.current;
    if (!canvas || !activeCurves || !tr) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padL = 42;
    const padR = 16;
    const padT = 18;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const yMin = -1.0;
    const yMax = 1.25;
    const valToY = (v: number) => padT + ((yMax - v) / (yMax - yMin)) * plotH;
    const uToX = (u: number) => padL + u * plotW;

    // Background
    ctx.fillStyle = '#080c15';
    ctx.fillRect(0, 0, w, h);

    // Subtle negative zone shading (for Filter LPF < 0)
    const yZero = valToY(0);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
    ctx.fillRect(padL, yZero, plotW, padT + plotH - yZero);

    // Horizontal grid lines
    const yTicks = [1.0, 0.5, 0.0, -0.5, -1.0];
    ctx.font = '500 10px "SF Mono", ui-monospace, monospace';
    for (const tv of yTicks) {
      const y = valToY(tv);
      ctx.strokeStyle = tv === 0 ? 'rgba(255,255,255,0.16)' : tv === 1 ? 'rgba(52,211,153,0.18)' : 'rgba(255,255,255,0.05)';
      ctx.lineWidth = tv === 0 ? 1.2 : 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = tv === 1 ? '#6ee7b7' : '#64748b';
      ctx.textAlign = 'right';
      ctx.fillText(tv.toFixed(1), padL - 7, y + 3.5);
    }

    // Vertical beat grid
    const nBeats = tr.beats;
    const step = nBeats <= 12 ? 1 : nBeats <= 24 ? 2 : 4;
    for (let b = 0; b <= nBeats; b += step) {
      const x = uToX(b / nBeats);
      const isBar = b % 4 === 0;
      ctx.strokeStyle = isBar ? 'rgba(255,255,255,0.11)' : 'rgba(255,255,255,0.035)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      if (isBar) {
        ctx.fillStyle = '#64748b';
        ctx.textAlign = 'center';
        ctx.fillText(`B${b}`, x, h - 8);
      }
    }

    // Draw each visible curve
    const uArr = activeCurves.u;
    for (const def of CURVE_DEFS) {
      if (!visible[def.key] && editKey !== def.key) continue;
      const arr = activeCurves[def.key];
      const isEditing = editKey === def.key;

      ctx.save();
      ctx.strokeStyle = def.color;
      ctx.lineWidth = isEditing ? 3 : 1.75;
      ctx.globalAlpha = isEditing ? 1 : 0.72;
      if (def.dashed) ctx.setLineDash([6, 4]);
      if (isEditing) {
        ctx.shadowColor = def.color;
        ctx.shadowBlur = 10;
      }

      ctx.beginPath();
      for (let i = 0; i < uArr.length; i++) {
        const x = uToX(uArr[i]);
        const y = valToY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Draw draggable nodes on the active editable curve
      if (isEditing) {
        for (let i = 0; i < uArr.length; i += 2) {
          const x = uToX(uArr[i]);
          const y = valToY(arr[i]);
          ctx.fillStyle = '#090d16';
          ctx.strokeStyle = def.color;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(x, y, 3.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    // Active playhead overlay synced to audition audio
    if (trPlayheadU !== null) {
      const px = uToX(trPlayheadU);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.shadowColor = '#ffffff';
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
  }, [activeCurves, tr, visible, editKey, trPlayheadU]);

  // Draw Mel-Spectrogram Canvas when audition is ready
  useEffect(() => {
    const canvas = specCanvasRef.current;
    const mel = tr?.audition?.mel_spectrogram;
    if (!canvas || !mel || mel.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const nMels = mel.length;
    const nCols = mel[0].length;
    const cw = w / nCols;
    const ch = h / nMels;

    // Magma-inspired cyber colormap
    const magmaColor = (v: number): string => {
      if (v < 0.22) {
        const t = v / 0.22;
        return `rgb(${Math.round(8 + t * 38)}, ${Math.round(10 + t * 14)}, ${Math.round(24 + t * 65)})`;
      }
      if (v < 0.55) {
        const t = (v - 0.22) / 0.33;
        return `rgb(${Math.round(46 + t * 135)}, ${Math.round(24 + t * 30)}, ${Math.round(89 + t * 48)})`;
      }
      if (v < 0.82) {
        const t = (v - 0.55) / 0.27;
        return `rgb(${Math.round(181 + t * 70)}, ${Math.round(54 + t * 90)}, ${Math.round(137 - t * 65)})`;
      }
      const t = (v - 0.82) / 0.18;
      return `rgb(${Math.round(251 + t * 4)}, ${Math.round(144 + t * 105)}, ${Math.round(72 + t * 145)})`;
    };

    for (let m = 0; m < nMels; m++) {
      const row = mel[m];
      const y = h - (m + 1) * ch;
      for (let c = 0; c < nCols; c++) {
        ctx.fillStyle = magmaColor(row[c]);
        ctx.fillRect(c * cw, y, Math.ceil(cw) + 0.5, Math.ceil(ch) + 0.5);
      }
    }

    if (trPlayheadU !== null) {
      const px = trPlayheadU * w;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
  }, [tr?.audition?.mel_spectrogram, trPlayheadU]);

  if (!plan || plan.transitions.length === 0 || !tr || !activeCurves) {
    return (
      <div className="h-full flex flex-col items-center justify-center text-center p-10">
        <div className="w-16 h-16 rounded-2xl bg-violet-500/15 border border-violet-400/25 flex items-center justify-center mb-4">
          <Sliders className="w-7 h-7 text-violet-300" />
        </div>
        <h3 className="text-base font-semibold text-white">Nenhuma transição ativa</h3>
        <p className="text-xs text-slate-400 max-w-md mt-1.5 leading-relaxed">
          Importe pelo menos 2 músicas e clique em <strong className="text-cyan-300">AutoMix AI</strong> na barra superior para gerar transições otimizadas com DDSP e editá-las curva a curva aqui.
        </p>
      </div>
    );
  }

  const editDef = CURVE_DEFS.find((d) => d.key === editKey)!;

  const paintCurveAtPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = curveCanvasRef.current;
    if (!canvas || !draftCurves) return;
    const rect = canvas.getBoundingClientRect();
    const padL = 42;
    const padR = 16;
    const padT = 18;
    const padB = 26;
    const plotW = rect.width - padL - padR;
    const plotH = rect.height - padT - padB;

    const uNorm = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / plotW));
    const yNorm = Math.max(0, Math.min(1, (e.clientY - rect.top - padT) / plotH));
    const rawVal = 1.25 - yNorm * 2.25;
    const minClamp = editDef.bipolar ? -1.0 : 0.0;
    const maxClamp = editDef.bipolar ? 1.0 : 1.2;
    const val = Math.round(Math.max(minClamp, Math.min(maxClamp, rawVal)) * 1000) / 1000;

    const n = draftCurves.u.length;
    const idx = Math.max(0, Math.min(n - 1, Math.round(uNorm * (n - 1))));

    setDraftCurves((prev) => {
      if (!prev) return prev;
      const nextArr = [...prev[editKey]];
      if (lastIdxRef.current !== null && lastValRef.current !== null && lastIdxRef.current !== idx) {
        const i0 = lastIdxRef.current;
        const v0 = lastValRef.current;
        const lo = Math.min(i0, idx);
        const hi = Math.max(i0, idx);
        for (let k = lo; k <= hi; k++) {
          const t = (k - i0) / (idx - i0);
          nextArr[k] = Math.round((v0 + (val - v0) * t) * 1000) / 1000;
        }
      } else {
        nextArr[idx] = val;
      }
      lastIdxRef.current = idx;
      lastValRef.current = val;
      return { ...prev, [editKey]: nextArr };
    });
  };

  const commitDraftCurves = async () => {
    if (!draftCurves) return;
    setSaving(true);
    try {
      await onUpdateTransition(selectedIndex, { curves: draftCurves });
    } finally {
      setSaving(false);
    }
  };

  const handleStyleChange = async (style: TransitionStyle) => {
    setSaving(true);
    try {
      await onUpdateTransition(selectedIndex, { style });
    } finally {
      setSaving(false);
    }
  };

  const handleOptimize = async () => {
    setOptimizing(true);
    try {
      await onOptimize(selectedIndex, ddspSteps, tr.style);
    } finally {
      setOptimizing(false);
    }
  };

  const handleAudition = async () => {
    setAuditioning(true);
    try {
      await onAudition(selectedIndex);
    } finally {
      setAuditioning(false);
    }
  };

  const csA = camelotStyle(tr.key_a);
  const csB = camelotStyle(tr.key_b);
  const impPct = tr.metrics.ddsp_improvement_pct ?? 0;
  const bassClash = tr.metrics.ddsp_bass_clash ?? 0;
  const vocalOverlap = tr.metrics.vocal_overlap ?? 0;

  return (
    <div className="h-full overflow-y-auto p-5 space-y-4">
      {/* Transition Switcher Bar */}
      <div className="flex items-center gap-2 overflow-x-auto pb-1">
        {plan.transitions.map((item, idx) => {
          const active = idx === selectedIndex;
          const m = TRANSITION_STYLE_META[item.style];
          return (
            <button
              key={`${item.from_id}-${item.to_id}`}
              onClick={() => onSelectIndex(idx)}
              className={`shrink-0 flex items-center gap-2 px-3 py-2 rounded-xl border text-left transition cursor-pointer ${
                active
                  ? 'bg-gradient-to-r from-violet-500/20 to-cyan-500/15 border-violet-400/50 shadow-[0_0_20px_rgba(167,139,250,0.18)]'
                  : 'bg-[#0e1320] hover:bg-[#141b2c] border-white/[0.06]'
              }`}
            >
              <span className="text-[10px] font-mono-studio font-bold text-slate-400">#{idx + 1}</span>
              <div>
                <div className="flex items-center gap-1.5 text-xs font-medium text-white">
                  <span className="max-w-[110px] truncate text-cyan-200">{item.from_name}</span>
                  <ArrowRight className="w-3 h-3 text-slate-500 shrink-0" />
                  <span className="max-w-[110px] truncate text-rose-200">{item.to_name}</span>
                </div>
                <div className="flex items-center gap-2 mt-0.5 text-[10px] font-mono-studio">
                  <span style={{ color: m.color }}>{m.short}</span>
                  <span className="text-slate-500">{item.beats}B</span>
                  <span className="text-emerald-300">
                    {(item.metrics.ddsp_improvement_pct ?? 0) >= 0 ? '+' : ''}
                    {(item.metrics.ddsp_improvement_pct ?? 0).toFixed(0)}%
                  </span>
                </div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-12 gap-4">
        {/* Left Controls Column (4 cols) */}
        <div className="col-span-12 xl:col-span-4 space-y-4">
          {/* Deck A -> B Summary Card */}
          <div className="studio-panel rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <span className="text-[10px] font-mono-studio text-cyan-300 uppercase">Saindo · Deck A</span>
                <p className="text-xs font-semibold text-white truncate">{tr.from_name}</p>
                <div className="flex items-center gap-1.5 mt-1">
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-mono-studio font-bold" style={{ background: csA.bg, color: csA.text }}>
                    {tr.key_a}
                  </span>
                  <span className="text-[11px] font-mono-studio text-slate-300">{tr.bpm_a.toFixed(1)} BPM</span>
                </div>
              </div>
              <ArrowRight className="w-4 h-4 text-slate-500 shrink-0" />
              <div className="min-w-0 text-right">
                <span className="text-[10px] font-mono-studio text-rose-300 uppercase">Entrando · Deck B</span>
                <p className="text-xs font-semibold text-white truncate">{tr.to_name}</p>
                <div className="flex items-center justify-end gap-1.5 mt-1">
                  <span className="text-[11px] font-mono-studio text-slate-300">{tr.bpm_b.toFixed(1)} BPM</span>
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-mono-studio font-bold" style={{ background: csB.bg, color: csB.text }}>
                    {tr.key_b}
                  </span>
                </div>
              </div>
            </div>

            <div className="pt-2.5 border-t border-white/[0.06] grid grid-cols-2 gap-2">
              <button
                onClick={() => void handleAudition()}
                disabled={auditioning}
                className="flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-xl text-xs font-semibold text-[#041418] bg-gradient-to-r from-cyan-300 to-emerald-300 hover:brightness-110 disabled:opacity-50 shadow-[0_0_20px_rgba(34,211,238,0.25)] transition cursor-pointer"
              >
                {auditioning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                <span>{auditioning ? 'Renderizando...' : 'Ouvir Virada'}</span>
              </button>

              <button
                onClick={() => void handleOptimize()}
                disabled={optimizing}
                className="flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-xl text-xs font-semibold text-violet-100 bg-violet-500/25 hover:bg-violet-500/35 border border-violet-400/40 disabled:opacity-50 transition cursor-pointer"
              >
                {optimizing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5 text-violet-300" />}
                <span>{optimizing ? 'Otimizando...' : 'Otimizar DDSP'}</span>
              </button>
            </div>
          </div>

          {/* Style, Duration, Tempo Ramp & Stems */}
          <div className="studio-panel rounded-2xl p-4 space-y-4">
            <div>
              <label className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Estilo de Transição
              </label>
              <div className="mt-2 grid grid-cols-2 gap-1.5">
                {(Object.keys(TRANSITION_STYLE_META) as TransitionStyle[]).map((st) => {
                  const meta = TRANSITION_STYLE_META[st];
                  const active = tr.style === st;
                  return (
                    <button
                      key={st}
                      onClick={() => void handleStyleChange(st)}
                      className={`px-2.5 py-2 rounded-xl border text-left transition cursor-pointer ${
                        active
                          ? 'bg-white/[0.09] border-white/25'
                          : 'bg-[#0b0f1a] hover:bg-white/[0.04] border-white/[0.05]'
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: meta.color }} />
                        <span className="text-[11px] font-semibold text-slate-100">{meta.title}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
              <p className="mt-2 text-[11px] text-slate-400 leading-relaxed">
                {TRANSITION_STYLE_META[tr.style].desc}
              </p>
            </div>

            {/* Beats & Tempo Ramp */}
            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-white/[0.06]">
              <div>
                <label className="text-[10px] font-mono-studio uppercase text-slate-400">
                  Duração ({tr.duration_sec.toFixed(1)}s)
                </label>
                <div className="mt-1.5 flex items-center gap-1">
                  {[8, 16, 24, 32].map((b) => (
                    <button
                      key={b}
                      onClick={() => void onUpdateTransition(selectedIndex, { beats: b })}
                      className={`flex-1 py-1.5 rounded-lg text-[11px] font-mono-studio font-semibold border transition cursor-pointer ${
                        tr.beats === b
                          ? 'bg-cyan-400/20 text-cyan-200 border-cyan-400/40'
                          : 'bg-white/[0.03] text-slate-400 border-white/[0.06] hover:text-white'
                      }`}
                    >
                      {b}B
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="text-[10px] font-mono-studio uppercase text-slate-400">
                  Rampa BPM
                </label>
                <select
                  value={tr.tempo_ramp}
                  onChange={(e) => void onUpdateTransition(selectedIndex, { tempo_ramp: e.target.value as RampCurve })}
                  className="mt-1.5 w-full px-2.5 py-1.5 rounded-lg text-xs bg-[#0b0f1a] border border-white/[0.08] text-slate-200 focus:outline-none focus:border-cyan-400/50"
                >
                  <option value="s_curve">S-Curve (Weierstrass)</option>
                  <option value="linear">Linear Contínua</option>
                  <option value="constant">Constante</option>
                </select>
              </div>
            </div>

            {/* Stems & DDSP Steps */}
            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-white/[0.06]">
              <div>
                <label className="text-[10px] font-mono-studio uppercase text-slate-400 flex items-center gap-1">
                  <Layers className="w-3 h-3 text-violet-300" /> Stems Mode
                </label>
                <select
                  value={tr.use_stems ? tr.stem_mode : 'none'}
                  onChange={(e) => {
                    const mode = e.target.value as StemMode;
                    void onUpdateTransition(selectedIndex, {
                      use_stems: mode !== 'none',
                      stem_mode: mode,
                    });
                  }}
                  className="mt-1.5 w-full px-2.5 py-1.5 rounded-lg text-xs bg-[#0b0f1a] border border-white/[0.08] text-slate-200 focus:outline-none focus:border-violet-400/50"
                >
                  <option value="none">Desativado (LR4)</option>
                  <option value="vocal_duck_a">Vocal Duck A</option>
                  <option value="vocal_bridge_a">Vocal Bridge A</option>
                  <option value="drum_swap">Drum Swap</option>
                </select>
              </div>

              <div>
                <label className="text-[10px] font-mono-studio uppercase text-slate-400 flex items-center justify-between">
                  <span className="flex items-center gap-1">
                    <Cpu className="w-3 h-3 text-cyan-300" /> Passos DDSP
                  </span>
                  <span className="text-cyan-200">{ddspSteps}</span>
                </label>
                <input
                  type="range"
                  min={40}
                  max={260}
                  step={20}
                  value={ddspSteps}
                  onChange={(e) => setDdspSteps(parseInt(e.target.value, 10))}
                  className="studio-slider violet w-full mt-3"
                />
              </div>
            </div>
          </div>

          {/* Psychoacoustic Metrics Telemetry */}
          <div className="studio-panel rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-emerald-300" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Métricas Psicoacústicas
                </h4>
              </div>
              {saving && <span className="text-[10px] font-mono-studio text-cyan-300">Recalculando...</span>}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-xl bg-[#0a0e18] border border-white/[0.05] p-2.5">
                <span className="text-[10px] text-slate-400 block">Ganho DDSP vs Eq-Pow</span>
                <span className={`text-lg font-mono-studio font-bold ${impPct >= 0 ? 'text-emerald-300' : 'text-amber-300'}`}>
                  {impPct >= 0 ? '+' : ''}{impPct.toFixed(1)}%
                </span>
              </div>
              <div className="rounded-xl bg-[#0a0e18] border border-white/[0.05] p-2.5">
                <span className="text-[10px] text-slate-400 block">Compat. Harmônica</span>
                <span className="text-lg font-mono-studio font-bold text-cyan-300">
                  {Math.round(tr.camelot_score * 100)}%
                </span>
                <span className="text-[9px] font-mono-studio text-slate-500 block truncate">
                  {tr.camelot_relation}
                </span>
              </div>
              <div className="rounded-xl bg-[#0a0e18] border border-white/[0.05] p-2.5">
                <span className="text-[10px] text-slate-400 block">Choque de Grave</span>
                <span className={`text-sm font-mono-studio font-bold ${bassClash < 0.08 ? 'text-emerald-300' : 'text-amber-300'}`}>
                  {bassClash.toFixed(4)}
                </span>
              </div>
              <div className="rounded-xl bg-[#0a0e18] border border-white/[0.05] p-2.5">
                <span className="text-[10px] text-slate-400 block">Sobreposição Vocal</span>
                <span className={`text-sm font-mono-studio font-bold ${vocalOverlap < 0.25 ? 'text-emerald-300' : 'text-rose-300'}`}>
                  {(vocalOverlap * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            {tr.audition && (
              <div className="pt-2 border-t border-white/[0.06] flex items-center justify-between text-[11px] font-mono-studio text-slate-300">
                <span>Kick Phase Sync (&lt;150 Hz)</span>
                <span className="text-cyan-300">
                  {tr.audition.kick_shift_ms >= 0 ? '+' : ''}{tr.audition.kick_shift_ms} ms (conf {(tr.audition.kick_confidence * 100).toFixed(0)}%)
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Right Interactive Canvas Workbench (8 cols) */}
        <div className="col-span-12 xl:col-span-8 space-y-4">
          {/* Interactive Automation Curve Sculptor */}
          <div className="studio-panel rounded-2xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Editor Interativo de Curvas DDSP (Fader, EQ LR4 3-Bandas &amp; Color Filter)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Clique e arraste no gráfico para esculpir a curva ativa (<span style={{ color: editDef.color }} className="font-semibold">{editDef.label}</span>). Solte para recalcular a perda psicoacústica.
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => void onUpdateTransition(selectedIndex, { template: 'bass_swap' })}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] text-slate-300 bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.07] transition cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" /> Bass Swap
                </button>
                <button
                  onClick={() => void onUpdateTransition(selectedIndex, { template: 'equal_power' })}
                  className="px-2.5 py-1 rounded-lg text-[11px] text-slate-300 bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.07] transition cursor-pointer"
                >
                  Equal-Power
                </button>
              </div>
            </div>

            {/* Curve Selector Chips (click = edit, eye/dot = toggle visibility) */}
            <div className="flex flex-wrap items-center gap-1.5">
              {CURVE_DEFS.map((def) => {
                const isEditing = editKey === def.key;
                const isShown = visible[def.key] || isEditing;
                return (
                  <div
                    key={def.key}
                    className={`flex items-center rounded-lg border transition overflow-hidden ${
                      isEditing
                        ? 'bg-white/[0.12] border-white/30'
                        : isShown
                          ? 'bg-white/[0.04] border-white/[0.08]'
                          : 'bg-transparent border-white/[0.04] opacity-45'
                    }`}
                  >
                    <button
                      onClick={() => {
                        setEditKey(def.key);
                        setVisible((v) => ({ ...v, [def.key]: true }));
                      }}
                      className="flex items-center gap-1.5 px-2 py-1 text-[11px] font-mono-studio text-slate-200 cursor-pointer"
                    >
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: def.color }} />
                      <span>{def.label}</span>
                    </button>
                    {!isEditing && (
                      <button
                        onClick={() => setVisible((v) => ({ ...v, [def.key]: !v[def.key] }))}
                        title={isShown ? 'Ocultar curva' : 'Mostrar curva'}
                        className="px-1.5 py-1 text-[10px] text-slate-500 hover:text-white border-l border-white/[0.06] cursor-pointer"
                      >
                        {isShown ? '●' : '○'}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Interactive Canvas */}
            <div className="rounded-xl overflow-hidden border border-white/[0.08] bg-[#080c15]">
              <canvas
                ref={curveCanvasRef}
                style={{ height: 300 }}
                onPointerDown={(e) => {
                  drawingRef.current = true;
                  lastIdxRef.current = null;
                  lastValRef.current = null;
                  (e.target as HTMLElement).setPointerCapture(e.pointerId);
                  paintCurveAtPointer(e);
                }}
                onPointerMove={(e) => {
                  if (drawingRef.current) paintCurveAtPointer(e);
                }}
                onPointerUp={() => {
                  if (drawingRef.current) {
                    drawingRef.current = false;
                    void commitDraftCurves();
                  }
                }}
                className="w-full block cursor-crosshair"
              />
            </div>
          </div>

          {/* Mel-Spectrogram of Rendered Audition */}
          <div className="studio-panel rounded-2xl p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Waves className="w-4 h-4 text-rose-300" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Espectrograma Mel da Virada Renderizada
                </h4>
              </div>
              {tr.audition ? (
                <span className="text-[11px] font-mono-studio text-slate-400">
                  {tr.audition.transition_duration_sec.toFixed(1)}s de overlap · 20 Hz → 20 kHz
                </span>
              ) : (
                <span className="text-[11px] text-slate-500">
                  Clique em &quot;Ouvir Virada&quot; para gerar o espectrograma real
                </span>
              )}
            </div>

            {tr.audition && tr.audition.mel_spectrogram.length > 0 ? (
              <div className="rounded-xl overflow-hidden border border-white/[0.08] bg-[#080c15]">
                <canvas ref={specCanvasRef} style={{ height: 150 }} className="w-full block" />
              </div>
            ) : (
              <div className="h-[150px] rounded-xl border border-dashed border-white/[0.08] bg-[#080c15]/70 flex flex-col items-center justify-center gap-2">
                <p className="text-xs text-slate-400">
                  Pré-escute esta transição com beatmatching Rubber Band + Isolador LR4 + Color Filter
                </p>
                <button
                  onClick={() => void handleAudition()}
                  disabled={auditioning}
                  className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold text-cyan-100 bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/35 transition cursor-pointer"
                >
                  {auditioning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                  <span>Renderizar &amp; Ouvir Prévia desta Virada</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

import { useEffect, useMemo, useRef, useState } from 'react';
import type { AutomationCurves, PlanTransition } from '../types/studio';
import { Button } from './ui';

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
  title: string;
  color: string;
  dashed?: boolean;
  bipolar?: boolean;
  defaultOn: boolean;
}[] = [
  { key: 'gain_a', label: 'Volume A', title: 'Fader da música que sai', color: '#22d3ee', defaultOn: true },
  { key: 'gain_b', label: 'Volume B', title: 'Fader da música que entra', color: '#fb7185', defaultOn: true },
  { key: 'eq_a_low', label: 'Graves A', title: 'EQ de graves da música que sai', color: '#34d399', dashed: true, defaultOn: true },
  { key: 'eq_b_low', label: 'Graves B', title: 'EQ de graves da música que entra', color: '#a78bfa', dashed: true, defaultOn: true },
  { key: 'eq_a_mid', label: 'Médios A', title: 'EQ de médios da música que sai', color: '#7dd3fc', defaultOn: false },
  { key: 'eq_b_mid', label: 'Médios B', title: 'EQ de médios da música que entra', color: '#fda4af', defaultOn: false },
  { key: 'eq_a_high', label: 'Agudos A', title: 'EQ de agudos da música que sai', color: '#bae6fd', defaultOn: false },
  { key: 'eq_b_high', label: 'Agudos B', title: 'EQ de agudos da música que entra', color: '#fed7aa', defaultOn: false },
  { key: 'filter_a_knob', label: 'Filtro A', title: 'Filtro da música que sai (abaixo de 0 = passa-baixa)', color: '#fbbf24', bipolar: true, defaultOn: true },
  { key: 'filter_b_knob', label: 'Filtro B', title: 'Filtro da música que entra (abaixo de 0 = passa-baixa)', color: '#f97316', bipolar: true, defaultOn: true },
];

const PAD = { l: 36, r: 12, t: 14, b: 24 };

/** Largura atual do elemento; redesenha o canvas quando ele aparece (ex.: ao abrir "Avançado"). */
function useElementWidth(ref: React.RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}
const Y_MIN = -1.0;
const Y_MAX = 1.25;

interface CurveEditorProps {
  tr: PlanTransition;
  index: number;
  playheadU: number | null;
  onUpdateTransition: (idx: number, patch: Record<string, unknown>) => Promise<void>;
}

export function CurveEditor({ tr, index, playheadU, onUpdateTransition }: CurveEditorProps) {
  const [visible, setVisible] = useState<Record<CurveKey, boolean>>(() => {
    const init = {} as Record<CurveKey, boolean>;
    CURVE_DEFS.forEach((c) => (init[c.key] = c.defaultOn));
    return init;
  });
  const [editKey, setEditKey] = useState<CurveKey>('eq_a_low');
  const [draft, setDraft] = useState<AutomationCurves>(() => structuredClone(tr.curves));
  const [saving, setSaving] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasWidth = useElementWidth(canvasRef);
  const drawingRef = useRef(false);
  const lastIdxRef = useRef<number | null>(null);
  const lastValRef = useRef<number | null>(null);

  useEffect(() => {
    setDraft(structuredClone(tr.curves));
  }, [tr.from_id, tr.to_id, tr.curves]);

  const editDef = useMemo(() => CURVE_DEFS.find((d) => d.key === editKey)!, [editKey]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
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

    const plotW = w - PAD.l - PAD.r;
    const plotH = h - PAD.t - PAD.b;
    const valToY = (v: number) => PAD.t + ((Y_MAX - v) / (Y_MAX - Y_MIN)) * plotH;
    const uToX = (u: number) => PAD.l + u * plotW;

    ctx.fillStyle = '#0a0c11';
    ctx.fillRect(0, 0, w, h);

    ctx.font = '500 10px "SF Mono", ui-monospace, monospace';
    for (const tv of [1.0, 0.5, 0.0, -0.5, -1.0]) {
      const y = valToY(tv);
      ctx.strokeStyle = tv === 0 ? 'rgba(255,255,255,0.16)' : 'rgba(255,255,255,0.05)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD.l, y);
      ctx.lineTo(PAD.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = '#7f889a';
      ctx.textAlign = 'right';
      ctx.fillText(tv.toFixed(1), PAD.l - 6, y + 3.5);
    }

    const nBeats = tr.beats;
    const step = nBeats <= 12 ? 1 : nBeats <= 24 ? 2 : 4;
    for (let b = 0; b <= nBeats; b += step) {
      const x = uToX(b / nBeats);
      const isBar = b % 4 === 0;
      ctx.strokeStyle = isBar ? 'rgba(255,255,255,0.10)' : 'rgba(255,255,255,0.035)';
      ctx.beginPath();
      ctx.moveTo(x, PAD.t);
      ctx.lineTo(x, PAD.t + plotH);
      ctx.stroke();
      if (isBar) {
        ctx.fillStyle = '#7f889a';
        ctx.textAlign = 'center';
        ctx.fillText(String(b), x, h - 7);
      }
    }

    const uArr = draft.u;
    for (const def of CURVE_DEFS) {
      if (!visible[def.key] && editKey !== def.key) continue;
      const arr = draft[def.key];
      const isEditing = editKey === def.key;
      ctx.save();
      ctx.strokeStyle = def.color;
      ctx.lineWidth = isEditing ? 2.6 : 1.5;
      ctx.globalAlpha = isEditing ? 1 : 0.6;
      if (def.dashed) ctx.setLineDash([6, 4]);
      ctx.beginPath();
      for (let i = 0; i < uArr.length; i++) {
        const x = uToX(uArr[i]);
        const y = valToY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      if (isEditing) {
        for (let i = 0; i < uArr.length; i += 2) {
          ctx.fillStyle = '#0a0c11';
          ctx.strokeStyle = def.color;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(uToX(uArr[i]), valToY(arr[i]), 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    if (playheadU !== null) {
      const px = uToX(playheadU);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, PAD.t);
      ctx.lineTo(px, PAD.t + plotH);
      ctx.stroke();
    }
  }, [draft, tr.beats, visible, editKey, playheadU, canvasWidth]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const plotW = rect.width - PAD.l - PAD.r;
    const plotH = rect.height - PAD.t - PAD.b;
    const uNorm = Math.max(0, Math.min(1, (e.clientX - rect.left - PAD.l) / plotW));
    const yNorm = Math.max(0, Math.min(1, (e.clientY - rect.top - PAD.t) / plotH));
    const rawVal = Y_MAX - yNorm * (Y_MAX - Y_MIN);
    const minClamp = editDef.bipolar ? -1.0 : 0.0;
    const maxClamp = editDef.bipolar ? 1.0 : 1.2;
    const val = Math.round(Math.max(minClamp, Math.min(maxClamp, rawVal)) * 1000) / 1000;

    setDraft((prev) => {
      const n = prev.u.length;
      const idx = Math.max(0, Math.min(n - 1, Math.round(uNorm * (n - 1))));
      const next = [...prev[editKey]];
      if (lastIdxRef.current !== null && lastValRef.current !== null && lastIdxRef.current !== idx) {
        const i0 = lastIdxRef.current;
        const v0 = lastValRef.current;
        for (let k = Math.min(i0, idx); k <= Math.max(i0, idx); k++) {
          const t = (k - i0) / (idx - i0);
          next[k] = Math.round((v0 + (val - v0) * t) * 1000) / 1000;
        }
      } else {
        next[idx] = val;
      }
      lastIdxRef.current = idx;
      lastValRef.current = val;
      return { ...prev, [editKey]: next };
    });
  };

  const commit = async () => {
    setSaving(true);
    try {
      await onUpdateTransition(index, { curves: draft });
    } finally {
      setSaving(false);
    }
  };

  const applyTemplate = async (template: 'bass_swap' | 'equal_power') => {
    setSaving(true);
    try {
      await onUpdateTransition(index, { template });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-subtle">
          A = música que sai · B = música que entra. Escolha uma curva e desenhe no gráfico.
          {saving && <span className="ml-2 text-accent">Salvando…</span>}
        </p>
        <div className="flex items-center gap-1.5">
          <span className="text-xs text-subtle mr-1">Recomeçar como:</span>
          <Button size="sm" variant="secondary" onClick={() => void applyTemplate('bass_swap')} title="Modelo de troca de graves">
            Troca de graves
          </Button>
          <Button size="sm" variant="secondary" onClick={() => void applyTemplate('equal_power')} title="Crossfade de potência constante (equal-power)">
            Crossfade simples
          </Button>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Curvas">
        {CURVE_DEFS.map((def) => {
          const isEditing = editKey === def.key;
          const isShown = visible[def.key] || isEditing;
          return (
            <div
              key={def.key}
              className={`flex items-center rounded-md border overflow-hidden transition-colors ${
                isEditing ? 'bg-hover border-line-strong' : isShown ? 'border-line' : 'border-line opacity-50'
              }`}
            >
              <button
                type="button"
                title={def.title}
                aria-pressed={isEditing}
                onClick={() => {
                  setEditKey(def.key);
                  setVisible((v) => ({ ...v, [def.key]: true }));
                }}
                className="flex items-center gap-1.5 h-7 px-2 text-xs text-fg cursor-pointer"
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: def.color }} aria-hidden />
                {def.label}
              </button>
              {!isEditing && (
                <button
                  type="button"
                  onClick={() => setVisible((v) => ({ ...v, [def.key]: !v[def.key] }))}
                  aria-label={isShown ? `Ocultar ${def.label}` : `Mostrar ${def.label}`}
                  title={isShown ? 'Ocultar' : 'Mostrar'}
                  className="h-7 px-1.5 border-l border-line text-subtle hover:text-fg cursor-pointer"
                >
                  <span
                    aria-hidden
                    className={`block w-2 h-2 rounded-full border border-current ${isShown ? 'bg-current' : ''}`}
                  />
                </button>
              )}
            </div>
          );
        })}
      </div>

      <div className="rounded-lg overflow-hidden border border-line">
        <canvas
          ref={canvasRef}
          style={{ height: 240 }}
          aria-label={`Gráfico de automação. Editando: ${editDef.label}`}
          onPointerDown={(e) => {
            drawingRef.current = true;
            lastIdxRef.current = null;
            lastValRef.current = null;
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
            paintAt(e);
          }}
          onPointerMove={(e) => {
            if (drawingRef.current) paintAt(e);
          }}
          onPointerUp={() => {
            if (drawingRef.current) {
              drawingRef.current = false;
              void commit();
            }
          }}
          className="w-full block cursor-crosshair touch-none"
        />
      </div>
      <p className="text-xs text-subtle">Eixo horizontal em batidas.</p>
    </div>
  );
}

/** Espectrograma da prévia renderizada da transição. */
export function Spectrogram({ mel, playheadU }: { mel: number[][]; playheadU: number | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasWidth = useElementWidth(canvasRef);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || mel.length === 0) return;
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
    const color = (v: number): string => {
      if (v < 0.22) {
        const t = v / 0.22;
        return `rgb(${Math.round(10 + t * 36)}, ${Math.round(12 + t * 12)}, ${Math.round(17 + t * 70)})`;
      }
      if (v < 0.55) {
        const t = (v - 0.22) / 0.33;
        return `rgb(${Math.round(46 + t * 135)}, ${Math.round(24 + t * 30)}, ${Math.round(87 + t * 50)})`;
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
        ctx.fillStyle = color(row[c]);
        ctx.fillRect(c * cw, y, Math.ceil(cw) + 0.5, Math.ceil(ch) + 0.5);
      }
    }
    if (playheadU !== null) {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(playheadU * w, 0);
      ctx.lineTo(playheadU * w, h);
      ctx.stroke();
    }
  }, [mel, playheadU, canvasWidth]);

  return (
    <div className="rounded-lg overflow-hidden border border-line">
      <canvas ref={canvasRef} style={{ height: 120 }} className="w-full block" aria-label="Espectrograma da transição" />
    </div>
  );
}

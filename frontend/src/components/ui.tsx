import { useId, useRef, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { ChevronRight, Loader2 } from 'lucide-react';
import { camelotStyle } from '../utils/music';

/* ------------------------------------------------------------------ */
/* Button                                                              */
/* ------------------------------------------------------------------ */

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
type ButtonSize = 'sm' | 'md' | 'lg';

const VARIANT_CLASS: Record<ButtonVariant, string> = {
  primary:
    'bg-accent text-accent-fg font-semibold hover:bg-accent-hover shadow-[inset_0_1px_0_rgba(255,255,255,0.45),0_4px_14px_-4px_rgba(34,211,238,0.45)]',
  secondary:
    'bg-raised text-fg font-medium border border-line hover:bg-hover hover:border-line-strong shadow-[inset_0_1px_0_rgba(255,255,255,0.05)]',
  ghost: 'text-muted font-medium hover:text-fg hover:bg-raised/80',
  danger: 'text-bad font-medium hover:bg-bad/12',
};

const SIZE_CLASS: Record<ButtonSize, string> = {
  sm: 'h-7 px-2.5 text-xs gap-1.5 rounded-md',
  md: 'h-8 px-3 text-[13px] gap-2 rounded-lg',
  lg: 'h-10 px-4 text-sm gap-2 rounded-lg',
};

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: ReactNode;
  loading?: boolean;
}

export function Button({
  variant = 'secondary',
  size = 'md',
  icon,
  loading = false,
  disabled,
  className = '',
  children,
  type = 'button',
  ...rest
}: ButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={`inline-flex items-center justify-center whitespace-nowrap transition-all duration-150 cursor-pointer active:scale-[0.985] disabled:opacity-40 disabled:cursor-not-allowed disabled:active:scale-100 ${VARIANT_CLASS[variant]} ${SIZE_CLASS[size]} ${className}`}
      {...rest}
    >
      {loading ? <Loader2 className="w-4 h-4 animate-spin shrink-0" aria-hidden /> : icon}
      {children}
    </button>
  );
}

/** Botão só com ícone. Sempre exige um rótulo acessível. */
export function IconButton({
  label,
  className = '',
  children,
  type = 'button',
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button
      type={type}
      aria-label={label}
      title={label}
      className={`inline-flex items-center justify-center w-8 h-8 rounded-lg text-muted hover:text-fg hover:bg-raised transition-colors duration-150 cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

/* ------------------------------------------------------------------ */
/* Segmented control (escolha única curta)                             */
/* ------------------------------------------------------------------ */

interface SegmentedOption<T> {
  value: T;
  label: ReactNode;
  title?: string;
  disabled?: boolean;
}

export function Segmented<T extends string | number | null>({
  value,
  options,
  onChange,
  label,
  className = '',
}: {
  value: T;
  options: SegmentedOption<T>[];
  onChange: (v: T) => void;
  label: string;
  className?: string;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={`inline-flex p-0.5 rounded-lg bg-well border border-line shadow-[inset_0_1px_3px_rgba(0,0,0,0.6)] ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={String(opt.value)}
            type="button"
            role="radio"
            aria-checked={active}
            title={opt.title}
            disabled={opt.disabled}
            onClick={() => onChange(opt.value)}
            className={`flex-1 h-7 px-3 rounded-md text-xs font-medium tabular-nums whitespace-nowrap transition-all duration-150 cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
              active
                ? 'bg-raised text-fg border border-line-strong/80 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_1px_3px_rgba(0,0,0,0.55)]'
                : 'border border-transparent text-muted hover:text-fg'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Switch                                                              */
/* ------------------------------------------------------------------ */

export function Switch({
  checked,
  onChange,
  label,
  hint,
  disabled,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  hint?: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className="w-full flex items-start justify-between gap-3 py-2 text-left cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed group"
    >
      <span className="min-w-0">
        <span className="block text-[13px] text-fg">{label}</span>
        {hint && <span className="block text-xs text-subtle mt-0.5 leading-snug">{hint}</span>}
      </span>
      <span
        aria-hidden
        className={`relative mt-0.5 shrink-0 w-8 h-[18px] rounded-full transition-colors duration-150 ${
          checked
            ? 'bg-accent shadow-[0_0_10px_-2px_rgba(34,211,238,0.65)]'
            : 'bg-hover group-hover:bg-line-strong'
        }`}
      >
        <span
          className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white shadow-sm transition-[left] duration-150 ${
            checked ? 'left-[16px]' : 'left-[2px]'
          }`}
        />
      </span>
    </button>
  );
}

/* ------------------------------------------------------------------ */
/* Disclosure (detalhes recolhíveis, para o que é avançado)            */
/* ------------------------------------------------------------------ */

export function Disclosure({
  title,
  hint,
  children,
  defaultOpen = false,
  className = '',
}: {
  title: string;
  hint?: string;
  children: ReactNode;
  defaultOpen?: boolean;
  className?: string;
}) {
  return (
    <details open={defaultOpen} className={`group ${className}`}>
      <summary className="flex items-center gap-2 py-2 cursor-pointer text-[13px] font-medium text-muted hover:text-fg transition-colors">
        <ChevronRight className="w-4 h-4 transition-transform duration-150 group-open:rotate-90" aria-hidden />
        <span>{title}</span>
        {hint && <span className="text-xs font-normal text-subtle">{hint}</span>}
      </summary>
      <div className="pt-2 pb-1">{children}</div>
    </details>
  );
}

/* ------------------------------------------------------------------ */
/* Field label                                                          */
/* ------------------------------------------------------------------ */

export function FieldLabel({
  children,
  value,
  htmlFor,
}: {
  children: ReactNode;
  value?: ReactNode;
  htmlFor?: string;
}) {
  return (
    <label htmlFor={htmlFor} className="flex items-baseline justify-between gap-2 text-xs font-medium text-muted mb-2">
      <span>{children}</span>
      {value !== undefined && <span className="text-fg font-mono-studio tabular-nums">{value}</span>}
    </label>
  );
}

export const inputClass =
  'w-full h-8 px-2.5 rounded-lg text-[13px] bg-well border border-line text-fg placeholder:text-subtle focus:outline-none focus:border-accent/60 transition-colors';

/* ------------------------------------------------------------------ */
/* Empty state                                                          */
/* ------------------------------------------------------------------ */

export function EmptyState({
  icon,
  title,
  children,
  actions,
}: {
  icon: ReactNode;
  title: string;
  children?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="h-full flex items-center justify-center p-8">
      <div className="max-w-lg text-center">
        <div className="mx-auto w-14 h-14 rounded-2xl studio-card flex items-center justify-center text-accent mb-4 shadow-[0_8px_28px_-8px_rgba(34,211,238,0.28)]">
          {icon}
        </div>
        <h2 className="text-xl font-semibold text-fg tracking-[-0.02em]">{title}</h2>
        {children && <div className="mt-2.5 text-sm text-muted leading-relaxed">{children}</div>}
        {actions && <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">{actions}</div>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* DJ Studio Primitives: CamelotBadge, EnergyMeter, PlayingBars, Knob  */
/* ------------------------------------------------------------------ */

/** Pílula harmônica colorida segundo a Roda de Camelot (ex.: 8A, 11B). */
export function CamelotBadge({
  musicalKey,
  title,
  size = 'sm',
  className = '',
}: {
  musicalKey: string;
  title?: string;
  size?: 'xs' | 'sm' | 'md';
  className?: string;
}) {
  const cs = camelotStyle(musicalKey);
  const sizeCls =
    size === 'xs'
      ? 'text-[10px] px-1.5 py-0.5 rounded'
      : size === 'md'
        ? 'text-xs px-2 py-0.5 rounded-md'
        : 'text-[11px] px-1.5 py-0.5 rounded-md';
  return (
    <span
      title={title}
      style={{ backgroundColor: cs.bg, color: cs.text, borderColor: `${cs.hex}44` }}
      className={`inline-flex items-center justify-center font-mono-studio font-semibold border leading-none shrink-0 ${sizeCls} ${className}`}
    >
      {musicalKey}
    </span>
  );
}

/** Medidor compacto de 5 barras para energia da faixa (0..1). */
export function EnergyMeter({ energy, className = '' }: { energy: number; className?: string }) {
  const clamped = Math.max(0, Math.min(1, energy));
  const lit = Math.max(1, Math.round(clamped * 5));
  return (
    <span
      className={`inline-flex items-end gap-[2px] h-3.5 ${className}`}
      title={`Energia ${Math.round(clamped * 100)}%`}
      aria-label={`Energia ${Math.round(clamped * 100)}%`}
    >
      {[1, 2, 3, 4, 5].map((n) => {
        const active = n <= lit;
        const color =
          !active
            ? 'bg-white/10'
            : n <= 2
              ? 'bg-accent/80'
              : n <= 4
                ? 'bg-warn/90'
                : 'bg-deck-b';
        return <span key={n} className={`w-[3px] rounded-xs transition-colors ${color}`} style={{ height: `${38 + n * 12}%` }} />;
      })}
    </span>
  );
}

/** Mini indicador animado de áudio tocando (3 barras verticais). */
export function PlayingBars({ className = '' }: { className?: string }) {
  return (
    <span aria-hidden className={`inline-flex items-end gap-[2px] h-3 w-3 shrink-0 ${className}`}>
      <span className="w-[2.5px] h-full rounded-full bg-accent animate-eq-1" />
      <span className="w-[2.5px] h-full rounded-full bg-accent animate-eq-2" />
      <span className="w-[2.5px] h-full rounded-full bg-accent animate-eq-3" />
    </span>
  );
}

/** Knob rotativo tátil de console DJ (arraste vertical, roda do mouse, duplo clique para zerar). */
export function RotaryKnob({
  label,
  value,
  min = -1,
  max = 1,
  defaultValue = 0,
  bipolar = true,
  size = 40,
  color = '#22d3ee',
  negativeColor,
  disabled = false,
  muted = false,
  formatValue,
  onChange,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  defaultValue?: number;
  bipolar?: boolean;
  size?: number;
  color?: string;
  negativeColor?: string;
  disabled?: boolean;
  muted?: boolean;
  formatValue?: (v: number) => string;
  onChange: (next: number) => void;
}) {
  const dragStartRef = useRef<{ y: number; startVal: number } | null>(null);
  const gradId = useId();

  const norm = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const startAngle = -135;
  const endAngle = 135;
  const angle = startAngle + norm * (endAngle - startAngle);
  const centerAngle = startAngle + ((defaultValue - min) / (max - min)) * (endAngle - startAngle);

  const cx = 24;
  const cy = 24;
  const r = 19;

  const polar = (deg: number, radius = r) => {
    const rad = ((deg - 90) * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  };

  const arcPath = (a0: number, a1: number) => {
    const lo = Math.min(a0, a1);
    const hi = Math.max(a0, a1);
    if (hi - lo < 0.8) return '';
    const p0 = polar(lo);
    const p1 = polar(hi);
    const large = hi - lo > 180 ? 1 : 0;
    return `M ${p0.x.toFixed(2)} ${p0.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`;
  };

  const activeColor = muted
    ? '#475569'
    : bipolar && value < defaultValue - 0.01 && negativeColor
      ? negativeColor
      : color;

  const activeArc = bipolar ? arcPath(centerAngle, angle) : arcPath(startAngle, angle);
  const isNeutral = Math.abs(value - defaultValue) < 0.03;

  const commit = (raw: number) => {
    let clamped = Math.max(min, Math.min(max, raw));
    if (bipolar && Math.abs(clamped - defaultValue) < 0.035) clamped = defaultValue;
    onChange(Math.round(clamped * 100) / 100);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled) return;
    e.preventDefault();
    dragStartRef.current = { y: e.clientY, startVal: value };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStartRef.current || disabled) return;
    const dy = dragStartRef.current.y - e.clientY;
    const sensitivity = e.shiftKey ? 280 : 115;
    commit(dragStartRef.current.startVal + (dy / sensitivity) * (max - min));
  };

  const handlePointerUp = () => {
    dragStartRef.current = null;
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (disabled) return;
    e.preventDefault();
    const step = (max - min) * 0.04;
    commit(value + (e.deltaY < 0 ? step : -step));
  };

  const valText = formatValue ? formatValue(value) : `${Math.round(value * 100)}%`;

  return (
    <div
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-valuetext={valText}
      title={`${label}: ${valText} (arraste para cima/baixo · duplo clique zera)`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onDoubleClick={() => !disabled && onChange(defaultValue)}
      onWheel={handleWheel}
      onKeyDown={(e) => {
        if (disabled) return;
        const step = (max - min) * 0.05;
        if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
          e.preventDefault();
          commit(value + step);
        } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
          e.preventDefault();
          commit(value - step);
        } else if (e.key === 'Home' || e.key === '0' || e.key === 'Backspace') {
          e.preventDefault();
          onChange(defaultValue);
        }
      }}
      className={`relative inline-flex items-center justify-center rounded-full touch-none select-none focus-visible:outline-accent ${
        disabled ? 'opacity-40 cursor-not-allowed' : 'cursor-ns-resize'
      }`}
      style={{ width: size, height: size }}
    >
      <svg viewBox="0 0 48 48" className="w-full h-full overflow-visible">
        {/* Track arc */}
        <path
          d={arcPath(startAngle, endAngle)}
          fill="none"
          stroke="rgba(255,255,255,0.11)"
          strokeWidth="3"
          strokeLinecap="round"
        />
        {/* Detent notch at 12 o'clock */}
        {bipolar && (
          <line x1={cx} y1="2" x2={cx} y2="5" stroke="rgba(255,255,255,0.38)" strokeWidth="1.4" strokeLinecap="round" />
        )}
        {/* Active LED arc */}
        {activeArc && (
          <path
            d={activeArc}
            fill="none"
            stroke={activeColor}
            strokeWidth="3.2"
            strokeLinecap="round"
            style={{ filter: !muted && !isNeutral ? `drop-shadow(0 0 4px ${activeColor})` : undefined }}
          />
        )}
        {/* Machined anodized cap */}
        <circle cx={cx} cy={cy} r="13.5" fill="#090c12" stroke="rgba(255,255,255,0.12)" strokeWidth="1" />
        <circle cx={cx} cy={cy} r="11.5" fill={`url(#${gradId})`} />
        <defs>
          <radialGradient id={gradId} cx="35%" cy="30%" r="70%">
            <stop offset="0%" stopColor="#313c52" />
            <stop offset="65%" stopColor="#1a2130" />
            <stop offset="100%" stopColor="#101520" />
          </radialGradient>
        </defs>
        {/* Rotating pointer line */}
        <g transform={`rotate(${angle.toFixed(1)} ${cx} ${cy})`}>
          <line
            x1={cx}
            y1={cy - 10.5}
            x2={cx}
            y2={cy - 4.2}
            stroke={muted ? '#64748b' : isNeutral ? '#cbd5e1' : activeColor}
            strokeWidth="2.2"
            strokeLinecap="round"
          />
        </g>
      </svg>
    </div>
  );
}

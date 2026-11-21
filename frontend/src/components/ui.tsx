import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { ChevronRight, Loader2 } from 'lucide-react';

/* ------------------------------------------------------------------ */
/* Button                                                              */
/* ------------------------------------------------------------------ */

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
type ButtonSize = 'sm' | 'md' | 'lg';

const VARIANT_CLASS: Record<ButtonVariant, string> = {
  primary: 'bg-accent text-accent-fg font-semibold hover:bg-accent-hover',
  secondary: 'bg-raised text-fg font-medium border border-line hover:bg-hover hover:border-line-strong',
  ghost: 'text-muted font-medium hover:text-fg hover:bg-raised',
  danger: 'text-bad font-medium hover:bg-bad/10',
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
      className={`inline-flex items-center justify-center whitespace-nowrap transition-colors duration-150 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${VARIANT_CLASS[variant]} ${SIZE_CLASS[size]} ${className}`}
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
    <div role="radiogroup" aria-label={label} className={`inline-flex p-0.5 rounded-lg bg-base border border-line ${className}`}>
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
            className={`flex-1 h-7 px-3 rounded-md text-xs font-medium tabular-nums whitespace-nowrap transition-colors duration-150 cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
              active ? 'bg-raised text-fg shadow-[0_1px_2px_rgba(0,0,0,0.5)]' : 'text-muted hover:text-fg'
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
          checked ? 'bg-accent' : 'bg-hover group-hover:bg-line-strong'
        }`}
      >
        <span
          className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white transition-[left] duration-150 ${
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
      {value !== undefined && <span className="text-fg tabular-nums">{value}</span>}
    </label>
  );
}

export const inputClass =
  'w-full h-8 px-2.5 rounded-lg text-[13px] bg-base border border-line text-fg placeholder:text-subtle focus:outline-none focus:border-accent/60 transition-colors';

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
      <div className="max-w-md text-center">
        <div className="mx-auto w-12 h-12 rounded-xl bg-raised border border-line flex items-center justify-center text-muted mb-4">
          {icon}
        </div>
        <h2 className="text-lg font-semibold text-fg tracking-[-0.01em]">{title}</h2>
        {children && <div className="mt-2 text-sm text-muted leading-relaxed">{children}</div>}
        {actions && <div className="mt-6 flex flex-wrap items-center justify-center gap-2">{actions}</div>}
      </div>
    </div>
  );
}

import { useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, Info, Pause, Play, RefreshCw } from 'lucide-react';
import type { MixAuditData, PlanTransition, RampCurve, StemMode, TransitionStyle } from '../types/studio';
import { issuesFor, LEVEL_LABEL, LEVEL_TEXT_CLASS, type PlainIssue } from '../utils/audit';
import { RAMP_LABELS, STEM_MODE_LABELS, TRANSITION_STYLE_META } from '../utils/music';
import { CurveEditor, Spectrogram } from './CurveEditor';
import { Button, Disclosure, FieldLabel, Segmented, inputClass } from './ui';

interface TransitionDetailProps {
  tr: PlanTransition;
  index: number;
  total: number;
  audit: MixAuditData | null;
  auditioning: boolean;
  isPlayingThis: boolean;
  playheadU: number | null;
  onAudition: () => void;
  onPause: () => void;
  onUpdateTransition: (idx: number, patch: Record<string, unknown>) => Promise<void>;
  onOptimize: (idx: number, steps: number, style?: TransitionStyle) => Promise<void>;
}

export function TransitionDetail({
  tr,
  index,
  total,
  audit,
  auditioning,
  isPlayingThis,
  playheadU,
  onAudition,
  onPause,
  onUpdateTransition,
  onOptimize,
}: TransitionDetailProps) {
  const [ddspSteps, setDdspSteps] = useState(120);
  const [optimizing, setOptimizing] = useState(false);
  const [pendingStyle, setPendingStyle] = useState<TransitionStyle | null>(null);

  const issues = issuesFor(audit, `transition:${index}`);

  const changeStyle = async (style: TransitionStyle) => {
    if (style === tr.style) return;
    setPendingStyle(style);
    try {
      await onUpdateTransition(index, { style });
    } finally {
      setPendingStyle(null);
    }
  };

  const optimize = async () => {
    setOptimizing(true);
    try {
      await onOptimize(index, ddspSteps, tr.style);
    } finally {
      setOptimizing(false);
    }
  };

  const imp = tr.metrics.ddsp_improvement_pct;
  const bassClash = tr.metrics.ddsp_bass_clash;
  const vocalOverlap = tr.metrics.vocal_overlap;

  return (
    <div className="space-y-6">
      {/* Cabeçalho + ação principal */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-fg tracking-[-0.01em] leading-snug">
            <span>{tr.from_name}</span>
            <ArrowRight className="inline w-4 h-4 mx-2 text-subtle align-[-2px]" aria-label="para" />
            <span>{tr.to_name}</span>
          </h2>
          <p className="mt-1 text-[13px] text-muted tabular-nums">
            Transição {index + 1} de {total} · {tr.beats} batidas ({tr.duration_sec.toFixed(1)} s) ·{' '}
            {tr.bpm_a.toFixed(0)} → {tr.bpm_b.toFixed(0)} BPM · tom {tr.key_a} → {tr.key_b}
          </p>
        </div>
        {isPlayingThis ? (
          <Button variant="primary" size="lg" onClick={onPause} icon={<Pause className="w-4 h-4 fill-current" />}>
            Pausar
          </Button>
        ) : (
          <Button
            variant="primary"
            size="lg"
            onClick={onAudition}
            loading={auditioning}
            icon={<Play className="w-4 h-4 fill-current" />}
          >
            {auditioning ? 'Preparando…' : 'Ouvir transição'}
          </Button>
        )}
      </div>

      {/* Diagnóstico */}
      {audit && <IssueList issues={issues} okText="Nenhum problema encontrado nesta transição." />}

      {/* Estilo */}
      <section aria-labelledby={`style-${index}`}>
        <h3 id={`style-${index}`} className="text-[13px] font-semibold text-fg mb-2">
          Estilo
        </h3>
        <div role="radiogroup" aria-labelledby={`style-${index}`} className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
          {(Object.keys(TRANSITION_STYLE_META) as TransitionStyle[]).map((st) => {
            const meta = TRANSITION_STYLE_META[st];
            const active = tr.style === st;
            const pending = pendingStyle === st;
            return (
              <button
                key={st}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={pendingStyle !== null}
                onClick={() => void changeStyle(st)}
                className={`px-3 py-2.5 rounded-lg border text-left transition-colors duration-150 cursor-pointer disabled:cursor-wait ${
                  active ? 'bg-accent-soft border-accent/50' : 'border-line hover:bg-raised hover:border-line-strong'
                } ${pending ? 'opacity-60' : ''}`}
              >
                <span className="flex items-baseline justify-between gap-2">
                  <span className="text-[13px] font-medium text-fg">{meta.title}</span>
                  <span className="text-[11px] text-subtle">{meta.dj}</span>
                </span>
                <span className="block mt-0.5 text-xs text-muted leading-snug">{meta.desc}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Duração + otimizar */}
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <FieldLabel value={`${tr.duration_sec.toFixed(1)} s`}>Duração em batidas</FieldLabel>
          <Segmented
            label="Duração da transição em batidas"
            value={tr.beats}
            onChange={(b) => void onUpdateTransition(index, { beats: b })}
            className="min-w-[240px]"
            options={[8, 16, 24, 32].map((b) => ({ value: b, label: String(b), title: `${b} batidas (${b / 4} compassos)` }))}
          />
        </div>
        <Button
          variant="secondary"
          onClick={() => void optimize()}
          loading={optimizing}
          icon={<RefreshCw className="w-4 h-4" />}
          title="Recalcula volumes, equalização e filtros desta transição"
        >
          {optimizing ? 'Otimizando…' : 'Otimizar de novo'}
        </Button>
      </section>

      {/* Avançado */}
      <Disclosure title="Avançado" hint="curvas, andamento, separação de faixas" className="border-t border-line pt-3">
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <FieldLabel htmlFor={`ramp-${index}`}>Ajuste de andamento</FieldLabel>
              <select
                id={`ramp-${index}`}
                value={tr.tempo_ramp}
                onChange={(e) => void onUpdateTransition(index, { tempo_ramp: e.target.value as RampCurve })}
                className={inputClass}
              >
                {(Object.keys(RAMP_LABELS) as RampCurve[]).map((r) => (
                  <option key={r} value={r}>
                    {RAMP_LABELS[r]}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <FieldLabel htmlFor={`stems-${index}`}>Separação de faixas</FieldLabel>
              <select
                id={`stems-${index}`}
                value={tr.use_stems ? tr.stem_mode : 'none'}
                onChange={(e) => {
                  const mode = e.target.value as StemMode;
                  void onUpdateTransition(index, { use_stems: mode !== 'none', stem_mode: mode });
                }}
                className={inputClass}
              >
                {(Object.keys(STEM_MODE_LABELS) as StemMode[]).map((m) => (
                  <option key={m} value={m}>
                    {STEM_MODE_LABELS[m]}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <FieldLabel value={`${ddspSteps} passos`}>Refinamento ao otimizar</FieldLabel>
              <input
                type="range"
                min={40}
                max={260}
                step={20}
                value={ddspSteps}
                aria-label="Passos de otimização"
                onChange={(e) => setDdspSteps(parseInt(e.target.value, 10))}
                className="studio-slider w-full mt-2"
              />
            </div>
          </div>

          <div>
            <h4 className="text-[13px] font-semibold text-fg mb-2">Curvas de automação</h4>
            <CurveEditor tr={tr} index={index} playheadU={playheadU} onUpdateTransition={onUpdateTransition} />
          </div>

          <div>
            <h4 className="text-[13px] font-semibold text-fg mb-2">Medições</h4>
            <dl className="grid grid-cols-2 lg:grid-cols-4 gap-x-6 gap-y-3 text-[13px]">
              <Metric
                label="Ganho sobre crossfade simples"
                title="Melhoria da otimização (DDSP) em relação a um crossfade equal-power"
                value={imp !== undefined ? `${imp >= 0 ? '+' : ''}${imp.toFixed(0)}%` : '—'}
              />
              <Metric
                label="Compatibilidade de tom"
                title={`Relação na roda de Camelot: ${tr.camelot_relation}`}
                value={`${Math.round(tr.camelot_score * 100)}%`}
              />
              <Metric
                label="Choque de grave"
                title={bassClash !== undefined ? `ddsp_bass_clash = ${bassClash.toFixed(4)}` : undefined}
                value={bassLevel(issues, bassClash)}
              />
              <Metric
                label="Vozes ao mesmo tempo"
                value={vocalOverlap === undefined ? '—' : `${Math.round(vocalOverlap * 100)}%`}
              />
              {tr.audition && (
                <Metric
                  label="Alinhamento do bumbo"
                  title={`Confiança ${(tr.audition.kick_confidence * 100).toFixed(0)}%`}
                  value={`${tr.audition.kick_shift_ms >= 0 ? '+' : ''}${tr.audition.kick_shift_ms} ms`}
                />
              )}
            </dl>
          </div>

          {tr.audition && tr.audition.mel_spectrogram.length > 0 && (
            <div>
              <h4 className="text-[13px] font-semibold text-fg mb-2">Espectro da última prévia</h4>
              <Spectrogram mel={tr.audition.mel_spectrogram} playheadU={playheadU} />
            </div>
          )}
        </div>
      </Disclosure>
    </div>
  );
}

/** Nível de choque de grave: segue a auditoria quando ela existe (mesmos limites do backend). */
function bassLevel(issues: PlainIssue[], bassClash: number | undefined): string {
  if (issues.some((i) => i.code === 'BASS_CLASH_HIGH')) return 'Alto';
  if (issues.some((i) => i.code === 'BASS_CLASH_MODERATE')) return 'Moderado';
  if (bassClash === undefined) return '—';
  return bassClash > 0.14 ? 'Alto' : bassClash > 0.085 ? 'Moderado' : 'Baixo';
}

function Metric({ label, value, title }: { label: string; value: string; title?: string }) {
  return (
    <div title={title}>
      <dt className="text-xs text-subtle">{label}</dt>
      <dd className="mt-0.5 text-fg tabular-nums">{value}</dd>
    </div>
  );
}

const LEVEL_ICON = {
  critical: AlertTriangle,
  warning: AlertTriangle,
  info: Info,
};

/** Lista de problemas da auditoria, em linguagem direta. */
export function IssueList({ issues, okText }: { issues: PlainIssue[]; okText: string }) {
  if (issues.length === 0) {
    return (
      <p className="flex items-center gap-2 text-[13px] text-ok">
        <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden />
        {okText}
      </p>
    );
  }
  return (
    <ul className="space-y-2.5">
      {issues.map((iss, i) => {
        const Icon = LEVEL_ICON[iss.level];
        return (
          <li key={`${iss.code}-${i}`} className="flex gap-2.5">
            <Icon className={`w-4 h-4 mt-0.5 shrink-0 ${LEVEL_TEXT_CLASS[iss.level]}`} aria-hidden />
            <div className="min-w-0">
              <p className="text-[13px] text-fg">
                <span className={`font-medium ${LEVEL_TEXT_CLASS[iss.level]}`}>{LEVEL_LABEL[iss.level]}:</span>{' '}
                {iss.title}
              </p>
              {iss.fix && <p className="text-xs text-muted mt-0.5 leading-relaxed">{iss.fix}</p>}
              <details className="mt-0.5">
                <summary className="text-[11px] text-subtle hover:text-muted cursor-pointer w-fit">Detalhe técnico</summary>
                <p className="selectable mt-1 text-[11px] text-subtle font-mono-studio leading-relaxed">{iss.technical}</p>
              </details>
            </div>
          </li>
        );
      })}
    </ul>
  );
}

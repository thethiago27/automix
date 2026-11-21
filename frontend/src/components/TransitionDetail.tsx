import { useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, Info, Pause, Play, RefreshCw } from 'lucide-react';
import type { MixAuditData, PlanTransition, RampCurve, StemMode, TransitionStyle } from '../types/studio';
import { issuesFor, LEVEL_LABEL, LEVEL_TEXT_CLASS, type PlainIssue } from '../utils/audit';
import { RAMP_LABELS, STEM_MODE_LABELS, TRANSITION_STYLE_META } from '../utils/music';
import { CurveEditor, Spectrogram } from './CurveEditor';
import { Button, CamelotBadge, Disclosure, FieldLabel, Segmented, inputClass } from './ui';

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
  const bpmDiffPct = tr.bpm_a > 0 ? ((tr.bpm_b - tr.bpm_a) / tr.bpm_a) * 100 : 0;
  const activeStyleMeta = TRANSITION_STYLE_META[tr.style];
  const bassText = bassLevel(issues, bassClash);

  return (
    <div className="space-y-6">
      {/* Cabeçalho Dual-Deck A → B */}
      <div className="studio-panel rounded-xl p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-mono-studio font-bold tracking-widest uppercase px-2 py-0.5 rounded bg-well border border-line text-accent">
              Transição {index + 1} / {total}
            </span>
            <span
              className="text-[10px] font-mono-studio font-bold tracking-wider uppercase px-2 py-0.5 rounded border"
              style={{
                color: activeStyleMeta.color,
                borderColor: `${activeStyleMeta.color}44`,
                backgroundColor: `${activeStyleMeta.color}18`,
              }}
            >
              {activeStyleMeta.dj}
            </span>
            <span className="text-xs font-mono-studio text-muted">
              {tr.beats} batidas · {tr.duration_sec.toFixed(1)} s
            </span>
          </div>

          {isPlayingThis ? (
            <Button variant="primary" size="lg" onClick={onPause} icon={<Pause className="w-4 h-4 fill-current" />}>
              Pausar prévia
            </Button>
          ) : (
            <Button
              variant="primary"
              size="lg"
              onClick={onAudition}
              loading={auditioning}
              icon={<Play className="w-4 h-4 fill-current" />}
            >
              {auditioning ? 'Renderizando…' : 'Ouvir transição'}
            </Button>
          )}
        </div>

        {/* Cartões Deck A → Deck B */}
        <div className="grid grid-cols-1 md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-3">
          <div className="studio-well rounded-lg p-3 border-l-2 border-l-accent">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-mono-studio font-bold tracking-widest uppercase text-accent">
                Deck A · Saindo
              </span>
              <div className="flex items-center gap-1.5">
                <CamelotBadge musicalKey={tr.key_a} size="xs" />
                <span className="text-xs font-mono-studio text-muted">{tr.bpm_a.toFixed(1)} BPM</span>
              </div>
            </div>
            <p className="mt-1 text-sm font-semibold text-fg truncate" title={tr.from_name}>
              {tr.from_name}
            </p>
          </div>

          <div className="flex md:flex-col items-center justify-center gap-1 px-1">
            <div className="w-7 h-7 rounded-full bg-well border border-line flex items-center justify-center text-muted">
              <ArrowRight className="w-3.5 h-3.5" aria-label="para" />
            </div>
            <span className="text-[10px] font-mono-studio text-subtle">
              {bpmDiffPct >= 0 ? '+' : ''}
              {bpmDiffPct.toFixed(1)}%
            </span>
          </div>

          <div className="studio-well rounded-lg p-3 border-l-2 border-l-deck-b">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-mono-studio font-bold tracking-widest uppercase text-deck-b">
                Deck B · Entrando
              </span>
              <div className="flex items-center gap-1.5">
                <CamelotBadge musicalKey={tr.key_b} size="xs" />
                <span className="text-xs font-mono-studio text-muted">{tr.bpm_b.toFixed(1)} BPM</span>
              </div>
            </div>
            <p className="mt-1 text-sm font-semibold text-fg truncate" title={tr.to_name}>
              {tr.to_name}
            </p>
          </div>
        </div>

        {/* Telemetria rápida da transição */}
        <dl className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-2">
          <TelemetryCard
            label="Ganho DDSP"
            title="Melhoria da otimização (DDSP) em relação a um crossfade equal-power"
            value={imp !== undefined ? `${imp >= 0 ? '+' : ''}${imp.toFixed(0)}%` : '—'}
            tone={imp !== undefined ? (imp >= 10 ? 'ok' : imp >= 0 ? 'neutral' : 'warn') : 'neutral'}
          />
          <TelemetryCard
            label="Harmonia"
            title={`Relação na roda de Camelot: ${tr.camelot_relation}`}
            value={`${Math.round(tr.camelot_score * 100)}%`}
            tone={tr.camelot_score >= 0.85 ? 'ok' : tr.camelot_score >= 0.65 ? 'warn' : 'bad'}
          />
          <TelemetryCard
            label="Choque de grave"
            title={bassClash !== undefined ? `ddsp_bass_clash = ${bassClash.toFixed(4)}` : undefined}
            value={bassText}
            tone={bassText === 'Baixo' ? 'ok' : bassText === 'Moderado' ? 'warn' : bassText === 'Alto' ? 'bad' : 'neutral'}
          />
          <TelemetryCard
            label="Vozes juntas"
            value={vocalOverlap === undefined ? '—' : `${Math.round(vocalOverlap * 100)}%`}
            tone={vocalOverlap !== undefined && vocalOverlap > 0.45 ? 'warn' : 'neutral'}
          />
          {tr.audition && (
            <TelemetryCard
              label="Bumbo (kick)"
              title={`Confiança ${(tr.audition.kick_confidence * 100).toFixed(0)}%`}
              value={`${tr.audition.kick_shift_ms >= 0 ? '+' : ''}${tr.audition.kick_shift_ms} ms`}
              tone={Math.abs(tr.audition.kick_shift_ms) <= 12 ? 'ok' : 'warn'}
            />
          )}
        </dl>
      </div>

      {/* Diagnóstico */}
      {audit && <IssueList issues={issues} okText="Nenhum problema encontrado nesta transição." />}

      {/* Estilo */}
      <section aria-labelledby={`style-${index}`}>
        <h3 id={`style-${index}`} className="text-[13px] font-semibold text-fg mb-2.5">
          Estilo da transição
        </h3>
        <div role="radiogroup" aria-labelledby={`style-${index}`} className="grid grid-cols-1 sm:grid-cols-2 gap-2">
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
                style={active ? { borderColor: `${meta.color}88`, backgroundColor: `${meta.color}16` } : undefined}
                className={`relative px-3.5 py-2.5 rounded-xl border text-left transition-all duration-150 cursor-pointer disabled:cursor-wait overflow-hidden ${
                  active
                    ? 'shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                    : 'bg-panel/70 border-line hover:bg-raised hover:border-line-strong'
                } ${pending ? 'opacity-60' : ''}`}
              >
                <span
                  aria-hidden
                  className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full transition-opacity"
                  style={{ backgroundColor: meta.color, opacity: active ? 1 : 0.45 }}
                />
                <span className="flex items-baseline justify-between gap-2 pl-1.5">
                  <span className="text-[13px] font-semibold text-fg">{meta.title}</span>
                  <span
                    className="text-[10px] font-mono-studio font-semibold uppercase tracking-wider"
                    style={{ color: active ? meta.color : 'var(--color-subtle)' }}
                  >
                    {meta.dj}
                  </span>
                </span>
                <span className="block mt-0.5 pl-1.5 text-xs text-muted leading-snug">{meta.desc}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Duração + otimizar */}
      <section className="studio-panel rounded-xl p-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <FieldLabel value={`${tr.duration_sec.toFixed(1)} s`}>Duração em batidas</FieldLabel>
          <Segmented
            label="Duração da transição em batidas"
            value={tr.beats}
            onChange={(b) => void onUpdateTransition(index, { beats: b })}
            className="min-w-[260px]"
            options={[8, 16, 24, 32].map((b) => ({
              value: b,
              label: `${b}b`,
              title: `${b} batidas (${b / 4} compassos)`,
            }))}
          />
        </div>
        <Button
          variant="secondary"
          onClick={() => void optimize()}
          loading={optimizing}
          icon={<RefreshCw className="w-4 h-4" />}
          title="Recalcula volumes, equalização e filtros desta transição"
        >
          {optimizing ? 'Otimizando…' : 'Otimizar curvas DDSP'}
        </Button>
      </section>

      {/* Avançado: Curvas de automação, Stems, Rampa, Espectrograma */}
      <Disclosure title="Curvas e controles avançados" hint="automação de EQ/filtro, rampa de BPM, stems" className="border-t border-line pt-3">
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

          <div className="studio-panel rounded-xl p-4">
            <h4 className="text-[13px] font-semibold text-fg mb-2">Curvas de automação</h4>
            <CurveEditor tr={tr} index={index} playheadU={playheadU} onUpdateTransition={onUpdateTransition} />
          </div>

          {tr.audition && tr.audition.mel_spectrogram.length > 0 && (
            <div className="studio-panel rounded-xl p-4">
              <h4 className="text-[13px] font-semibold text-fg mb-2">Espectro da última prévia</h4>
              <Spectrogram mel={tr.audition.mel_spectrogram} playheadU={playheadU} />
            </div>
          )}
        </div>
      </Disclosure>
    </div>
  );
}

function TelemetryCard({
  label,
  value,
  title,
  tone = 'neutral',
}: {
  label: string;
  value: string;
  title?: string;
  tone?: 'ok' | 'warn' | 'bad' | 'neutral';
}) {
  const toneClass =
    tone === 'ok'
      ? 'text-ok'
      : tone === 'warn'
        ? 'text-warn'
        : tone === 'bad'
          ? 'text-bad'
          : 'text-fg';
  return (
    <div title={title} className="studio-well rounded-lg px-2.5 py-2">
      <dt className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle truncate">{label}</dt>
      <dd className={`mt-0.5 text-sm font-mono-studio font-semibold ${toneClass}`}>{value}</dd>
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

const LEVEL_ICON = {
  critical: AlertTriangle,
  warning: AlertTriangle,
  info: Info,
};

/** Lista de problemas da auditoria, em linguagem direta. */
export function IssueList({ issues, okText }: { issues: PlainIssue[]; okText: string }) {
  if (issues.length === 0) {
    return (
      <p className="flex items-center gap-2 text-[13px] text-ok px-3 py-2 rounded-lg bg-ok/8 border border-ok/20">
        <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden />
        {okText}
      </p>
    );
  }
  return (
    <ul className="space-y-2">
      {issues.map((iss, i) => {
        const Icon = LEVEL_ICON[iss.level];
        const borderTone =
          iss.level === 'critical'
            ? 'border-bad/30 bg-bad/6'
            : iss.level === 'warning'
              ? 'border-warn/25 bg-warn/6'
              : 'border-line bg-well/50';
        return (
          <li key={`${iss.code}-${i}`} className={`flex gap-2.5 p-3 rounded-lg border ${borderTone}`}>
            <Icon className={`w-4 h-4 mt-0.5 shrink-0 ${LEVEL_TEXT_CLASS[iss.level]}`} aria-hidden />
            <div className="min-w-0">
              <p className="text-[13px] text-fg">
                <span className={`font-semibold ${LEVEL_TEXT_CLASS[iss.level]}`}>{LEVEL_LABEL[iss.level]}:</span>{' '}
                {iss.title}
              </p>
              {iss.fix && <p className="text-xs text-muted mt-0.5 leading-relaxed">{iss.fix}</p>}
              <details className="mt-1">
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

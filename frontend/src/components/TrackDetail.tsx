import { Flame, Minus, Pause, Play, Plus, Wand2 } from 'lucide-react';
import type { MixAuditData, PlanTrackEntry, TrackWaveformData } from '../types/studio';
import { issuesFor } from '../utils/audit';
import { EFFECT_META, SECTION_META, formatTime } from '../utils/music';
import { IssueList } from './TransitionDetail';
import { Button, CamelotBadge, FieldLabel, IconButton, Segmented } from './ui';
import { WaveformCanvas } from './WaveformCanvas';

interface TrackDetailProps {
  entry: PlanTrackEntry;
  index: number;
  total: number;
  beatsCount: number;
  keyName: string | null;
  waveform: TrackWaveformData | null;
  audit: MixAuditData | null;
  isPlaying: boolean;
  playheadSec: number | null;
  canPlay: boolean;
  onPlay: (sec?: number) => void;
  onPause: () => void;
  onUpdatePlanTrack: (trackIndex: number, patch: Record<string, unknown>) => Promise<void>;
  onOpenFx: (() => void) | null;
}

export function TrackDetail({
  entry,
  index,
  total,
  beatsCount,
  keyName,
  waveform,
  audit,
  isPlaying,
  playheadSec,
  canPlay,
  onPlay,
  onPause,
  onUpdatePlanTrack,
  onOpenFx,
}: TrackDetailProps) {
  const issues = issuesFor(audit, `track:${entry.id}`);
  const update = (patch: Record<string, unknown>) => void onUpdatePlanTrack(index, patch);
  const lastBeat = Math.max(entry.cue_out, (beatsCount || entry.total_beats) - 1);

  return (
    <div className="space-y-6">
      {/* Cabeçalho do Deck da Faixa */}
      <div className="studio-panel rounded-xl p-4 flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2 mb-1.5">
            <span className="text-[10px] font-mono-studio font-bold tracking-widest uppercase px-2 py-0.5 rounded bg-well border border-line text-accent">
              Faixa {index + 1} / {total}
            </span>
            <CamelotBadge musicalKey={entry.key} title={keyName ?? entry.key} size="sm" />
            <span className="text-xs font-mono-studio text-fg px-1.5 py-0.5 rounded bg-well border border-line">
              {entry.bpm.toFixed(1)} BPM
            </span>
            <span className="text-xs font-mono-studio text-muted">{entry.lufs.toFixed(1)} LUFS</span>
            {entry.drop !== null && (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono-studio text-cue px-1.5 py-0.5 rounded bg-cue/12 border border-cue/30">
                <Flame className="w-3 h-3" aria-hidden />
                Drop B{entry.drop}
              </span>
            )}
          </div>
          <h2 className="text-lg font-semibold text-fg tracking-[-0.015em] leading-snug truncate">{entry.name}</h2>
          <p className="mt-0.5 text-xs font-mono-studio text-subtle">
            {keyName ? `${keyName} · ` : ''}toca {formatTime(entry.playable_sec)} de {formatTime(entry.duration_sec)}
          </p>
        </div>

        {isPlaying ? (
          <Button variant="primary" size="lg" onClick={onPause} icon={<Pause className="w-4 h-4 fill-current" />}>
            Pausar
          </Button>
        ) : (
          <Button
            variant="primary"
            size="lg"
            disabled={!canPlay}
            onClick={() => onPlay(entry.cue_in_sec)}
            icon={<Play className="w-4 h-4 fill-current" />}
          >
            Ouvir da entrada
          </Button>
        )}
      </div>

      {audit && issues.length > 0 && <IssueList issues={issues} okText="" />}

      {/* Forma de onda RGB + legenda de seções */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="text-muted">Arraste ENTRADA / SAÍDA ou clique em qualquer ponto para ouvir no Deck DJ.</span>
          <div className="flex flex-wrap items-center gap-2 font-mono-studio text-[10px]">
            {(Object.keys(SECTION_META) as (keyof typeof SECTION_META)[]).map((k) => (
              <span key={k} className="inline-flex items-center gap-1 text-subtle">
                <span className="w-2 h-2 rounded-xs" style={{ backgroundColor: SECTION_META[k].color }} aria-hidden />
                {SECTION_META[k].label}
              </span>
            ))}
          </div>
        </div>

        {waveform ? (
          <WaveformCanvas
            data={waveform}
            cueIn={entry.cue_in}
            cueOut={entry.cue_out}
            fxSpecs={entry.fx}
            playheadSec={playheadSec}
            height={186}
            onSeekSec={(sec) => onPlay(sec)}
            onChangeCues={(cIn, cOut) => update({ cue_in: cIn, cue_out: cOut })}
          />
        ) : (
          <div className="h-[186px] rounded-xl studio-well flex items-center justify-center text-[13px] text-subtle">
            {canPlay ? 'Carregando forma de onda RGB…' : 'Esta música não está na biblioteca.'}
          </div>
        )}
      </div>

      {/* Controles de CUE In / CUE Out / Pitch */}
      <div className="studio-panel rounded-xl p-4 flex flex-wrap items-start gap-x-6 gap-y-4">
        <CueControl
          label="Entrada (Cue In)"
          accent="cyan"
          seconds={entry.cue_in_sec}
          beat={entry.cue_in}
          onBack={() => update({ cue_in: Math.max(0, entry.cue_in - 4) })}
          onForward={() => update({ cue_in: Math.min(entry.cue_out - 8, entry.cue_in + 4) })}
          canBack={entry.cue_in > 0}
          canForward={entry.cue_in + 4 <= entry.cue_out - 8}
        />
        <CueControl
          label="Saída (Cue Out)"
          accent="coral"
          seconds={entry.cue_out_sec}
          beat={entry.cue_out}
          onBack={() => update({ cue_out: Math.max(entry.cue_in + 8, entry.cue_out - 4) })}
          onForward={() => update({ cue_out: Math.min(lastBeat, entry.cue_out + 4) })}
          canBack={entry.cue_out - 4 >= entry.cue_in + 8}
          canForward={entry.cue_out < lastBeat}
        />
        <div>
          <FieldLabel>Ajuste de tom (Semitons)</FieldLabel>
          <Segmented
            label="Ajuste de tom"
            value={entry.pitch_shift_semitones}
            onChange={(st) => update({ pitch_shift_semitones: st })}
            options={[
              { value: -1, label: '−1 st', title: 'Descer 1 semitom' },
              { value: 0, label: 'Original' },
              { value: 1, label: '+1 st', title: 'Subir 1 semitom' },
            ]}
          />
        </div>
      </div>

      {/* Efeitos na faixa */}
      <section aria-labelledby={`fx-${entry.id}`} className="studio-panel rounded-xl p-4">
        <div className="flex items-center justify-between gap-3 mb-2.5">
          <h3 id={`fx-${entry.id}`} className="text-[13px] font-semibold text-fg">
            Efeitos nesta música
          </h3>
          {onOpenFx && (
            <Button size="sm" variant="secondary" onClick={onOpenFx} icon={<Wand2 className="w-3.5 h-3.5 text-fx" />}>
              Abrir FX Lab
            </Button>
          )}
        </div>
        {entry.fx.length === 0 ? (
          <p className="text-[13px] text-subtle">Nenhum efeito agendado nesta faixa.</p>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {entry.fx.map((fx, i) => {
              const meta = EFFECT_META[fx.kind];
              return (
                <li
                  key={`${fx.kind}-${fx.at_beat}-${i}`}
                  className="text-xs px-2.5 py-1.5 rounded-lg studio-well text-muted font-mono-studio flex items-center gap-2"
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: meta?.color ?? '#a78bfa' }} aria-hidden />
                  <span className="font-sans font-medium text-fg">{meta?.title ?? fx.kind}</span>
                  <span>
                    B{fx.at_beat} · {fx.duration_beats}b
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}

function CueControl({
  label,
  accent,
  seconds,
  beat,
  onBack,
  onForward,
  canBack,
  canForward,
}: {
  label: string;
  accent: 'cyan' | 'coral';
  seconds: number;
  beat: number;
  onBack: () => void;
  onForward: () => void;
  canBack: boolean;
  canForward: boolean;
}) {
  return (
    <div>
      <FieldLabel>
        <span className="inline-flex items-center gap-1.5">
          <span className={`w-2 h-2 rounded-full ${accent === 'cyan' ? 'bg-accent' : 'bg-deck-b'}`} aria-hidden />
          {label}
        </span>
      </FieldLabel>
      <div className="flex items-center gap-1 rounded-lg studio-well p-0.5">
        <IconButton label={`${label}: voltar 1 compasso`} onClick={onBack} disabled={!canBack} className="w-7 h-7">
          <Minus className="w-3.5 h-3.5" />
        </IconButton>
        <span className="min-w-[104px] text-center text-xs font-mono-studio">
          <span className="text-fg font-semibold">{formatTime(seconds)}</span>
          <span className="text-subtle"> · B{beat}</span>
        </span>
        <IconButton label={`${label}: avançar 1 compasso`} onClick={onForward} disabled={!canForward} className="w-7 h-7">
          <Plus className="w-3.5 h-3.5" />
        </IconButton>
      </div>
    </div>
  );
}

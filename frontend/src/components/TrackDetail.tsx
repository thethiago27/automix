import { Minus, Pause, Play, Plus, Wand2 } from 'lucide-react';
import type { MixAuditData, PlanTrackEntry, TrackWaveformData } from '../types/studio';
import { issuesFor } from '../utils/audit';
import { EFFECT_META, formatTime } from '../utils/music';
import { IssueList } from './TransitionDetail';
import { Button, FieldLabel, IconButton, Segmented } from './ui';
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
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-fg tracking-[-0.01em] leading-snug">{entry.name}</h2>
          <p className="mt-1 text-[13px] text-muted tabular-nums">
            Música {index + 1} de {total} · {entry.bpm.toFixed(1)} BPM · tom {entry.key}
            {keyName ? ` (${keyName})` : ''} · toca {formatTime(entry.playable_sec)}
          </p>
        </div>
        {isPlaying ? (
          <Button variant="secondary" size="lg" onClick={onPause} icon={<Pause className="w-4 h-4 fill-current" />}>
            Pausar
          </Button>
        ) : (
          <Button
            variant="secondary"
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

      <div>
        {waveform ? (
          <WaveformCanvas
            data={waveform}
            cueIn={entry.cue_in}
            cueOut={entry.cue_out}
            fxSpecs={entry.fx}
            playheadSec={playheadSec}
            height={176}
            onSeekSec={(sec) => onPlay(sec)}
            onChangeCues={(cIn, cOut) => update({ cue_in: cIn, cue_out: cOut })}
          />
        ) : (
          <div className="h-[176px] rounded-lg bg-base border border-line flex items-center justify-center text-[13px] text-subtle">
            {canPlay ? 'Carregando forma de onda…' : 'Esta música não está na biblioteca.'}
          </div>
        )}
        <p className="mt-2 text-xs text-subtle">
          Arraste as marcas de entrada e saída na forma de onda, ou use os botões abaixo. Clique para ouvir daquele ponto.
        </p>
      </div>

      <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
        <CueControl
          label="Entrada"
          seconds={entry.cue_in_sec}
          beat={entry.cue_in}
          onBack={() => update({ cue_in: Math.max(0, entry.cue_in - 4) })}
          onForward={() => update({ cue_in: Math.min(entry.cue_out - 8, entry.cue_in + 4) })}
          canBack={entry.cue_in > 0}
          canForward={entry.cue_in + 4 <= entry.cue_out - 8}
        />
        <CueControl
          label="Saída"
          seconds={entry.cue_out_sec}
          beat={entry.cue_out}
          onBack={() => update({ cue_out: Math.max(entry.cue_in + 8, entry.cue_out - 4) })}
          onForward={() => update({ cue_out: Math.min(lastBeat, entry.cue_out + 4) })}
          canBack={entry.cue_out - 4 >= entry.cue_in + 8}
          canForward={entry.cue_out < lastBeat}
        />
        <div>
          <FieldLabel>Tom</FieldLabel>
          <Segmented
            label="Ajuste de tom"
            value={entry.pitch_shift_semitones}
            onChange={(st) => update({ pitch_shift_semitones: st })}
            options={[
              { value: -1, label: '−1', title: 'Descer 1 semitom' },
              { value: 0, label: 'Original' },
              { value: 1, label: '+1', title: 'Subir 1 semitom' },
            ]}
          />
        </div>
      </div>

      <section aria-labelledby={`fx-${entry.id}`} className="border-t border-line pt-5">
        <div className="flex items-center justify-between gap-3 mb-2">
          <h3 id={`fx-${entry.id}`} className="text-[13px] font-semibold text-fg">
            Efeitos nesta música
          </h3>
          {onOpenFx && (
            <Button size="sm" variant="ghost" onClick={onOpenFx} icon={<Wand2 className="w-3.5 h-3.5" />}>
              Adicionar efeito
            </Button>
          )}
        </div>
        {entry.fx.length === 0 ? (
          <p className="text-[13px] text-subtle">Nenhum efeito.</p>
        ) : (
          <ul className="flex flex-wrap gap-1.5">
            {entry.fx.map((fx, i) => (
              <li
                key={`${fx.kind}-${fx.at_beat}-${i}`}
                className="text-xs px-2 py-1 rounded-md bg-raised border border-line text-muted tabular-nums"
              >
                <span className="text-fg">{EFFECT_META[fx.kind]?.title ?? fx.kind}</span> · batida {fx.at_beat},{' '}
                {fx.duration_beats} batidas
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

function CueControl({
  label,
  seconds,
  beat,
  onBack,
  onForward,
  canBack,
  canForward,
}: {
  label: string;
  seconds: number;
  beat: number;
  onBack: () => void;
  onForward: () => void;
  canBack: boolean;
  canForward: boolean;
}) {
  return (
    <div>
      <FieldLabel>{label}</FieldLabel>
      <div className="flex items-center gap-1 rounded-lg bg-base border border-line p-0.5">
        <IconButton label={`${label}: voltar 1 compasso`} onClick={onBack} disabled={!canBack} className="w-7 h-7">
          <Minus className="w-3.5 h-3.5" />
        </IconButton>
        <span className="min-w-[88px] text-center text-[13px] tabular-nums">
          <span className="text-fg">{formatTime(seconds)}</span>
          <span className="text-subtle"> · batida {beat}</span>
        </span>
        <IconButton label={`${label}: avançar 1 compasso`} onClick={onForward} disabled={!canForward} className="w-7 h-7">
          <Plus className="w-3.5 h-3.5" />
        </IconButton>
      </div>
    </div>
  );
}

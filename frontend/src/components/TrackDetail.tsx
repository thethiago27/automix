import { useState } from 'react';
import { Disc3, Flame, Minus, Pause, Play, Plus, Repeat, Scissors, Sparkles, Wand2, X } from 'lucide-react';
import type { BeatCut, LoopMode, LoopSpec, MixAuditData, PlanTrackEntry, TrackWaveformData } from '../types/studio';
import { issuesFor } from '../utils/audit';
import { EFFECT_META, LOOP_MODE_LABELS, SECTION_META, formatTime } from '../utils/music';
import { IssueList } from './TransitionDetail';
import { Button, CamelotBadge, FieldLabel, IconButton, Segmented, inputClass } from './ui';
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
  onOpenConsole: (() => void) | null;
}

const HIGHLIGHT_LABELS: Record<string, string> = {
  buildup_to_drop: 'Subida + Drop',
  main_drop: 'Drop Principal',
  peak_chorus: 'Refrão / Pico',
  peak_energy: 'Máxima Energia',
};

const LOOP_CANDIDATE_LABELS: Record<string, string> = {
  instrumental_groove: 'Groove Instrumental',
  vocal_hook: 'Hook Vocal',
  buildup_groove: 'Groove de Subida',
};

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
  onOpenConsole,
}: TrackDetailProps) {
  const issues = issuesFor(audit, `track:${entry.id}`);
  const update = (patch: Record<string, unknown>) => void onUpdatePlanTrack(index, patch);
  const lastBeat = Math.max(entry.cue_out, (beatsCount || entry.total_beats) - 1);

  const [newLoopStart, setNewLoopStart] = useState<number>(Math.max(entry.cue_in + 8, Math.min(entry.cue_out - 8, entry.cue_in + 16)));
  const [newLoopLen, setNewLoopLen] = useState<number>(4);
  const [newLoopRepeats, setNewLoopRepeats] = useState<number>(2);
  const [newLoopMode, setNewLoopMode] = useState<LoopMode>('repeat');

  const [newCutFrom, setNewCutFrom] = useState<number>(Math.max(entry.cue_in + 8, Math.floor((entry.cue_in + entry.cue_out) / 2) - 8));
  const [newCutTo, setNewCutTo] = useState<number>(Math.min(entry.cue_out - 8, Math.floor((entry.cue_in + entry.cue_out) / 2) + 8));

  const loops = entry.loops ?? [];
  const cuts = entry.cuts ?? [];
  const highlights = entry.highlights ?? [];
  const loopCandidates = entry.loop_candidates ?? [];

  const addLoop = (lp: LoopSpec) => {
    update({ loops: [...loops, lp] });
  };

  const removeLoop = (idx: number) => {
    update({ loops: loops.filter((_, i) => i !== idx) });
  };

  const addCut = (cut: BeatCut) => {
    if (cut.end_beat - cut.start_beat < 4) return;
    if (cut.start_beat <= entry.cue_in || cut.end_beat >= entry.cue_out) return;
    const next = [...cuts, cut].sort((a, b) => a.start_beat - b.start_beat);
    update({ cuts: next });
  };

  const removeCut = (idx: number) => {
    update({ cuts: cuts.filter((_, i) => i !== idx) });
  };

  const removeFx = (idx: number) => {
    update({ fx: entry.fx.filter((_, i) => i !== idx) });
  };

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

        <div className="flex items-center gap-2">
          {onOpenConsole && (
            <Button
              variant="secondary"
              size="lg"
              disabled={!canPlay}
              onClick={onOpenConsole}
              icon={<Disc3 className="w-4 h-4 text-accent" />}
              title="Abrir esta faixa na Mesa de DJ ao vivo"
            >
              Mesa DJ
            </Button>
          )}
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
            loops={loops}
            cuts={cuts}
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

      {/* Controles de CUE In / CUE Out / Pitch + Atalhos de Highlights */}
      <div className="studio-panel rounded-xl p-4 space-y-4">
        <div className="flex flex-wrap items-start gap-x-6 gap-y-4">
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

        {/* Seleção Inteligente de Trechos (Highlights detectados) */}
        {highlights.length > 0 && (
          <div className="pt-3 border-t border-line/70 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-muted flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-accent" aria-hidden />
                Seleção rápida de trecho (Highlights detectados)
              </span>
              <button
                type="button"
                onClick={() => update({ cue_in: 0, cue_out: lastBeat })}
                className="text-[11px] text-subtle hover:text-fg cursor-pointer"
              >
                Usar música inteira
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {highlights.slice(0, 4).map((hl, idx) => {
                const active = entry.cue_in === hl.start_beat && entry.cue_out === hl.end_beat;
                return (
                  <button
                    key={`${hl.label}-${hl.start_beat}-${idx}`}
                    type="button"
                    onClick={() => update({ cue_in: hl.start_beat, cue_out: Math.min(lastBeat, hl.end_beat) })}
                    className={`px-2.5 py-1.5 rounded-lg border text-xs transition-all cursor-pointer flex items-center gap-2 ${
                      active
                        ? 'bg-accent-soft border-accent/55 text-fg'
                        : 'bg-well/70 border-line text-muted hover:text-fg hover:border-line-strong'
                    }`}
                  >
                    <span className="font-medium text-fg">{HIGHLIGHT_LABELS[hl.label] ?? hl.label}</span>
                    <span className="font-mono-studio text-[11px] text-subtle">
                      B{hl.start_beat}→B{hl.end_beat}
                    </span>
                    <span className="font-mono-studio text-[10px] text-accent">
                      {Math.round(hl.score * 100)}%
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Loops & Repetições Criativas */}
      <section aria-labelledby={`loops-${entry.id}`} className="studio-panel rounded-xl p-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <h3 id={`loops-${entry.id}`} className="text-[13px] font-semibold text-fg flex items-center gap-1.5">
            <Repeat className="w-3.5 h-3.5 text-accent" aria-hidden />
            Loops & Repetições nesta música
          </h3>
          <span className="text-[11px] font-mono-studio text-subtle">{loops.length} agendado(s)</span>
        </div>

        {loops.length > 0 ? (
          <ul className="flex flex-wrap gap-2">
            {loops.map((lp, i) => (
              <li
                key={`${lp.at_beat}-${lp.length_beats}-${i}`}
                className="text-xs pl-2.5 pr-1.5 py-1 rounded-lg studio-well text-muted font-mono-studio flex items-center gap-2 border border-accent/25"
              >
                <span className="w-2 h-2 rounded-full bg-accent" aria-hidden />
                <span className="font-sans font-medium text-fg">{LOOP_MODE_LABELS[lp.mode] ?? lp.mode}</span>
                <span>
                  B{lp.at_beat} · {lp.length_beats}b ×{lp.repeats}
                </span>
                <button
                  type="button"
                  onClick={() => removeLoop(i)}
                  aria-label="Remover loop"
                  className="p-0.5 rounded hover:bg-bad/20 text-subtle hover:text-bad cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-xs text-subtle">Nenhum loop solo agendado. Escolha um groove detectado ou adicione abaixo.</p>
        )}

        {/* Sugestões automáticas de grooves loopáveis */}
        {loopCandidates.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-subtle mr-1">Grooves detectados:</span>
            {loopCandidates.slice(0, 4).map((cand, idx) => (
              <button
                key={`${cand.start_beat}-${cand.length_beats}-${idx}`}
                type="button"
                onClick={() =>
                  addLoop({
                    at_beat: cand.start_beat,
                    length_beats: cand.length_beats,
                    repeats: 2,
                    mode: cand.kind === 'buildup_groove' ? 'ramp_hpf' : 'repeat',
                    role: cand.kind === 'buildup_groove' ? 'buildup_roll' : 'solo_hook',
                  })
                }
                className="px-2 py-1 rounded-md bg-well border border-line text-[11px] text-muted hover:text-accent hover:border-accent/45 transition-colors cursor-pointer"
              >
                + {LOOP_CANDIDATE_LABELS[cand.kind] ?? cand.kind} (B{cand.start_beat}, {cand.length_beats}b)
              </button>
            ))}
          </div>
        )}

        {/* Adicionar Loop manual */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 border-t border-line/60 items-end">
          <div>
            <FieldLabel>Batida início</FieldLabel>
            <input
              type="number"
              min={entry.cue_in}
              max={Math.max(entry.cue_in, entry.cue_out - 4)}
              value={newLoopStart}
              onChange={(e) => setNewLoopStart(Number(e.target.value))}
              className={`${inputClass} font-mono-studio`}
            />
          </div>
          <div>
            <FieldLabel>Tamanho</FieldLabel>
            <select
              value={newLoopLen}
              onChange={(e) => setNewLoopLen(Number(e.target.value))}
              className={inputClass}
            >
              {[1, 2, 4, 8, 16].map((n) => (
                <option key={n} value={n}>
                  {n} batida{n > 1 ? 's' : ''}
                </option>
              ))}
            </select>
          </div>
          <div>
            <FieldLabel>Repetições</FieldLabel>
            <select
              value={newLoopRepeats}
              onChange={(e) => setNewLoopRepeats(Number(e.target.value))}
              className={inputClass}
            >
              {[2, 3, 4, 6, 8].map((r) => (
                <option key={r} value={r}>
                  ×{r}
                </option>
              ))}
            </select>
          </div>
          <div>
            <FieldLabel>Modo</FieldLabel>
            <select
              value={newLoopMode}
              onChange={(e) => setNewLoopMode(e.target.value as LoopMode)}
              className={inputClass}
            >
              {(Object.keys(LOOP_MODE_LABELS) as LoopMode[]).map((m) => (
                <option key={m} value={m}>
                  {LOOP_MODE_LABELS[m]}
                </option>
              ))}
            </select>
          </div>
          <Button
            variant="secondary"
            onClick={() =>
              addLoop({
                at_beat: Math.max(entry.cue_in, Math.min(entry.cue_out - newLoopLen, newLoopStart)),
                length_beats: newLoopLen,
                repeats: newLoopRepeats,
                mode: newLoopMode,
                role: newLoopMode === 'roll_halving' ? 'buildup_roll' : 'solo_hook',
              })
            }
          >
            + Loop
          </Button>
        </div>
      </section>

      {/* Cortes Internos (Pular trechos parados) */}
      <section aria-labelledby={`cuts-${entry.id}`} className="studio-panel rounded-xl p-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <h3 id={`cuts-${entry.id}`} className="text-[13px] font-semibold text-fg flex items-center gap-1.5">
            <Scissors className="w-3.5 h-3.5 text-deck-b" aria-hidden />
            Cortes Internos (pular trechos parados)
          </h3>
          <span className="text-[11px] font-mono-studio text-subtle">{cuts.length} corte(s)</span>
        </div>

        {cuts.length > 0 ? (
          <ul className="flex flex-wrap gap-2">
            {cuts.map((c, i) => (
              <li
                key={`${c.start_beat}-${c.end_beat}-${i}`}
                className="text-xs pl-2.5 pr-1.5 py-1 rounded-lg studio-well text-muted font-mono-studio flex items-center gap-2 border border-deck-b/30"
              >
                <span className="w-2 h-2 rounded-full bg-deck-b" aria-hidden />
                <span className="text-fg font-semibold">
                  B{c.start_beat} → B{c.end_beat}
                </span>
                <span className="text-subtle">({c.end_beat - c.start_beat}b)</span>
                {c.reason && <span className="font-sans text-subtle">· {c.reason}</span>}
                <button
                  type="button"
                  onClick={() => removeCut(i)}
                  aria-label="Remover corte"
                  className="p-0.5 rounded hover:bg-bad/20 text-subtle hover:text-bad cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-xs text-subtle">
            Nenhum corte interno. Pule breakdowns ou pontes longas alinhando exatamente no compasso.
          </p>
        )}

        <div className="grid grid-cols-3 gap-2 pt-2 border-t border-line/60 items-end">
          <div>
            <FieldLabel>Pular da batida</FieldLabel>
            <input
              type="number"
              min={entry.cue_in + 4}
              max={Math.max(entry.cue_in + 4, entry.cue_out - 8)}
              step={4}
              value={newCutFrom}
              onChange={(e) => setNewCutFrom(Number(e.target.value))}
              className={`${inputClass} font-mono-studio`}
            />
          </div>
          <div>
            <FieldLabel>Até a batida</FieldLabel>
            <input
              type="number"
              min={newCutFrom + 4}
              max={Math.max(newCutFrom + 4, entry.cue_out - 4)}
              step={4}
              value={newCutTo}
              onChange={(e) => setNewCutTo(Number(e.target.value))}
              className={`${inputClass} font-mono-studio`}
            />
          </div>
          <Button
            variant="secondary"
            disabled={newCutTo - newCutFrom < 4 || newCutFrom <= entry.cue_in || newCutTo >= entry.cue_out}
            onClick={() => addCut({ start_beat: newCutFrom, end_beat: newCutTo, reason: 'corte manual' })}
          >
            + Adicionar corte
          </Button>
        </div>
      </section>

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
                  className="text-xs pl-2.5 pr-1.5 py-1.5 rounded-lg studio-well text-muted font-mono-studio flex items-center gap-2"
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: meta?.color ?? '#a78bfa' }} aria-hidden />
                  <span className="font-sans font-medium text-fg">{meta?.title ?? fx.kind}</span>
                  <span>
                    B{fx.at_beat} · {fx.duration_beats}b
                  </span>
                  <button
                    type="button"
                    onClick={() => removeFx(i)}
                    aria-label={`Remover efeito ${meta?.title ?? fx.kind}`}
                    className="p-0.5 rounded hover:bg-bad/20 text-subtle hover:text-bad cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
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

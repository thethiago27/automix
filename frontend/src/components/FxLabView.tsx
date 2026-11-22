import { useEffect, useState } from 'react';
import { Check, Download, Flame, Play, PlusCircle, Wand2 } from 'lucide-react';
import { api, getNativeBridge, isPlanConflict } from '../api/client';
import type { AudioSourceMeta } from '../audio/player';
import type { EffectKind, FxPreviewData, MixPlanData, TrackSummary, TrackWaveformData } from '../types/studio';
import { EFFECT_META } from '../utils/music';
import { Button, CamelotBadge, EmptyState, FieldLabel, Segmented, inputClass } from './ui';
import { WaveformCanvas } from './WaveformCanvas';

interface FxLabViewProps {
  tracks: TrackSummary[];
  selectedTrackId: string | null;
  waveform: TrackWaveformData | null;
  plan: MixPlanData | null;
  onSelectTrack: (trackId: string) => void;
  onPlayUrl: (opts: AudioSourceMeta) => void;
  onPlanUpdated: (plan: MixPlanData) => void;
  /** O mix mudou no servidor (412/409): recarregar o estado. */
  onPlanConflict?: () => void;
  onToast: (msg: string, kind?: 'ok' | 'err') => void;
}

/** Slider com rótulo e valor, usado nos parâmetros dos efeitos. */
function ParamSlider({
  label,
  display,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  display: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <FieldLabel value={display}>{label}</FieldLabel>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))}
        className="studio-slider w-full"
      />
    </div>
  );
}

export function FxLabView({
  tracks,
  selectedTrackId,
  waveform,
  plan,
  onSelectTrack,
  onPlayUrl,
  onPlanUpdated,
  onPlanConflict,
  onToast,
}: FxLabViewProps) {
  const [kind, setKind] = useState<EffectKind>('beat_repeat');
  const [atBeat, setAtBeat] = useState<number>(16);
  const [durationBeats, setDurationBeats] = useState<number>(4);
  const [params, setParams] = useState<Record<string, unknown>>({ ...EFFECT_META.beat_repeat.defaults });
  const [preview, setPreview] = useState<FxPreviewData | null>(null);
  const [rendering, setRendering] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [applied, setApplied] = useState(false);

  const activeTrack = tracks.find((t) => t.track_id === selectedTrackId) ?? tracks[0] ?? null;

  useEffect(() => {
    if (!activeTrack) return;
    if (activeTrack.drop !== null && activeTrack.drop >= 4) {
      setAtBeat(Math.max(0, activeTrack.drop - durationBeats));
    } else {
      setAtBeat(Math.min(16, Math.max(0, activeTrack.beats_count - 8)));
    }
    setPreview(null);
    setApplied(false);
  }, [activeTrack?.track_id]);

  const selectKind = (next: EffectKind) => {
    setKind(next);
    setParams({ ...EFFECT_META[next].defaults });
    setApplied(false);
  };

  const setParam = (key: string, val: unknown) => {
    setParams((p) => ({ ...p, [key]: val }));
    setApplied(false);
  };

  const num = (key: string, fallback: number) => Number(params[key] ?? fallback);

  if (!activeTrack) {
    return (
      <EmptyState icon={<Wand2 className="w-7 h-7" />} title="Nenhuma música para aplicar efeitos">
        Adicione músicas na etapa Músicas para testar repetição de batida, filtro, eco, reverb, freio de vinil, flanger
        ou corte de frequência no ritmo da música.
      </EmptyState>
    );
  }

  const meta = EFFECT_META[kind];
  const endBeat = atBeat + durationBeats;
  const request = {
    track_id: activeTrack.track_id,
    kind,
    at_beat: atBeat,
    duration_beats: durationBeats,
    params,
  };

  const handlePreview = async () => {
    setRendering(true);
    try {
      const res = await api.fxPreview(request);
      setPreview(res);
      onPlayUrl({
        id: `fx-wet-${res.wet_url}`,
        title: `${activeTrack.name} · ${meta.title}`,
        subtitle: `Efeito da batida ${atBeat} à ${endBeat}`,
        url: res.wet_url,
        badge: 'Com efeito',
        deckLabel: 'FX WET',
        accent: 'violet',
        bpm: activeTrack.bpm,
        musicalKey: activeTrack.key,
        highlightStart: res.fx_start_sec,
        highlightEnd: res.fx_end_sec,
      });
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Erro ao gerar a prévia do efeito', 'err');
    } finally {
      setRendering(false);
    }
  };

  const handleApplyToPlan = async () => {
    try {
      const res = await api.fxApplyToPlan(request);
      onPlanUpdated(res.plan);
      setApplied(true);
      onToast(`${meta.title} adicionado ao mix`, 'ok');
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Não foi possível adicionar o efeito ao mix', 'err');
      if (isPlanConflict(err)) onPlanConflict?.();
    }
  };

  const handleExport = async () => {
    setExporting(true);
    try {
      let outputPath: string | null = null;
      const bridge = getNativeBridge();
      if (bridge) {
        outputPath = await bridge.save_audio_dialog(`${activeTrack.name}_${kind}.wav`);
        if (!outputPath) return;
      }
      const res = await api.fxExport({ ...request, output_path: outputPath });
      onToast(`Música com efeito exportada em ${res.exported_path}`, 'ok');
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Erro ao exportar a música com efeito', 'err');
    } finally {
      setExporting(false);
    }
  };

  const inPlan = plan?.tracks.some((t) => t.track_id === activeTrack.track_id) ?? false;

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1220px] mx-auto p-6 space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-fx">
              Beat-Synced FX Rack
            </span>
            <h1 className="text-xl font-semibold text-fg tracking-[-0.02em] mt-0.5">Laboratório de Efeitos</h1>
            <p className="text-[13px] text-muted mt-0.5">
              Clique na forma de onda para escolher a batida inicial e compare Wet vs Dry direto no Deck DJ.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <CamelotBadge musicalKey={activeTrack.key} size="md" />
            <span className="text-xs font-mono-studio text-muted px-2.5 py-1 rounded-lg studio-well whitespace-nowrap shrink-0">
              {activeTrack.bpm.toFixed(1)} BPM
            </span>
            <select
              value={activeTrack.track_id}
              onChange={(e) => onSelectTrack(e.target.value)}
              aria-label="Música"
              className="h-8 w-[240px] px-2.5 rounded-lg text-[13px] bg-well border border-line text-fg focus:outline-none focus:border-accent/60 transition-colors"
            >
              {tracks.map((t) => (
                <option key={t.track_id} value={t.track_id}>
                  {t.name}
                </option>
              ))}
            </select>
            {activeTrack.drop !== null && (
              <Button
                variant="secondary"
                onClick={() => setAtBeat(Math.max(0, activeTrack.drop! - durationBeats))}
                icon={<Flame className="w-3.5 h-3.5 text-cue" />}
                title="Posiciona o efeito para terminar exatamente no drop"
              >
                Antes do drop
              </Button>
            )}
          </div>
        </div>

        {waveform && waveform.track_id === activeTrack.track_id ? (
          <WaveformCanvas
            data={waveform}
            fxWindow={{ startBeat: atBeat, endBeat, color: meta.color }}
            playheadSec={null}
            height={156}
            onClickBeat={(beat) => setAtBeat(beat)}
          />
        ) : (
          <div className="h-[156px] rounded-xl studio-well flex items-center justify-center text-[13px] text-subtle">
            Carregando forma de onda RGB…
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-[330px_minmax(0,1fr)] gap-6 items-start">
          {/* Rack de seleção de efeitos */}
          <section aria-labelledby="fx-kind">
            <h2 id="fx-kind" className="text-xs font-mono-studio font-semibold uppercase tracking-wider text-subtle mb-2.5">
              Unidade de Efeito
            </h2>
            <div role="radiogroup" aria-labelledby="fx-kind" className="space-y-1.5">
              {(Object.keys(EFFECT_META) as EffectKind[]).map((k) => {
                const em = EFFECT_META[k];
                const active = kind === k;
                return (
                  <button
                    key={k}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => selectKind(k)}
                    style={active ? { borderColor: `${em.color}77`, backgroundColor: `${em.color}16` } : undefined}
                    className={`relative w-full pl-4 pr-3 py-2.5 rounded-xl border text-left transition-all cursor-pointer overflow-hidden ${
                      active
                        ? 'shadow-[inset_0_1px_0_rgba(255,255,255,0.07)]'
                        : 'bg-panel/70 border-line hover:bg-raised hover:border-line-strong'
                    }`}
                  >
                    <span
                      aria-hidden
                      className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full"
                      style={{ backgroundColor: em.color, opacity: active ? 1 : 0.45 }}
                    />
                    <span className="block text-[13px] font-semibold text-fg">{em.title}</span>
                    <span className="block text-xs text-muted leading-snug mt-0.5">{em.desc}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Parâmetros + ações */}
          <section aria-label="Ajustes do efeito" className="studio-panel rounded-xl p-5 space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-line">
              <div className="flex items-center gap-2.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: meta.color }} aria-hidden />
                <h2 className="text-base font-semibold text-fg">{meta.title}</h2>
              </div>
              <span className="text-xs font-mono-studio text-muted px-2.5 py-1 rounded-lg studio-well">
                B{atBeat} → B{endBeat} ({durationBeats}b · {activeTrack.bpm.toFixed(0)} BPM)
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
              <ParamSlider
                label="Começa na batida"
                display={`B${atBeat}`}
                min={0}
                max={Math.max(8, activeTrack.beats_count - 4)}
                step={1}
                value={atBeat}
                onChange={setAtBeat}
              />
              <div>
                <FieldLabel>Duração em batidas</FieldLabel>
                <Segmented
                  label="Duração do efeito em batidas"
                  value={durationBeats}
                  onChange={setDurationBeats}
                  className="w-full"
                  options={[2, 4, 8, 16].map((d) => ({ value: d, label: `${d}b` }))}
                />
              </div>
            </div>

            <div className="border-t border-line pt-5 grid grid-cols-1 sm:grid-cols-3 gap-5">
              {kind === 'filter_sweep' && (
                <>
                  <div className="sm:col-span-3">
                    <FieldLabel>Tipo de filtro</FieldLabel>
                    <Segmented
                      label="Tipo de filtro"
                      value={String(params.mode ?? 'hp')}
                      onChange={(m) => setParam('mode', m)}
                      options={[
                        { value: 'hp', label: 'Corta graves', title: 'Passa-alta' },
                        { value: 'lp', label: 'Corta agudos', title: 'Passa-baixa' },
                        { value: 'color', label: 'Cor', title: 'Filtro de cor estilo mixer de DJ' },
                      ]}
                    />
                  </div>
                  <ParamSlider label="Frequência inicial" display={`${num('start_hz', 80)} Hz`} min={30} max={8000} step={20} value={num('start_hz', 80)} onChange={(v) => setParam('start_hz', v)} />
                  <ParamSlider label="Frequência final" display={`${num('end_hz', 4200)} Hz`} min={30} max={12000} step={50} value={num('end_hz', 4200)} onChange={(v) => setParam('end_hz', v)} />
                  <ParamSlider label="Ressonância" display={num('q', 1.4).toFixed(1)} min={0.5} max={4.5} step={0.1} value={num('q', 1.4)} onChange={(v) => setParam('q', v)} />
                </>
              )}

              {kind === 'echo_out' && (
                <>
                  <div>
                    <FieldLabel htmlFor="echo-sub">Intervalo do eco</FieldLabel>
                    <select
                      id="echo-sub"
                      value={num('subdivision', 0.75)}
                      onChange={(e) => setParam('subdivision', Number(e.target.value))}
                      className={inputClass}
                    >
                      <option value={0.5}>1/2 batida</option>
                      <option value={0.75}>3/4 de batida</option>
                      <option value={1.0}>1 batida</option>
                      <option value={1.5}>1 batida e meia</option>
                    </select>
                  </div>
                  <ParamSlider label="Repetições" display={`${Math.round(num('feedback', 0.55) * 100)}%`} min={0.15} max={0.85} step={0.02} value={num('feedback', 0.55)} onChange={(v) => setParam('feedback', v)} />
                  <ParamSlider label="Intensidade" display={`${Math.round(num('wet_mix', 0.75) * 100)}%`} min={0.2} max={1.0} step={0.05} value={num('wet_mix', 0.75)} onChange={(v) => setParam('wet_mix', v)} />
                </>
              )}

              {kind === 'beat_repeat' && (
                <>
                  <ParamSlider label="Filtro no início" display={`${num('hpf_start_hz', 160)} Hz`} min={40} max={1200} step={20} value={num('hpf_start_hz', 160)} onChange={(v) => setParam('hpf_start_hz', v)} />
                  <ParamSlider label="Filtro no fim" display={`${num('hpf_end_hz', 2600)} Hz`} min={600} max={6000} step={100} value={num('hpf_end_hz', 2600)} onChange={(v) => setParam('hpf_end_hz', v)} />
                </>
              )}

              {kind === 'reverb_wash' && (
                <>
                  <ParamSlider label="Tamanho do ambiente" display={`${Math.round(num('room_size', 0.85) * 100)}%`} min={0.2} max={1.0} step={0.05} value={num('room_size', 0.85)} onChange={(v) => setParam('room_size', v)} />
                  <ParamSlider label="Efeito no final" display={`${Math.round(num('wet_end', 0.8) * 100)}%`} min={0.2} max={1.0} step={0.05} value={num('wet_end', 0.8)} onChange={(v) => setParam('wet_end', v)} />
                  <ParamSlider label="Som original no final" display={`${Math.round(num('dry_end', 0.2) * 100)}%`} min={0.0} max={1.0} step={0.05} value={num('dry_end', 0.2)} onChange={(v) => setParam('dry_end', v)} />
                </>
              )}

              {kind === 'vinyl_brake' && (
                <ParamSlider label="Força da freada" display={num('curve_power', 2.2).toFixed(1)} min={1.0} max={4.5} step={0.1} value={num('curve_power', 2.2)} onChange={(v) => setParam('curve_power', v)} />
              )}

              {kind === 'flanger' && (
                <>
                  <ParamSlider label="Ciclo" display={`${num('period_beats', 4)} batidas`} min={1} max={16} step={1} value={num('period_beats', 4)} onChange={(v) => setParam('period_beats', v)} />
                  <ParamSlider label="Intensidade" display={`${Math.round(num('feedback', 0.48) * 100)}%`} min={0.0} max={0.8} step={0.05} value={num('feedback', 0.48)} onChange={(v) => setParam('feedback', v)} />
                  <ParamSlider label="Mistura" display={`${Math.round(num('mix', 0.55) * 100)}%`} min={0.1} max={1.0} step={0.05} value={num('mix', 0.55)} onChange={(v) => setParam('mix', v)} />
                </>
              )}

              {kind === 'eq_kill' && (
                <div className="sm:col-span-3">
                  <FieldLabel>Cortar faixa</FieldLabel>
                  <Segmented
                    label="Faixa de frequência a cortar"
                    value={String(params.band ?? 'low')}
                    onChange={(b) => setParam('band', b)}
                    options={[
                      { value: 'low', label: 'Graves' },
                      { value: 'mid', label: 'Médios' },
                      { value: 'high', label: 'Agudos' },
                    ]}
                  />
                </div>
              )}

              {kind === 'backspin' && (
                <>
                  <ParamSlider label="Velocidade final" display={`${num('speed_end', 5.5).toFixed(1)}×`} min={2.0} max={9.0} step={0.5} value={num('speed_end', 5.5)} onChange={(v) => setParam('speed_end', v)} />
                  <ParamSlider label="Curva de aceleração" display={num('curve_power', 2.2).toFixed(1)} min={1.0} max={4.0} step={0.1} value={num('curve_power', 2.2)} onChange={(v) => setParam('curve_power', v)} />
                  <ParamSlider label="Fade de saída" display={`${Math.round(num('end_fade_ratio', 0.18) * 100)}%`} min={0.05} max={0.5} step={0.02} value={num('end_fade_ratio', 0.18)} onChange={(v) => setParam('end_fade_ratio', v)} />
                </>
              )}

              {kind === 'trans_gate' && (
                <>
                  <div>
                    <FieldLabel htmlFor="gate-sub">Subdivisão rítmica</FieldLabel>
                    <select
                      id="gate-sub"
                      value={num('subdivision', 0.25)}
                      onChange={(e) => setParam('subdivision', Number(e.target.value))}
                      className={inputClass}
                    >
                      <option value={0.125}>1/8 de batida (rápido)</option>
                      <option value={0.25}>1/4 de batida (clássico)</option>
                      <option value={0.5}>1/2 batida</option>
                      <option value={1.0}>1 batida</option>
                    </select>
                  </div>
                  <ParamSlider label="Abertura (Duty)" display={`${Math.round(num('duty', 0.45) * 100)}%`} min={0.15} max={0.85} step={0.05} value={num('duty', 0.45)} onChange={(v) => setParam('duty', v)} />
                  <ParamSlider label="Profundidade" display={`${Math.round(num('depth', 0.9) * 100)}%`} min={0.2} max={1.0} step={0.05} value={num('depth', 0.9)} onChange={(v) => setParam('depth', v)} />
                </>
              )}

              {kind === 'phaser' && (
                <>
                  <ParamSlider label="Ciclo" display={`${num('period_beats', 8)} batidas`} min={2} max={16} step={1} value={num('period_beats', 8)} onChange={(v) => setParam('period_beats', v)} />
                  <ParamSlider label="Feedback" display={`${Math.round(num('feedback', 0.45) * 100)}%`} min={0.0} max={0.8} step={0.05} value={num('feedback', 0.45)} onChange={(v) => setParam('feedback', v)} />
                  <ParamSlider label="Mistura" display={`${Math.round(num('mix', 0.55) * 100)}%`} min={0.15} max={1.0} step={0.05} value={num('mix', 0.55)} onChange={(v) => setParam('mix', v)} />
                </>
              )}

              {kind === 'noise_riser' && (
                <>
                  <div className="sm:col-span-3">
                    <FieldLabel>Direção do Riser</FieldLabel>
                    <Segmented
                      label="Direção do Noise Riser"
                      value={String(params.mode ?? 'up')}
                      onChange={(m) => setParam('mode', m)}
                      options={[
                        { value: 'up', label: 'Subida (Tensão)' },
                        { value: 'down', label: 'Descida (Impacto)' },
                      ]}
                    />
                  </div>
                  <ParamSlider label="Frequência inicial" display={`${num('start_hz', 280)} Hz`} min={100} max={6000} step={40} value={num('start_hz', 280)} onChange={(v) => setParam('start_hz', v)} />
                  <ParamSlider label="Frequência final" display={`${num('end_hz', 8200)} Hz`} min={200} max={12000} step={100} value={num('end_hz', 8200)} onChange={(v) => setParam('end_hz', v)} />
                  <ParamSlider label="Volume do ruído" display={`${Math.round(num('level', 0.28) * 100)}%`} min={0.08} max={0.7} step={0.02} value={num('level', 0.28)} onChange={(v) => setParam('level', v)} />
                </>
              )}

              {kind === 'spiral_echo' && (
                <>
                  <div>
                    <FieldLabel htmlFor="spiral-sub">Intervalo</FieldLabel>
                    <select
                      id="spiral-sub"
                      value={num('subdivision', 0.5)}
                      onChange={(e) => setParam('subdivision', Number(e.target.value))}
                      className={inputClass}
                    >
                      <option value={0.25}>1/4 de batida</option>
                      <option value={0.5}>1/2 batida</option>
                      <option value={0.75}>3/4 de batida</option>
                      <option value={1.0}>1 batida</option>
                    </select>
                  </div>
                  <ParamSlider label="Subida de tom" display={`${num('pitch_ratio', 1.06).toFixed(2)}×`} min={0.88} max={1.18} step={0.01} value={num('pitch_ratio', 1.06)} onChange={(v) => setParam('pitch_ratio', v)} />
                  <ParamSlider label="Feedback" display={`${Math.round(num('feedback', 0.62) * 100)}%`} min={0.2} max={0.85} step={0.03} value={num('feedback', 0.62)} onChange={(v) => setParam('feedback', v)} />
                </>
              )}

              {kind === 'bitcrush' && (
                <>
                  <ParamSlider label="Resolução (Bits)" display={`${num('bits', 6)} bit`} min={2} max={12} step={1} value={num('bits', 6)} onChange={(v) => setParam('bits', v)} />
                  <ParamSlider label="Downsample" display={`${num('downsample', 6)}×`} min={1} max={18} step={1} value={num('downsample', 6)} onChange={(v) => setParam('downsample', v)} />
                  <ParamSlider label="Mistura" display={`${Math.round(num('mix', 0.75) * 100)}%`} min={0.15} max={1.0} step={0.05} value={num('mix', 0.75)} onChange={(v) => setParam('mix', v)} />
                </>
              )}

              {kind === 'slip_roll' && (
                <>
                  <div>
                    <FieldLabel htmlFor="slip-len">Tamanho do roll</FieldLabel>
                    <select
                      id="slip-len"
                      value={num('loop_beats', 0.5)}
                      onChange={(e) => setParam('loop_beats', Number(e.target.value))}
                      className={inputClass}
                    >
                      <option value={0.125}>1/8 de batida</option>
                      <option value={0.25}>1/4 de batida</option>
                      <option value={0.5}>1/2 batida</option>
                      <option value={1.0}>1 batida</option>
                    </select>
                  </div>
                  <ParamSlider label="Filtro início" display={`${num('hpf_start_hz', 120)} Hz`} min={40} max={1200} step={20} value={num('hpf_start_hz', 120)} onChange={(v) => setParam('hpf_start_hz', v)} />
                  <ParamSlider label="Filtro fim" display={`${num('hpf_end_hz', 1800)} Hz`} min={400} max={6000} step={100} value={num('hpf_end_hz', 1800)} onChange={(v) => setParam('hpf_end_hz', v)} />
                </>
              )}

              {kind === 'sub_drop' && (
                <>
                  <ParamSlider label="Frequência inicial" display={`${num('start_hz', 92)} Hz`} min={55} max={160} step={2} value={num('start_hz', 92)} onChange={(v) => setParam('start_hz', v)} />
                  <ParamSlider label="Sub final" display={`${num('end_hz', 34)} Hz`} min={24} max={55} step={1} value={num('end_hz', 34)} onChange={(v) => setParam('end_hz', v)} />
                  <ParamSlider label="Intensidade" display={`${Math.round(num('level', 0.42) * 100)}%`} min={0.15} max={0.85} step={0.03} value={num('level', 0.42)} onChange={(v) => setParam('level', v)} />
                </>
              )}
            </div>

            <div className="border-t border-line pt-5 flex flex-wrap items-center gap-2">
              <Button variant="primary" size="lg" loading={rendering} onClick={() => void handlePreview()} icon={<Play className="w-4 h-4 fill-current" />}>
                {rendering ? 'Renderizando…' : 'Ouvir WET (com efeito)'}
              </Button>
              {preview && (
                <Button
                  variant="secondary"
                  size="lg"
                  onClick={() =>
                    onPlayUrl({
                      id: `fx-dry-${preview.dry_url}`,
                      title: `${preview.track_name} · original`,
                      subtitle: 'Mesmo trecho, sem efeito',
                      url: preview.dry_url,
                      badge: 'Original',
                      deckLabel: 'FX DRY',
                      accent: 'cyan',
                      bpm: activeTrack.bpm,
                      musicalKey: activeTrack.key,
                      highlightStart: preview.fx_start_sec,
                      highlightEnd: preview.fx_end_sec,
                    })
                  }
                >
                  Ouvir DRY (original)
                </Button>
              )}
              <span className="flex-1" />
              <Button
                variant="secondary"
                onClick={() => void handleApplyToPlan()}
                disabled={!plan || !inPlan}
                title={!plan ? 'Crie o mix primeiro' : !inPlan ? 'Esta música não está no mix' : undefined}
                icon={applied ? <Check className="w-4 h-4 text-ok" /> : <PlusCircle className="w-4 h-4" />}
              >
                {applied ? 'Adicionado ao mix' : 'Adicionar ao mix'}
              </Button>
              <Button variant="ghost" loading={exporting} onClick={() => void handleExport()} icon={<Download className="w-4 h-4" />}>
                Exportar faixa
              </Button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

import { useEffect, useState } from 'react';
import {
  Check,
  Download,
  Loader2,
  Play,
  PlusCircle,
  Sparkles,
  Wand2,
} from 'lucide-react';
import { api, getNativeBridge } from '../api/client';
import type {
  EffectKind,
  FxPreviewData,
  MixPlanData,
  TrackSummary,
  TrackWaveformData,
} from '../types/studio';
import { EFFECT_META } from '../utils/music';
import { WaveformCanvas } from './WaveformCanvas';

interface FxLabViewProps {
  tracks: TrackSummary[];
  selectedTrackId: string | null;
  waveform: TrackWaveformData | null;
  plan: MixPlanData | null;
  onSelectTrack: (trackId: string) => void;
  onPlayUrl: (opts: {
    id: string;
    title: string;
    subtitle: string;
    url: string;
    badge: string;
    accent: 'violet' | 'cyan';
    highlightStart?: number;
    highlightEnd?: number;
  }) => void;
  onPlanUpdated: (plan: MixPlanData) => void;
  onToast: (msg: string, kind?: 'ok' | 'err') => void;
}

export function FxLabView({
  tracks,
  selectedTrackId,
  waveform,
  plan,
  onSelectTrack,
  onPlayUrl,
  onPlanUpdated,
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
  }, [activeTrack?.track_id]);

  const selectKind = (next: EffectKind) => {
    setKind(next);
    setParams({ ...EFFECT_META[next].defaults });
    setApplied(false);
  };

  const setParam = (key: string, val: unknown) => {
    setParams((p) => ({ ...p, [key]: val }));
  };

  const handlePreview = async () => {
    if (!activeTrack) return;
    setRendering(true);
    try {
      const res = await api.fxPreview({
        track_id: activeTrack.track_id,
        kind,
        at_beat: atBeat,
        duration_beats: durationBeats,
        params,
      });
      setPreview(res);
      onPlayUrl({
        id: `fx-wet-${res.wet_url}`,
        title: `${activeTrack.name} · ${EFFECT_META[kind].title}`,
        subtitle: `Wet FX em B${atBeat}..B${atBeat + durationBeats} (${activeTrack.bpm.toFixed(1)} BPM)`,
        url: res.wet_url,
        badge: 'FX WET',
        accent: 'violet',
        highlightStart: res.fx_start_sec,
        highlightEnd: res.fx_end_sec,
      });
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Erro ao gerar prévia de FX', 'err');
    } finally {
      setRendering(false);
    }
  };

  const handleApplyToPlan = async () => {
    if (!activeTrack) return;
    try {
      const res = await api.fxApplyToPlan({
        track_id: activeTrack.track_id,
        kind,
        at_beat: atBeat,
        duration_beats: durationBeats,
        params,
      });
      onPlanUpdated(res.plan);
      setApplied(true);
      onToast(`Efeito ${EFFECT_META[kind].title} anexado à faixa no MixPlan!`, 'ok');
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Não foi possível anexar FX', 'err');
    }
  };

  const handleExport = async () => {
    if (!activeTrack) return;
    setExporting(true);
    try {
      let outputPath: string | null = null;
      const bridge = getNativeBridge();
      if (bridge) {
        outputPath = await bridge.save_audio_dialog(`${activeTrack.name}_${kind}.wav`);
        if (!outputPath) {
          setExporting(false);
          return;
        }
      }
      const res = await api.fxExport({
        track_id: activeTrack.track_id,
        kind,
        at_beat: atBeat,
        duration_beats: durationBeats,
        params,
        output_path: outputPath,
      });
      onToast(`Faixa com FX exportada em: ${res.exported_path}`, 'ok');
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Erro ao exportar faixa com FX', 'err');
    } finally {
      setExporting(false);
    }
  };

  if (!activeTrack) {
    return (
      <div className="h-full flex flex-col items-center justify-center text-center p-10">
        <div className="w-16 h-16 rounded-2xl bg-rose-500/15 border border-rose-400/25 flex items-center justify-center mb-4">
          <Wand2 className="w-7 h-7 text-rose-300" />
        </div>
        <h3 className="text-base font-semibold text-white">FX Lab sincronizado ao BPM</h3>
        <p className="text-xs text-slate-400 max-w-md mt-1.5">
          Importe uma música (ou carregue o Pack Demo) para aplicar Beat Repeat, Filter Sweep, Echo Out, Reverb Wash, Vinyl Brake, Flanger ou EQ Kill sincronizados à grade de batidas.
        </p>
      </div>
    );
  }

  const meta = EFFECT_META[kind];

  return (
    <div className="h-full overflow-y-auto p-5 space-y-4 max-w-[1380px] mx-auto">
      {/* Track Picker & Waveform Window Selector */}
      <div className="studio-panel rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Wand2 className="w-4 h-4 text-violet-300" />
            <div>
              <h3 className="text-sm font-semibold text-white">FX Lab — Efeitos DJ Sincronizados ao BPM</h3>
              <p className="text-[11px] text-slate-400">
                Clique na waveform para posicionar o início do efeito na batida exata
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <select
              value={activeTrack.track_id}
              onChange={(e) => onSelectTrack(e.target.value)}
              className="px-3 py-1.5 rounded-lg text-xs bg-[#0b0f1a] border border-white/[0.08] text-white"
            >
              {tracks.map((t) => (
                <option key={t.track_id} value={t.track_id}>
                  {t.name} ({t.bpm.toFixed(1)} BPM · {t.key})
                </option>
              ))}
            </select>
            {activeTrack.drop !== null && (
              <button
                onClick={() => setAtBeat(Math.max(0, activeTrack.drop! - durationBeats))}
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium text-amber-200 bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/30 cursor-pointer"
              >
                <Sparkles className="w-3 h-3" /> Antes do Drop (B{Math.max(0, activeTrack.drop - durationBeats)})
              </button>
            )}
          </div>
        </div>

        {waveform && (
          <WaveformCanvas
            data={waveform}
            fxWindow={{ startBeat: atBeat, endBeat: atBeat + durationBeats, color: meta.color }}
            playheadSec={null}
            height={156}
            onClickBeat={(beat) => setAtBeat(beat)}
          />
        )}
      </div>

      {/* Effect Picker + Parameters Grid */}
      <div className="grid grid-cols-12 gap-4">
        {/* Effect Cards */}
        <div className="col-span-12 lg:col-span-5 studio-panel rounded-2xl p-4 space-y-2.5">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Rack de Efeitos DSP
          </h4>
          <div className="space-y-1.5">
            {(Object.keys(EFFECT_META) as EffectKind[]).map((k) => {
              const em = EFFECT_META[k];
              const active = kind === k;
              return (
                <button
                  key={k}
                  onClick={() => selectKind(k)}
                  className={`w-full p-2.5 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? 'bg-white/[0.09] border-white/25 shadow-[0_0_16px_rgba(167,139,250,0.12)]'
                      : 'bg-[#0b101b] hover:bg-white/[0.04] border-white/[0.05]'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: em.color }} />
                    <span className="text-xs font-semibold text-white">{em.title}</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1 pl-4.5 leading-snug">{em.desc}</p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Parameters & Audition Console */}
        <div className="col-span-12 lg:col-span-7 studio-panel rounded-2xl p-5 flex flex-col justify-between gap-5">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-white/[0.06] pb-3">
              <div>
                <h4 className="text-sm font-semibold text-white" style={{ color: meta.color }}>
                  {meta.title}
                </h4>
                <p className="text-[11px] font-mono-studio text-slate-400">
                  Janela: Beat {atBeat} → Beat {atBeat + durationBeats} ({durationBeats} batidas @ {activeTrack.bpm.toFixed(1)} BPM)
                </p>
              </div>
            </div>

            {/* Timing Controls */}
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="text-[11px] font-mono-studio text-slate-300 flex justify-between">
                  <span>Início (Batida)</span>
                  <span className="text-cyan-300">B{atBeat}</span>
                </label>
                <input
                  type="range"
                  min={0}
                  max={Math.max(8, activeTrack.beats_count - 4)}
                  step={1}
                  value={atBeat}
                  onChange={(e) => setAtBeat(parseInt(e.target.value, 10))}
                  className="studio-slider w-full mt-2"
                />
              </div>
              <div>
                <label className="text-[11px] font-mono-studio text-slate-300 flex justify-between">
                  <span>Duração</span>
                  <span className="text-violet-300">{durationBeats} batidas</span>
                </label>
                <div className="mt-1.5 flex gap-1.5">
                  {[2, 4, 8, 16].map((d) => (
                    <button
                      key={d}
                      onClick={() => setDurationBeats(d)}
                      className={`flex-1 py-1 rounded-lg text-xs font-mono-studio font-semibold border cursor-pointer ${
                        durationBeats === d
                          ? 'bg-violet-500/25 text-violet-200 border-violet-400/40'
                          : 'bg-white/[0.03] text-slate-400 border-white/[0.06]'
                      }`}
                    >
                      {d}B
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Effect-specific DSP Knobs */}
            <div className="rounded-xl bg-[#0a0e18] border border-white/[0.06] p-4 space-y-3">
              {kind === 'filter_sweep' && (
                <>
                  <div className="flex gap-2">
                    {(['hp', 'lp', 'color'] as const).map((m) => (
                      <button
                        key={m}
                        onClick={() => setParam('mode', m)}
                        className={`flex-1 py-1.5 rounded-lg text-xs font-mono-studio uppercase border cursor-pointer ${
                          params.mode === m ? 'bg-cyan-400/20 text-cyan-200 border-cyan-400/40' : 'bg-white/[0.03] text-slate-400 border-white/[0.06]'
                        }`}
                      >
                        {m === 'hp' ? 'High-Pass' : m === 'lp' ? 'Low-Pass' : 'DJ Color'}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    <div>
                      <label className="text-[10px] font-mono-studio text-slate-400">Início: {Number(params.start_hz ?? 80)} Hz</label>
                      <input type="range" min={30} max={8000} step={20} value={Number(params.start_hz ?? 80)} onChange={(e) => setParam('start_hz', Number(e.target.value))} className="studio-slider w-full mt-2" />
                    </div>
                    <div>
                      <label className="text-[10px] font-mono-studio text-slate-400">Final: {Number(params.end_hz ?? 4200)} Hz</label>
                      <input type="range" min={30} max={12000} step={50} value={Number(params.end_hz ?? 4200)} onChange={(e) => setParam('end_hz', Number(e.target.value))} className="studio-slider w-full mt-2" />
                    </div>
                    <div>
                      <label className="text-[10px] font-mono-studio text-slate-400">Ressonância Q: {Number(params.q ?? 1.4).toFixed(2)}</label>
                      <input type="range" min={0.5} max={4.5} step={0.1} value={Number(params.q ?? 1.4)} onChange={(e) => setParam('q', Number(e.target.value))} className="studio-slider violet w-full mt-2" />
                    </div>
                  </div>
                </>
              )}

              {kind === 'echo_out' && (
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Subdivisão</label>
                    <select
                      value={Number(params.subdivision ?? 0.75)}
                      onChange={(e) => setParam('subdivision', Number(e.target.value))}
                      className="mt-1.5 w-full px-2 py-1.5 rounded-lg text-xs bg-[#111727] border border-white/[0.08] text-white"
                    >
                      <option value={0.5}>1/2 Batida (Colcheia)</option>
                      <option value={0.75}>3/4 Batida (Dotted 8th)</option>
                      <option value={1.0}>1 Batida (Semínima)</option>
                      <option value={1.5}>3/2 Batida</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Feedback: {Math.round(Number(params.feedback ?? 0.55) * 100)}%</label>
                    <input type="range" min={0.15} max={0.85} step={0.02} value={Number(params.feedback ?? 0.55)} onChange={(e) => setParam('feedback', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Wet Mix: {Math.round(Number(params.wet_mix ?? 0.75) * 100)}%</label>
                    <input type="range" min={0.2} max={1.0} step={0.05} value={Number(params.wet_mix ?? 0.75)} onChange={(e) => setParam('wet_mix', Number(e.target.value))} className="studio-slider violet w-full mt-2" />
                  </div>
                </div>
              )}

              {kind === 'beat_repeat' && (
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">HPF Início: {Number(params.hpf_start_hz ?? 160)} Hz</label>
                    <input type="range" min={40} max={1200} step={20} value={Number(params.hpf_start_hz ?? 160)} onChange={(e) => setParam('hpf_start_hz', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">HPF Topo: {Number(params.hpf_end_hz ?? 2600)} Hz</label>
                    <input type="range" min={600} max={6000} step={100} value={Number(params.hpf_end_hz ?? 2600)} onChange={(e) => setParam('hpf_end_hz', Number(e.target.value))} className="studio-slider coral w-full mt-2" />
                  </div>
                </div>
              )}

              {kind === 'reverb_wash' && (
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Sala: {Math.round(Number(params.room_size ?? 0.85) * 100)}%</label>
                    <input type="range" min={0.2} max={1.0} step={0.05} value={Number(params.room_size ?? 0.85)} onChange={(e) => setParam('room_size', Number(e.target.value))} className="studio-slider violet w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Wet Final: {Math.round(Number(params.wet_end ?? 0.8) * 100)}%</label>
                    <input type="range" min={0.2} max={1.0} step={0.05} value={Number(params.wet_end ?? 0.8)} onChange={(e) => setParam('wet_end', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Dry Final: {Math.round(Number(params.dry_end ?? 0.2) * 100)}%</label>
                    <input type="range" min={0.0} max={1.0} step={0.05} value={Number(params.dry_end ?? 0.2)} onChange={(e) => setParam('dry_end', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                </div>
              )}

              {kind === 'vinyl_brake' && (
                <div>
                  <label className="text-[10px] font-mono-studio text-slate-400">Curva de Frenagem (Inércia): {Number(params.curve_power ?? 2.2).toFixed(1)}</label>
                  <input type="range" min={1.0} max={4.5} step={0.1} value={Number(params.curve_power ?? 2.2)} onChange={(e) => setParam('curve_power', Number(e.target.value))} className="studio-slider coral w-full mt-2" />
                </div>
              )}

              {kind === 'flanger' && (
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Ciclo LFO: {Number(params.period_beats ?? 4)}B</label>
                    <input type="range" min={1} max={16} step={1} value={Number(params.period_beats ?? 4)} onChange={(e) => setParam('period_beats', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Feedback: {Math.round(Number(params.feedback ?? 0.48) * 100)}%</label>
                    <input type="range" min={0.0} max={0.8} step={0.05} value={Number(params.feedback ?? 0.48)} onChange={(e) => setParam('feedback', Number(e.target.value))} className="studio-slider violet w-full mt-2" />
                  </div>
                  <div>
                    <label className="text-[10px] font-mono-studio text-slate-400">Mix: {Math.round(Number(params.mix ?? 0.55) * 100)}%</label>
                    <input type="range" min={0.1} max={1.0} step={0.05} value={Number(params.mix ?? 0.55)} onChange={(e) => setParam('mix', Number(e.target.value))} className="studio-slider w-full mt-2" />
                  </div>
                </div>
              )}

              {kind === 'eq_kill' && (
                <div className="flex gap-2">
                  {(['low', 'mid', 'high'] as const).map((band) => (
                    <button
                      key={band}
                      onClick={() => setParam('band', band)}
                      className={`flex-1 py-2 rounded-lg text-xs font-mono-studio uppercase border cursor-pointer ${
                        params.band === band ? 'bg-rose-500/20 text-rose-200 border-rose-400/40' : 'bg-white/[0.03] text-slate-400 border-white/[0.06]'
                      }`}
                    >
                      Kill {band}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Actions Row */}
          <div className="space-y-2.5 pt-3 border-t border-white/[0.06]">
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => void handlePreview()}
                disabled={rendering}
                className="flex-1 min-w-[160px] flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-xs font-semibold text-[#061018] bg-gradient-to-r from-violet-300 via-cyan-300 to-emerald-300 hover:brightness-110 disabled:opacity-50 transition cursor-pointer"
              >
                {rendering ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
                <span>{rendering ? 'Processando DSP...' : 'Ouvir Prévia (Wet FX)'}</span>
              </button>

              {preview && (
                <button
                  onClick={() =>
                    onPlayUrl({
                      id: `fx-dry-${preview.dry_url}`,
                      title: `${preview.track_name} · Original (Dry)`,
                      subtitle: `Comparação A/B sem efeito`,
                      url: preview.dry_url,
                      badge: 'DRY A/B',
                      accent: 'cyan',
                      highlightStart: preview.fx_start_sec,
                      highlightEnd: preview.fx_end_sec,
                    })
                  }
                  className="px-3.5 py-2.5 rounded-xl text-xs font-medium text-cyan-200 bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 cursor-pointer"
                >
                  Ouvir Dry (A/B)
                </button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => void handleApplyToPlan()}
                disabled={!plan}
                className="flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl text-xs font-medium text-slate-100 bg-white/[0.06] hover:bg-white/[0.11] border border-white/[0.08] disabled:opacity-35 cursor-pointer"
              >
                {applied ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <PlusCircle className="w-3.5 h-3.5 text-violet-300" />}
                <span>Anexar ao Roteiro (MixPlan)</span>
              </button>
              <button
                onClick={() => void handleExport()}
                disabled={exporting}
                className="flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl text-xs font-medium text-emerald-100 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/30 disabled:opacity-40 cursor-pointer"
              >
                {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5 text-emerald-300" />}
                <span>Exportar Faixa com FX</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

import { useState } from 'react';
import {
  Download,
  ExternalLink,
  FolderOpen,
  Play,
  Sparkles,
  X,
} from 'lucide-react';
import { getNativeBridge } from '../api/client';
import type { EnergyArc, ModelInfo, RenderResultData } from '../types/studio';
import { ENERGY_ARCS, formatTime } from '../utils/music';

interface AutoMixModalProps {
  open: boolean;
  trackCount: number;
  models: ModelInfo[];
  activeModelPath: string | null;
  onClose: () => void;
  onSubmit: (opts: {
    energy_arc: EnergyArc;
    target_lufs: number;
    transition_beats: number | null;
    allow_pitch_shift: boolean;
    use_stems: boolean;
    add_track_fx: boolean;
    ddsp_steps: number;
    model_path: string | null;
  }) => void;
}

export function AutoMixModal({
  open,
  trackCount,
  models,
  activeModelPath,
  onClose,
  onSubmit,
}: AutoMixModalProps) {
  const [arc, setArc] = useState<EnergyArc>('warmup_peak_cooldown');
  const [targetLufs, setTargetLufs] = useState(-14.0);
  const [beatsMode, setBeatsMode] = useState<number | null>(null);
  const [allowPitchShift, setAllowPitchShift] = useState(true);
  const [useStems, setUseStems] = useState(false);
  const [addTrackFx, setAddTrackFx] = useState(true);
  const [ddspSteps, setDdspSteps] = useState(110);
  const [modelPath, setModelPath] = useState<string | null>(activeModelPath);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-4">
      <div className="w-full max-w-[680px] studio-panel rounded-2xl overflow-hidden border border-white/15">
        {/* Header */}
        <div className="px-5 py-4 border-b border-white/[0.07] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-400/25 to-violet-500/25 border border-cyan-400/30 flex items-center justify-center">
              <Sparkles className="w-4 h-4 text-cyan-300" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">Planejar AutoMix AI ({trackCount} faixas)</h3>
              <p className="text-[11px] text-slate-400">
                Sequenciamento Held-Karp/2-opt + Otimização DDSP PyTorch + Beat-Synced Risers
              </p>
            </div>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.07] cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 space-y-5 max-h-[75vh] overflow-y-auto">
          {/* Energy Arc Cards */}
          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Curva de Energia do Set
            </label>
            <div className="mt-2 grid grid-cols-1 sm:grid-cols-2 gap-2">
              {ENERGY_ARCS.map((item) => {
                const active = arc === item.value;
                const pts = item.curve
                  .map((v, i) => `${(i / (item.curve.length - 1)) * 70},${26 - v * 22}`)
                  .join(' ');
                return (
                  <button
                    key={item.value}
                    onClick={() => setArc(item.value)}
                    className={`p-3 rounded-xl border text-left flex items-center justify-between gap-3 transition cursor-pointer ${
                      active
                        ? 'bg-gradient-to-r from-cyan-500/15 to-violet-500/15 border-cyan-400/50'
                        : 'bg-[#0a0f1a] hover:bg-white/[0.04] border-white/[0.06]'
                    }`}
                  >
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-white">{item.title}</p>
                      <p className="text-[10px] text-slate-400 mt-0.5 leading-snug">{item.desc}</p>
                    </div>
                    <svg viewBox="0 0 74 30" className="w-16 h-8 shrink-0">
                      <polyline
                        fill="none"
                        stroke={active ? '#22d3ee' : '#64748b'}
                        strokeWidth="2.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        points={pts}
                      />
                    </svg>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Sliders */}
          <div className="grid grid-cols-2 gap-4">
            <div className="rounded-xl bg-[#0a0f1a] border border-white/[0.06] p-3">
              <label className="text-[11px] font-mono-studio text-slate-300 flex justify-between">
                <span>Loudness EBU R128</span>
                <span className="text-emerald-300">{targetLufs.toFixed(1)} LUFS</span>
              </label>
              <input
                type="range"
                min={-18}
                max={-8}
                step={0.5}
                value={targetLufs}
                onChange={(e) => setTargetLufs(parseFloat(e.target.value))}
                className="studio-slider w-full mt-2.5"
              />
            </div>

            <div className="rounded-xl bg-[#0a0f1a] border border-white/[0.06] p-3">
              <label className="text-[11px] font-mono-studio text-slate-300 flex justify-between">
                <span>Iterações DDSP</span>
                <span className="text-violet-300">{ddspSteps} passos</span>
              </label>
              <input
                type="range"
                min={40}
                max={240}
                step={20}
                value={ddspSteps}
                onChange={(e) => setDdspSteps(parseInt(e.target.value, 10))}
                className="studio-slider violet w-full mt-2.5"
              />
            </div>
          </div>

          {/* Beats & Model */}
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="text-[11px] font-mono-studio text-slate-400">Duração das Viradas</label>
              <div className="mt-1.5 flex gap-1">
                {[null, 8, 16, 24, 32].map((b) => (
                  <button
                    key={String(b)}
                    onClick={() => setBeatsMode(b)}
                    className={`flex-1 py-1.5 rounded-lg text-[11px] font-mono-studio font-semibold border cursor-pointer ${
                      beatsMode === b
                        ? 'bg-cyan-400/20 text-cyan-200 border-cyan-400/40'
                        : 'bg-[#0a0f1a] text-slate-400 border-white/[0.06]'
                    }`}
                  >
                    {b === null ? 'Auto' : `${b}B`}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="text-[11px] font-mono-studio text-slate-400">Modelo Neural (Opcional)</label>
              <select
                value={modelPath ?? ''}
                onChange={(e) => setModelPath(e.target.value || null)}
                className="mt-1.5 w-full px-2.5 py-1.5 rounded-lg text-xs bg-[#0a0f1a] border border-white/[0.08] text-slate-200"
              >
                <option value="">Zero-Shot DDSP (Padrão)</option>
                {models.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.name} ({m.size_kb} KB)
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Toggles */}
          <div className="grid grid-cols-3 gap-2">
            {[
              { label: 'Pitch-Shift ±1st', sub: 'Alinha Camelot', checked: allowPitchShift, set: setAllowPitchShift },
              { label: 'Stems (Vocal/Drums)', sub: 'Separador DSP/Demucs', checked: useStems, set: setUseStems },
              { label: 'FX nos Risers', sub: 'Beat Repeat / HPF', checked: addTrackFx, set: setAddTrackFx },
            ].map((tg) => (
              <button
                key={tg.label}
                onClick={() => tg.set(!tg.checked)}
                className={`p-2.5 rounded-xl border text-left transition cursor-pointer ${
                  tg.checked
                    ? 'bg-emerald-500/12 border-emerald-400/40'
                    : 'bg-[#0a0f1a] border-white/[0.06] opacity-70'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-white">{tg.label}</span>
                  <span className={`w-2.5 h-2.5 rounded-full ${tg.checked ? 'bg-emerald-400' : 'bg-slate-600'}`} />
                </div>
                <p className="text-[10px] text-slate-400 mt-0.5">{tg.sub}</p>
              </button>
            ))}
          </div>
        </div>

        {/* Footer */}
        <div className="px-5 py-3.5 border-t border-white/[0.07] bg-[#090d16] flex items-center justify-end gap-2">
          <button onClick={onClose} className="px-4 py-2 rounded-xl text-xs font-medium text-slate-300 hover:bg-white/[0.06] cursor-pointer">
            Cancelar
          </button>
          <button
            onClick={() => {
              onSubmit({
                energy_arc: arc,
                target_lufs: targetLufs,
                transition_beats: beatsMode,
                allow_pitch_shift: allowPitchShift,
                use_stems: useStems,
                add_track_fx: addTrackFx,
                ddsp_steps: ddspSteps,
                model_path: modelPath,
              });
              onClose();
            }}
            className="flex items-center gap-1.5 px-5 py-2 rounded-xl text-xs font-semibold text-[#051018] bg-gradient-to-r from-cyan-300 via-sky-300 to-violet-300 hover:brightness-110 shadow-[0_0_20px_rgba(34,211,238,0.3)] cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" /> Gerar AutoMix AI
          </button>
        </div>
      </div>
    </div>
  );
}

interface RenderModalProps {
  open: boolean;
  hasFfmpeg: boolean;
  lastRender: RenderResultData | null;
  onClose: () => void;
  onRender: (opts: { format: string; output_path: string | null; include_preview: boolean }) => void;
  onPlayMaster: () => void;
}

export function RenderModal({
  open,
  hasFfmpeg,
  lastRender,
  onClose,
  onRender,
  onPlayMaster,
}: RenderModalProps) {
  const [format, setFormat] = useState('wav');
  const [outputPath, setOutputPath] = useState<string>('');
  const [includePreview, setIncludePreview] = useState(true);

  if (!open) return null;

  const pickDest = async () => {
    const bridge = getNativeBridge();
    if (!bridge) return;
    const picked = await bridge.save_audio_dialog(`automix_set.${format}`);
    if (picked) setOutputPath(picked);
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-4">
      <div className="w-full max-w-[540px] studio-panel rounded-2xl overflow-hidden border border-white/15">
        <div className="px-5 py-4 border-b border-white/[0.07] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Download className="w-4 h-4 text-emerald-300" />
            <div>
              <h3 className="text-sm font-semibold text-white">Renderizar &amp; Masterizar Set</h3>
              <p className="text-[11px] text-slate-400">EBU R128 + True-Peak Limiter 4× Oversampled (-1.0 dBTP)</p>
            </div>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg text-slate-400 hover:text-white cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div>
            <label className="text-[11px] font-mono-studio uppercase text-slate-400">Formato de Áudio</label>
            <div className="mt-1.5 grid grid-cols-4 gap-2">
              {[
                { id: 'wav', label: 'WAV 24b', ok: true },
                { id: 'flac', label: 'FLAC', ok: true },
                { id: 'mp3', label: 'MP3 320k', ok: true },
                { id: 'm4a', label: 'M4A AAC', ok: hasFfmpeg },
              ].map((f) => (
                <button
                  key={f.id}
                  disabled={!f.ok}
                  onClick={() => setFormat(f.id)}
                  className={`py-2 rounded-xl text-xs font-mono-studio font-semibold border transition cursor-pointer disabled:opacity-30 ${
                    format === f.id
                      ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/45'
                      : 'bg-[#0a0f1a] text-slate-400 border-white/[0.06]'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="text-[11px] font-mono-studio uppercase text-slate-400">Destino (Opcional)</label>
            <div className="mt-1.5 flex gap-2">
              <input
                type="text"
                value={outputPath}
                onChange={(e) => setOutputPath(e.target.value)}
                placeholder="Padrão: .automix-gui/renders/automix_set.<ext>"
                className="flex-1 px-3 py-2 rounded-xl text-xs font-mono-studio bg-[#0a0f1a] border border-white/[0.08] text-slate-200 placeholder:text-slate-500"
              />
              {getNativeBridge() && (
                <button
                  onClick={() => void pickDest()}
                  className="px-3 py-2 rounded-xl text-xs font-medium text-slate-200 bg-white/[0.06] hover:bg-white/[0.1] border border-white/[0.08] flex items-center gap-1 cursor-pointer"
                >
                  <FolderOpen className="w-3.5 h-3.5" /> Escolher
                </button>
              )}
            </div>
          </div>

          <label className="flex items-center gap-2.5 p-3 rounded-xl bg-[#0a0f1a] border border-white/[0.06] cursor-pointer">
            <input
              type="checkbox"
              checked={includePreview}
              onChange={(e) => setIncludePreview(e.target.checked)}
              className="accent-cyan-400"
            />
            <div>
              <span className="text-xs font-medium text-white block">Gerar Prévia das Viradas + Painel Diagnóstico PNG</span>
              <span className="text-[10px] text-slate-400">Permite audição rápida só das transições e inspeção visual espectral</span>
            </div>
          </label>

          {lastRender && (
            <div className="rounded-xl bg-emerald-500/10 border border-emerald-400/30 p-3 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="text-xs font-semibold text-emerald-200">
                  Último Master: {formatTime(lastRender.duration_seconds)} · {lastRender.lufs.toFixed(1)} LUFS · {lastRender.true_peak_db.toFixed(1)} dBTP
                </p>
                <p className="text-[10px] font-mono-studio text-slate-300 truncate">{lastRender.exported_path}</p>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  onClick={() => {
                    onPlayMaster();
                    onClose();
                  }}
                  className="p-2 rounded-lg bg-emerald-400 text-[#04140e] cursor-pointer"
                  title="Ouvir Set"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                </button>
                {getNativeBridge() && (
                  <button
                    onClick={() => void getNativeBridge()?.reveal_in_finder(lastRender.exported_path)}
                    className="p-2 rounded-lg bg-white/[0.08] text-slate-200 hover:bg-white/[0.15] cursor-pointer"
                    title="Mostrar no Finder"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="px-5 py-3.5 border-t border-white/[0.07] bg-[#090d16] flex justify-end gap-2">
          <button onClick={onClose} className="px-4 py-2 rounded-xl text-xs text-slate-300 hover:bg-white/[0.06] cursor-pointer">
            Fechar
          </button>
          <button
            onClick={() => {
              onRender({ format, output_path: outputPath.trim() || null, include_preview: includePreview });
              onClose();
            }}
            className="flex items-center gap-1.5 px-5 py-2 rounded-xl text-xs font-semibold text-[#04140e] bg-emerald-400 hover:bg-emerald-300 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" /> Iniciar Masterização
          </button>
        </div>
      </div>
    </div>
  );
}

export function DiagnosticLightbox({
  url,
  onClose,
}: {
  url: string | null;
  onClose: () => void;
}) {
  if (!url) return null;
  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/85 backdrop-blur-md flex items-center justify-center p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="relative max-w-[92vw] max-h-[90vh] studio-panel rounded-2xl p-3 overflow-auto"
      >
        <button
          onClick={onClose}
          className="absolute top-3 right-3 p-1.5 rounded-lg bg-black/60 text-white hover:bg-black/90 cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
        <img src={url} alt="Folha Diagnóstica AutoMix" className="max-w-full h-auto rounded-xl" />
      </div>
    </div>
  );
}

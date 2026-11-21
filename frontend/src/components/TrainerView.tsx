import { useState } from 'react';
import { Brain, CheckCircle2, Cpu, Loader2, Play, Sparkles } from 'lucide-react';
import type { ModelInfo, TrackSummary, TrainEpochPoint } from '../types/studio';

interface TrainerViewProps {
  tracks: TrackSummary[];
  models: ModelInfo[];
  activeModelPath: string | null;
  history: TrainEpochPoint[];
  isTraining: boolean;
  trainProgress: number;
  trainMessage: string;
  deviceDefault: string;
  onStartTrain: (payload: {
    output_name: string;
    epochs: number;
    n_pairs: number;
    batch_size: number;
    lr: number;
    device: string;
  }) => Promise<void>;
  onSelectActiveModel: (path: string | null) => void;
}

export function TrainerView({
  tracks,
  models,
  activeModelPath,
  history,
  isTraining,
  trainProgress,
  trainMessage,
  deviceDefault,
  onStartTrain,
  onSelectActiveModel,
}: TrainerViewProps) {
  const [outputName, setOutputName] = useState('automix_policy.pt');
  const [epochs, setEpochs] = useState(24);
  const [nPairs, setNPairs] = useState(192);
  const [batchSize, setBatchSize] = useState(32);
  const [lr, setLr] = useState(0.002);
  const [device, setDevice] = useState('auto');

  const maxLoss = Math.max(0.5, ...history.map((h) => h.loss));
  const minLoss = Math.min(maxLoss * 0.6, ...history.map((h) => h.loss));
  const lossSpan = Math.max(0.05, maxLoss - minLoss);

  const chartW = 620;
  const chartH = 210;
  const padL = 44;
  const padR = 44;
  const padT = 16;
  const padB = 26;
  const pw = chartW - padL - padR;
  const ph = chartH - padT - padB;

  const lossPoints = history
    .map((pt, i) => {
      const x = padL + (history.length <= 1 ? pw / 2 : (i / (history.length - 1)) * pw);
      const y = padT + ((maxLoss - pt.loss) / lossSpan) * ph;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const accPoints = history
    .map((pt, i) => {
      const x = padL + (history.length <= 1 ? pw / 2 : (i / (history.length - 1)) * pw);
      const y = padT + ((100 - pt.accuracy) / 100) * ph;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const latest = history[history.length - 1] ?? null;

  return (
    <div className="h-full overflow-y-auto p-5 max-w-[1360px] mx-auto space-y-4">
      <div className="grid grid-cols-12 gap-4">
        {/* Hyperparameters Card */}
        <div className="col-span-12 lg:col-span-5 studio-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-violet-500/20 border border-violet-400/30 flex items-center justify-center">
              <Brain className="w-5 h-5 text-violet-300" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">TransitionPolicyNet (1D-ResNet + BiGRU)</h3>
              <p className="text-[11px] text-slate-400">
                Treinamento self-supervised via Differentiable DJ Mixer (PyTorch)
              </p>
            </div>
          </div>

          <div className="space-y-3 pt-1">
            <div>
              <label className="text-[11px] font-mono-studio text-slate-400">Nome do Checkpoint (.pt)</label>
              <input
                type="text"
                value={outputName}
                onChange={(e) => setOutputName(e.target.value)}
                className="mt-1 w-full px-3 py-1.5 rounded-lg text-xs font-mono-studio bg-[#0a0e18] border border-white/[0.08] text-white"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-[11px] font-mono-studio text-slate-400 flex justify-between">
                  <span>Épocas</span>
                  <span className="text-violet-300">{epochs}</span>
                </label>
                <input type="range" min={6} max={80} step={2} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="studio-slider violet w-full mt-2" />
              </div>
              <div>
                <label className="text-[11px] font-mono-studio text-slate-400 flex justify-between">
                  <span>Pares DDSP</span>
                  <span className="text-cyan-300">{nPairs}</span>
                </label>
                <input type="range" min={64} max={512} step={32} value={nPairs} onChange={(e) => setNPairs(Number(e.target.value))} className="studio-slider w-full mt-2" />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="text-[10px] font-mono-studio text-slate-400">Batch</label>
                <select value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className="mt-1 w-full px-2 py-1.5 rounded-lg text-xs bg-[#0a0e18] border border-white/[0.08] text-white">
                  <option value={16}>16</option>
                  <option value={32}>32</option>
                  <option value={64}>64</option>
                </select>
              </div>
              <div>
                <label className="text-[10px] font-mono-studio text-slate-400">Learning Rate</label>
                <select value={lr} onChange={(e) => setLr(Number(e.target.value))} className="mt-1 w-full px-2 py-1.5 rounded-lg text-xs bg-[#0a0e18] border border-white/[0.08] text-white">
                  <option value={0.001}>1e-3</option>
                  <option value={0.002}>2e-3</option>
                  <option value={0.005}>5e-3</option>
                </select>
              </div>
              <div>
                <label className="text-[10px] font-mono-studio text-slate-400">Device</label>
                <select value={device} onChange={(e) => setDevice(e.target.value)} className="mt-1 w-full px-2 py-1.5 rounded-lg text-xs bg-[#0a0e18] border border-white/[0.08] text-white">
                  <option value="auto">Auto ({deviceDefault.toUpperCase()})</option>
                  <option value="mps">Apple MPS</option>
                  <option value="cpu">CPU</option>
                </select>
              </div>
            </div>
          </div>

          <button
            onClick={() => void onStartTrain({ output_name: outputName, epochs, n_pairs: nPairs, batch_size: batchSize, lr, device })}
            disabled={tracks.length === 0 || isTraining}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-xs font-semibold text-[#061018] bg-gradient-to-r from-violet-300 via-fuchsia-300 to-cyan-300 hover:brightness-110 disabled:opacity-40 cursor-pointer"
          >
            {isTraining ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
            <span>
              {isTraining
                ? `Treinando (${Math.round(trainProgress * 100)}%)...`
                : `Treinar na Biblioteca (${tracks.length} faixas)`}
            </span>
          </button>

          {isTraining && (
            <div className="space-y-1.5">
              <div className="h-1.5 rounded-full bg-white/[0.07] overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-violet-400 to-cyan-300 transition-all"
                  style={{ width: `${Math.round(trainProgress * 100)}%` }}
                />
              </div>
              <p className="text-[11px] font-mono-studio text-slate-300">{trainMessage}</p>
            </div>
          )}
        </div>

        {/* Live Telemetry Loss / Accuracy Chart */}
        <div className="col-span-12 lg:col-span-7 studio-panel rounded-2xl p-5 flex flex-col justify-between gap-4">
          <div className="flex items-center justify-between">
            <div>
              <h4 className="text-sm font-semibold text-white">Curva de Convergência em Tempo Real</h4>
              <p className="text-[11px] text-slate-400">
                Perda Psicoacústica (violeta) vs. Acurácia de Estilo DJ (esmeralda)
              </p>
            </div>
            {latest && (
              <div className="flex items-center gap-3 font-mono-studio text-xs">
                <span className="text-violet-300">Loss {latest.loss.toFixed(4)}</span>
                <span className="text-emerald-300">Acc {latest.accuracy.toFixed(1)}%</span>
              </div>
            )}
          </div>

          <div className="rounded-xl bg-[#080c15] border border-white/[0.07] p-2">
            {history.length > 0 ? (
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
                {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                  const y = padT + t * ph;
                  return (
                    <line key={t} x1={padL} x2={padL + pw} y1={y} y2={y} stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
                  );
                })}
                <polyline fill="none" stroke="#a78bfa" strokeWidth="2.5" points={lossPoints} />
                <polyline fill="none" stroke="#34d399" strokeWidth="2.2" strokeDasharray="5 3" points={accPoints} />
                <text x={padL - 6} y={padT + 8} textAnchor="end" fill="#a78bfa" fontSize="9.5" className="font-mono-studio">
                  {maxLoss.toFixed(2)}
                </text>
                <text x={padL - 6} y={padT + ph} textAnchor="end" fill="#a78bfa" fontSize="9.5" className="font-mono-studio">
                  {minLoss.toFixed(2)}
                </text>
                <text x={padL + pw + 6} y={padT + 8} textAnchor="start" fill="#34d399" fontSize="9.5" className="font-mono-studio">
                  100%
                </text>
                <text x={padL + pw + 6} y={padT + ph} textAnchor="start" fill="#34d399" fontSize="9.5" className="font-mono-studio">
                  0%
                </text>
              </svg>
            ) : (
              <div className="h-[210px] flex flex-col items-center justify-center text-center px-6">
                <Cpu className="w-8 h-8 text-violet-400/50 mb-2" />
                <p className="text-xs text-slate-400">
                  Inicie um treinamento para acompanhar os gradientes da <code className="text-violet-300">PsychoacousticMixLoss</code> convergindo em tempo real.
                </p>
              </div>
            )}
          </div>

          {/* Saved Models Checkpoints */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Checkpoints Salvos (.pt)
              </span>
              {activeModelPath && (
                <button
                  onClick={() => onSelectActiveModel(null)}
                  className="text-[11px] text-slate-400 hover:text-white cursor-pointer"
                >
                  Voltar ao Zero-Shot padrão
                </button>
              )}
            </div>
            {models.length === 0 ? (
              <p className="text-xs text-slate-500">Nenhum checkpoint salvo ainda.</p>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {models.map((m) => {
                  const active = activeModelPath === m.path;
                  return (
                    <button
                      key={m.path}
                      onClick={() => onSelectActiveModel(active ? null : m.path)}
                      className={`flex items-center justify-between gap-2 px-3 py-2 rounded-xl border text-left transition cursor-pointer ${
                        active
                          ? 'bg-emerald-500/15 border-emerald-400/45'
                          : 'bg-[#0b101b] hover:bg-white/[0.05] border-white/[0.06]'
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="text-xs font-mono-studio font-semibold text-white truncate">{m.name}</p>
                        <p className="text-[10px] font-mono-studio text-slate-400">{m.size_kb} KB</p>
                      </div>
                      {active ? (
                        <span className="flex items-center gap-1 text-[10px] font-semibold text-emerald-300 shrink-0">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Ativo
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 text-[10px] text-cyan-300 shrink-0">
                          <Sparkles className="w-3 h-3" /> Usar
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

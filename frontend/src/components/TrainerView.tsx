import { useState } from 'react';
import { Brain, CheckCircle2, Play } from 'lucide-react';
import type { ModelInfo, TrackSummary, TrainEpochPoint, TrainingDataSummary, TrainReportData } from '../types/studio';
import { Button, Disclosure, FieldLabel, Switch, inputClass } from './ui';

// Mesmos valores de MIN_REVIEWED_FOR_VALIDATION / MIN_REVIEWED_PAIRS_FOR_VALIDATION em src/automix/ml/trainer.py.
const MIN_REVIEWED_FOR_COMPARISON = 25;
const MIN_REVIEWED_PAIRS_FOR_COMPARISON = 5;
// Com poucas transições de teste, uma só já mexe vários pontos: abaixo disso, conta como empate.
const COMPARISON_MARGIN = 10;

function plural(n: number, one: string, many: string) {
  return `${n} ${n === 1 ? one : many}`;
}

function comparisonVerdict(net: number, rule: number) {
  if (net - rule >= COMPARISON_MARGIN)
    return 'O modelo já escolhe mais parecido com a revisão da IA do que a regra fixa. Use-o no próximo mix.';
  if (rule - net >= COMPARISON_MARGIN) return 'A regra fixa ainda acerta mais. Revise mais mixes com a IA e treine de novo.';
  return 'Praticamente empatado com a regra fixa. Mais revisões ajudam o modelo a passar dela.';
}

interface TrainerViewProps {
  tracks: TrackSummary[];
  models: ModelInfo[];
  activeModelPath: string | null;
  history: TrainEpochPoint[];
  lastTrain: TrainReportData | null;
  trainingData: TrainingDataSummary;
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
    use_reviewed: boolean;
  }) => Promise<void>;
  onSelectActiveModel: (path: string | null) => void;
}

export function TrainerView({
  tracks,
  models,
  activeModelPath,
  history,
  lastTrain,
  trainingData,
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
  const [useReviewed, setUseReviewed] = useState(true);
  const reviewedCount = trainingData.reviewed_transitions;

  const maxLoss = Math.max(0.5, ...history.map((h) => h.loss));
  const minLoss = Math.min(maxLoss * 0.6, ...history.map((h) => h.loss));
  const lossSpan = Math.max(0.05, maxLoss - minLoss);

  const chartW = 620;
  const chartH = 200;
  const padL = 40;
  const padR = 40;
  const padT = 14;
  const padB = 14;
  const pw = chartW - padL - padR;
  const ph = chartH - padT - padB;
  const xAt = (i: number) => padL + (history.length <= 1 ? pw / 2 : (i / (history.length - 1)) * pw);

  const lossPoints = history.map((pt, i) => `${xAt(i).toFixed(1)},${(padT + ((maxLoss - pt.loss) / lossSpan) * ph).toFixed(1)}`).join(' ');
  const accPoints = history.map((pt, i) => `${xAt(i).toFixed(1)},${(padT + ((100 - pt.accuracy) / 100) * ph).toFixed(1)}`).join(' ');
  const latest = history[history.length - 1] ?? null;

  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1100px] mx-auto p-6 space-y-6">
        <div>
          <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-fx">
            Policy Network
          </span>
          <h1 className="text-xl font-semibold text-fg tracking-[-0.02em] mt-0.5">Modelo de IA</h1>
          <p className="text-[13px] text-muted mt-0.5 max-w-[68ch]">
            Opcional. O AutoMix já funciona sem treino. Treinar ensina o modelo a escolher transições a partir das suas
            músicas, e o modelo treinado pode ser usado ao criar o mix.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-6 items-start">
          {/* Treino */}
          <section aria-labelledby="train-title" className="studio-panel rounded-xl p-5 space-y-5">
            <h2 id="train-title" className="text-base font-semibold text-fg">
              Treinar
            </h2>

            <div>
              <FieldLabel value={epochs}>Rodadas de treino</FieldLabel>
              <input type="range" min={6} max={80} step={2} value={epochs} aria-label="Rodadas de treino (épocas)" onChange={(e) => setEpochs(Number(e.target.value))} className="studio-slider w-full" />
            </div>
            <div>
              <FieldLabel value={nPairs}>Exemplos de transição</FieldLabel>
              <input type="range" min={64} max={512} step={32} value={nPairs} aria-label="Exemplos de transição (pares)" onChange={(e) => setNPairs(Number(e.target.value))} className="studio-slider w-full" />
              <p className="mt-1.5 text-xs text-subtle">Mais exemplos e rodadas = melhor resultado, treino mais demorado.</p>
            </div>

            <div className="rounded-lg border border-line px-3 py-2.5">
              <p className="text-[13px] text-fg">Revisões da IA</p>
              {reviewedCount === 0 ? (
                <p className="text-xs text-subtle mt-0.5 leading-snug">
                  Quando a IA revisa um mix, as transições aprovadas viram exemplos para o modelo. Nenhuma ainda.
                </p>
              ) : useReviewed ? (
                <p className="text-xs text-muted mt-0.5 leading-snug">
                  {reviewedCount === 1 ? '1 transição aprovada entra' : `${reviewedCount} transições aprovadas entram`} no treino
                  {trainingData.style_changed > 0 && `, ${trainingData.style_changed} com o estilo corrigido pela IA`}.
                </p>
              ) : (
                <p className="text-xs text-subtle mt-0.5 leading-snug">
                  {plural(reviewedCount, 'transição guardada', 'transições guardadas')}, fora deste treino (veja Avançado).
                </p>
              )}
            </div>

            <Disclosure title="Avançado" className="border-t border-line pt-2">
              <div className="space-y-4">
                <Switch
                  checked={useReviewed}
                  onChange={setUseReviewed}
                  label="Aprender com as revisões da IA"
                  hint="As transições aprovadas nas revisões contam mais que os exemplos sorteados."
                />
                <div>
                  <FieldLabel htmlFor="ckpt-name">Nome do arquivo</FieldLabel>
                  <input id="ckpt-name" type="text" value={outputName} onChange={(e) => setOutputName(e.target.value)} className={`${inputClass} font-mono-studio`} />
                </div>
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <FieldLabel htmlFor="batch">Lote</FieldLabel>
                    <select id="batch" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className={inputClass}>
                      <option value={16}>16</option>
                      <option value={32}>32</option>
                      <option value={64}>64</option>
                    </select>
                  </div>
                  <div>
                    <FieldLabel htmlFor="lr">Taxa</FieldLabel>
                    <select id="lr" value={lr} onChange={(e) => setLr(Number(e.target.value))} className={inputClass} title="Taxa de aprendizado">
                      <option value={0.001}>1e-3</option>
                      <option value={0.002}>2e-3</option>
                      <option value={0.005}>5e-3</option>
                    </select>
                  </div>
                  <div>
                    <FieldLabel htmlFor="device">Processador</FieldLabel>
                    <select id="device" value={device} onChange={(e) => setDevice(e.target.value)} className={inputClass}>
                      <option value="auto">Auto ({deviceDefault.toUpperCase()})</option>
                      <option value="mps">GPU Apple</option>
                      <option value="cpu">CPU</option>
                    </select>
                  </div>
                </div>
              </div>
            </Disclosure>

            <div className="space-y-2">
              <Button
                variant="primary"
                size="lg"
                className="w-full"
                loading={isTraining}
                disabled={tracks.length === 0}
                onClick={() =>
                  void onStartTrain({ output_name: outputName, epochs, n_pairs: nPairs, batch_size: batchSize, lr, device, use_reviewed: useReviewed })
                }
                icon={<Play className="w-4 h-4 fill-current" />}
              >
                {isTraining ? `Treinando… ${Math.round(trainProgress * 100)}%` : `Treinar com ${tracks.length} músicas`}
              </Button>
              {isTraining && <p className="text-xs text-muted">{trainMessage}</p>}
              {tracks.length === 0 && <p className="text-xs text-subtle text-center">Adicione músicas primeiro.</p>}
            </div>
          </section>

          <div className="space-y-6 min-w-0">
            {/* Evolução */}
            <section aria-labelledby="chart-title" className="studio-panel rounded-xl p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-3 mb-3">
                <h2 id="chart-title" className="text-base font-semibold text-fg">
                  Evolução do treino
                </h2>
                <div className="flex items-center gap-4 text-xs text-muted">
                  <span className="flex items-center gap-1.5">
                    <span aria-hidden className="w-3 h-0.5 rounded bg-[#a78bfa]" /> Erro (menor é melhor)
                    {latest && <span className="text-fg tabular-nums">{latest.loss.toFixed(3)}</span>}
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span aria-hidden className="w-3 h-0.5 rounded bg-ok" /> Acerto de estilo
                    {latest && <span className="text-fg tabular-nums">{latest.accuracy.toFixed(0)}%</span>}
                  </span>
                </div>
              </div>
              {history.length > 0 ? (
                <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto" role="img" aria-label="Gráfico de erro e acerto por rodada de treino">
                  {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                    <line key={t} x1={padL} x2={padL + pw} y1={padT + t * ph} y2={padT + t * ph} stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
                  ))}
                  <polyline fill="none" stroke="#a78bfa" strokeWidth="2" strokeLinejoin="round" points={lossPoints} />
                  <polyline fill="none" stroke="#34d399" strokeWidth="2" strokeLinejoin="round" points={accPoints} />
                  <text x={padL - 6} y={padT + 8} textAnchor="end" fill="#7f889a" fontSize="10">{maxLoss.toFixed(2)}</text>
                  <text x={padL - 6} y={padT + ph} textAnchor="end" fill="#7f889a" fontSize="10">{minLoss.toFixed(2)}</text>
                  <text x={padL + pw + 6} y={padT + 8} textAnchor="start" fill="#7f889a" fontSize="10">100%</text>
                  <text x={padL + pw + 6} y={padT + ph} textAnchor="start" fill="#7f889a" fontSize="10">0%</text>
                </svg>
              ) : (
                <div className="h-[200px] flex flex-col items-center justify-center text-center rounded-lg border border-dashed border-line">
                  <Brain className="w-6 h-6 text-subtle mb-2" aria-hidden />
                  <p className="text-[13px] text-muted">O gráfico aparece aqui durante o treino.</p>
                </div>
              )}
            </section>

            {/* Resultado do último treino */}
            {lastTrain && !isTraining && (
              <section aria-labelledby="result-title" className="studio-panel rounded-xl p-5 space-y-3">
                <h2 id="result-title" className="text-base font-semibold text-fg">
                  Último treino
                </h2>
                {lastTrain.reviewed_val_net_agreement !== null && lastTrain.reviewed_val_rule_agreement !== null ? (
                  <>
                    <p className="text-[13px] text-muted max-w-[60ch]">
                      Em {plural(lastTrain.reviewed_val_examples, 'transição revisada', 'transições revisadas')} de{' '}
                      {plural(lastTrain.reviewed_val_pairs, 'par de músicas', 'pares de músicas')} que o modelo não viu no
                      treino, quantas vezes cada um escolheu o mesmo estilo que a IA:
                    </p>
                    <dl className="grid grid-cols-2 gap-3">
                      <div className="rounded-lg border border-line px-3 py-2.5">
                        <dt className="text-xs text-muted">Modelo treinado</dt>
                        <dd className="text-2xl font-semibold text-fg tabular-nums mt-0.5">
                          {Math.round(lastTrain.reviewed_val_net_agreement)}%
                        </dd>
                      </div>
                      <div className="rounded-lg border border-line px-3 py-2.5">
                        <dt className="text-xs text-muted">Regra fixa (sem modelo)</dt>
                        <dd className="text-2xl font-semibold text-muted tabular-nums mt-0.5">
                          {Math.round(lastTrain.reviewed_val_rule_agreement)}%
                        </dd>
                      </div>
                    </dl>
                    <p className="text-[13px] text-fg">
                      {comparisonVerdict(
                        Math.round(lastTrain.reviewed_val_net_agreement),
                        Math.round(lastTrain.reviewed_val_rule_agreement)
                      )}
                    </p>
                  </>
                ) : lastTrain.reviewed_examples > 0 ? (
                  <p className="text-[13px] text-muted max-w-[60ch]">
                    Aprendeu com {plural(lastTrain.reviewed_examples, 'transição revisada', 'transições revisadas')} pela IA. Com{' '}
                    {MIN_REVIEWED_FOR_COMPARISON} ou mais, de pelo menos {MIN_REVIEWED_PAIRS_FOR_COMPARISON} pares de músicas
                    diferentes, aparece aqui se o modelo já escolhe melhor que a regra fixa.
                  </p>
                ) : (
                  <p className="text-[13px] text-muted max-w-[60ch]">
                    Treinado só com exemplos sorteados das suas músicas, então o modelo aprende a imitar a regra fixa. Revise
                    mixes com a IA para ele aprender além dela.
                  </p>
                )}
                {lastTrain.val_style_accuracy !== null && (
                  <p className="text-xs text-subtle tabular-nums">
                    Acerto de estilo nos exemplos de teste: {Math.round(lastTrain.val_style_accuracy)}%
                  </p>
                )}
              </section>
            )}

            {/* Modelos salvos */}
            <section aria-labelledby="models-title" className="studio-panel rounded-xl p-5">
              <div className="flex items-center justify-between gap-3 mb-3">
                <h2 id="models-title" className="text-base font-semibold text-fg">
                  Modelos salvos
                </h2>
                {activeModelPath && (
                  <Button size="sm" variant="ghost" onClick={() => onSelectActiveModel(null)}>
                    Voltar ao padrão
                  </Button>
                )}
              </div>
              {models.length === 0 ? (
                <p className="text-[13px] text-subtle">Nenhum modelo treinado ainda.</p>
              ) : (
                <ul className="divide-y divide-line">
                  {models.map((m) => {
                    const active = activeModelPath === m.path;
                    return (
                      <li key={m.path} className="flex items-center justify-between gap-3 py-2.5">
                        <div className="min-w-0">
                          <p className="text-[13px] text-fg truncate font-mono-studio">{m.name}</p>
                          <p className="text-xs text-subtle tabular-nums">{m.size_kb} KB</p>
                        </div>
                        {active ? (
                          <span className="flex items-center gap-1.5 text-xs font-medium text-ok">
                            <CheckCircle2 className="w-4 h-4" aria-hidden /> Em uso
                          </span>
                        ) : (
                          <Button size="sm" variant="secondary" onClick={() => onSelectActiveModel(m.path)}>
                            Usar este
                          </Button>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}

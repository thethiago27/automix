import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, RotateCcw, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import type { CreativityLevel, EnergyArc, LlmReviewHealth, MixMode, ModelInfo } from '../types/studio';
import { CREATIVITY_LEVELS, ENERGY_ARCS, MIX_MODES, formatTime } from '../utils/music';
import { Button, Disclosure, FieldLabel, Segmented, Switch, inputClass } from './ui';

export interface CreateMixOptions {
  energy_arc: EnergyArc;
  mix_mode: MixMode;
  creativity: CreativityLevel;
  allow_loops: boolean;
  allow_cuts: boolean;
  target_lufs: number;
  transition_beats: number | null;
  allow_pitch_shift: boolean;
  use_stems: boolean;
  add_track_fx: boolean;
  ddsp_steps: number;
  model_path: string | null;
  auto_review: boolean;
  review_model: string | null;
  review_api_key: string | null;
  save_review_api_key: boolean;
  review_instructions: string | null;
}

interface CreateMixPanelProps {
  trackCount: number;
  hasPlan: boolean;
  /** Músicas da biblioteca que não estão no mix atual. */
  missingFromPlan: number;
  planTrackCount: number;
  planDurationSec?: number | null;
  isBusy: boolean;
  models: ModelInfo[];
  activeModelPath: string | null;
  llmHealth?: LlmReviewHealth;
  onLlmHealthChange?: (next: LlmReviewHealth) => void;
  onSubmit: (opts: CreateMixOptions) => void;
  onGoToMix: () => void;
}

export function CreateMixPanel({
  trackCount,
  hasPlan,
  missingFromPlan,
  planTrackCount,
  planDurationSec,
  isBusy,
  models,
  activeModelPath,
  llmHealth,
  onLlmHealthChange,
  onSubmit,
  onGoToMix,
}: CreateMixPanelProps) {
  const [arc, setArc] = useState<EnergyArc>('warmup_peak_cooldown');
  const [mixMode, setMixMode] = useState<MixMode>('club');
  const [creativity, setCreativity] = useState<CreativityLevel>('club');
  const [allowLoops, setAllowLoops] = useState(true);
  const [allowCuts, setAllowCuts] = useState(true);
  const [beats, setBeats] = useState<number | null>(null);
  const [targetLufs, setTargetLufs] = useState(-14.0);
  const [ddspSteps, setDdspSteps] = useState(110);
  const [allowPitchShift, setAllowPitchShift] = useState(true);
  const [useStems, setUseStems] = useState(false);
  const [addTrackFx, setAddTrackFx] = useState(true);
  const [modelPath, setModelPath] = useState<string | null>(activeModelPath);
  const [autoReview, setAutoReview] = useState(false);
  const [reviewModel, setReviewModel] = useState<string>(llmHealth?.default_model ?? 'anthropic/claude-sonnet-5.5');
  const [reviewApiKey, setReviewApiKey] = useState('');
  const [saveReviewApiKey, setSaveReviewApiKey] = useState(true);
  const [savingKey, setSavingKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);
  const [reviewInstructions, setReviewInstructions] = useState('');
  const [editing, setEditing] = useState(false);

  useEffect(() => setModelPath(activeModelPath), [activeModelPath]);
  useEffect(() => {
    if (llmHealth?.default_model) setReviewModel(llmHealth.default_model);
  }, [llmHealth?.default_model]);

  const reviewReady = !autoReview || Boolean(llmHealth?.configured || reviewApiKey.trim().length > 0);
  const canCreate = trackCount >= 2 && !isBusy && reviewReady;
  const llmAvailable = llmHealth?.available ?? false;
  const selectedReviewNote = llmHealth?.suggested_models.find((m) => m.id === reviewModel)?.note;

  const submit = () => {
    onSubmit({
      energy_arc: arc,
      mix_mode: mixMode,
      creativity,
      allow_loops: allowLoops,
      allow_cuts: allowCuts,
      target_lufs: targetLufs,
      transition_beats: beats,
      allow_pitch_shift: allowPitchShift,
      use_stems: useStems,
      add_track_fx: addTrackFx,
      ddsp_steps: ddspSteps,
      model_path: modelPath,
      auto_review: autoReview,
      review_model: autoReview ? reviewModel : null,
      review_api_key: autoReview && reviewApiKey.trim() ? reviewApiKey.trim() : null,
      save_review_api_key: autoReview && Boolean(reviewApiKey.trim()) && saveReviewApiKey,
      review_instructions: autoReview && reviewInstructions.trim() ? reviewInstructions.trim() : null,
    });
  };

  if (hasPlan && !editing) {
    return (
      <section aria-labelledby="create-mix-title" className="studio-panel rounded-xl p-5">
        <div className="flex items-center gap-2 text-ok">
          <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden />
          <span className="text-[11px] font-mono-studio font-semibold uppercase tracking-wider">Set montado</span>
        </div>
        <h2 id="create-mix-title" className="mt-1.5 text-base font-semibold text-fg tracking-[-0.01em]">
          Mix pronto para audição
        </h2>

        <div className="mt-3 grid grid-cols-2 gap-2">
          <div className="studio-well rounded-lg px-3 py-2">
            <span className="block text-[10px] font-mono-studio uppercase tracking-wider text-subtle">Faixas</span>
            <span className="block mt-0.5 text-sm font-mono-studio font-semibold text-fg">{planTrackCount}</span>
          </div>
          <div className="studio-well rounded-lg px-3 py-2">
            <span className="block text-[10px] font-mono-studio uppercase tracking-wider text-subtle">Duração</span>
            <span className="block mt-0.5 text-sm font-mono-studio font-semibold text-fg">
              {planDurationSec ? formatTime(planDurationSec) : '—'}
            </span>
          </div>
        </div>

        <p className="mt-3 text-[13px] text-muted leading-relaxed">
          {missingFromPlan > 0
            ? `${missingFromPlan} ${missingFromPlan === 1 ? 'música nova ainda não entrou' : 'músicas novas ainda não entraram'}. Refaça o mix para incluir.`
            : 'Ouça as transições, ajuste pontos de entrada/saída e refine curvas na etapa Mix.'}
        </p>
        <div className="mt-4 space-y-2">
          <Button variant="primary" size="lg" className="w-full" onClick={onGoToMix} icon={<ArrowRight className="w-4 h-4" />}>
            Abrir estúdio do mix
          </Button>
          <Button
            variant={missingFromPlan > 0 ? 'secondary' : 'ghost'}
            size="lg"
            className="w-full"
            disabled={isBusy}
            onClick={() => setEditing(true)}
            icon={<RotateCcw className="w-4 h-4" />}
          >
            Refazer o mix
          </Button>
        </div>
      </section>
    );
  }

  return (
    <section aria-labelledby="create-mix-title" className="studio-panel rounded-xl p-5">
      <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-accent">
        Auto-Planner
      </span>
      <h2 id="create-mix-title" className="mt-0.5 text-base font-semibold text-fg tracking-[-0.01em]">
        {hasPlan ? 'Refazer o mix' : 'Criar o mix'}
      </h2>
      <p className="mt-1 text-[13px] text-muted leading-relaxed">
        Escolhe a sequência harmônica, pontos de entrada/saída e otimiza cada transição via DDSP.
      </p>

      {/* Energia */}
      <fieldset className="mt-5">
        <legend className="text-xs font-medium text-muted mb-2">Curva de energia do set</legend>
        <div role="radiogroup" aria-label="Energia do set" className="space-y-1.5">
          {ENERGY_ARCS.map((item) => {
            const active = arc === item.value;
            const coords = item.curve.map((v, i) => ({
              x: (i / (item.curve.length - 1)) * 46 + 2,
              y: 22 - v * 17,
            }));
            const linePts = coords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
            const areaPath = `M 2,24 ${coords.map((p) => `L ${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')} L 48,24 Z`;
            return (
              <button
                key={item.value}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setArc(item.value)}
                className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg border text-left transition-all duration-150 cursor-pointer ${
                  active
                    ? 'bg-accent-soft border-accent/55 shadow-[inset_0_1px_0_rgba(34,211,238,0.18)]'
                    : 'bg-well/45 border-line hover:bg-raised/70 hover:border-line-strong'
                }`}
              >
                <svg viewBox="0 0 50 26" className="w-11 h-6 shrink-0" aria-hidden>
                  <path
                    d={areaPath}
                    fill={active ? 'rgba(34, 211, 238, 0.22)' : 'rgba(148, 163, 184, 0.08)'}
                  />
                  <polyline
                    fill="none"
                    stroke={active ? 'var(--color-accent)' : 'var(--color-subtle)'}
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    points={linePts}
                  />
                </svg>
                <span className="min-w-0">
                  <span className={`block text-[13px] font-medium ${active ? 'text-fg' : 'text-fg/90'}`}>{item.title}</span>
                  <span className="block text-[11.5px] text-subtle leading-snug">{item.desc}</span>
                </span>
              </button>
            );
          })}
        </div>
      </fieldset>

      {/* Seleção de trechos (Mix Mode) */}
      <div className="mt-5">
        <FieldLabel>Seleção de trechos</FieldLabel>
        <Segmented
          label="Modo de seleção de trechos"
          value={mixMode}
          onChange={setMixMode}
          className="w-full"
          options={MIX_MODES.map((m) => ({ value: m.value, label: m.short, title: m.desc }))}
        />
        <p className="mt-1.5 text-xs text-subtle">
          {MIX_MODES.find((m) => m.value === mixMode)?.desc}
        </p>
      </div>

      {/* Criatividade DJ (FX + Loops + Cortes) */}
      <div className="mt-4">
        <FieldLabel>Criatividade DJ (FX & Loops)</FieldLabel>
        <Segmented
          label="Nível de criatividade DJ"
          value={creativity}
          onChange={setCreativity}
          className="w-full"
          options={CREATIVITY_LEVELS.map((c) => ({ value: c.value, label: c.title, title: c.desc }))}
        />
        <p className="mt-1.5 text-xs text-subtle">
          {CREATIVITY_LEVELS.find((c) => c.value === creativity)?.desc}
        </p>
      </div>

      {/* Duração das transições */}
      <div className="mt-5">
        <FieldLabel>Duração das transições</FieldLabel>
        <Segmented
          label="Duração das transições"
          value={beats}
          onChange={setBeats}
          className="w-full"
          options={[
            { value: null, label: 'Auto', title: 'O AutoMix escolhe para cada transição' },
            { value: 8, label: '8', title: '8 batidas (2 compassos)' },
            { value: 16, label: '16', title: '16 batidas (4 compassos)' },
            { value: 24, label: '24', title: '24 batidas (6 compassos)' },
            { value: 32, label: '32', title: '32 batidas (8 compassos)' },
          ]}
        />
        <p className="mt-1.5 text-xs text-subtle">Em batidas. Auto escolhe o ideal para cada par.</p>
      </div>

      <Disclosure title="Opções avançadas" className="mt-4 border-t border-line pt-2">
        <div className="space-y-5">
          <div>
            <FieldLabel value={`${targetLufs.toFixed(1)} LUFS`}>Volume final</FieldLabel>
            <input
              type="range"
              min={-18}
              max={-8}
              step={0.5}
              value={targetLufs}
              aria-label="Volume final em LUFS"
              onChange={(e) => setTargetLufs(parseFloat(e.target.value))}
              className="studio-slider w-full"
            />
            <p className="mt-1.5 text-xs text-subtle">−14 é o padrão de streaming. Mais perto de 0 = mais alto.</p>
          </div>

          <div>
            <FieldLabel value={`${ddspSteps} passos`}>Refinamento das transições</FieldLabel>
            <input
              type="range"
              min={40}
              max={240}
              step={20}
              value={ddspSteps}
              aria-label="Passos de otimização das transições"
              onChange={(e) => setDdspSteps(parseInt(e.target.value, 10))}
              className="studio-slider w-full"
            />
            <p className="mt-1.5 text-xs text-subtle">Mais passos deixam as transições mais limpas, mas demoram mais.</p>
          </div>

          <div className="divide-y divide-line">
            <Switch
              checked={allowPitchShift}
              onChange={setAllowPitchShift}
              label="Ajustar o tom para combinar"
              hint="Sobe ou desce até 1 semitom quando as tonalidades não combinam."
            />
            <Switch
              checked={addTrackFx}
              onChange={setAddTrackFx}
              label="Efeitos criativos nas faixas"
              hint="Risers, rolls, sub drops, phaser e gates nos momentos ideais."
            />
            <Switch
              checked={allowLoops}
              onChange={setAllowLoops}
              label="Loops e repetições automáticas"
              hint="Usa Loop-Out em grooves instrumentais e repetições antes de drops."
            />
            <Switch
              checked={allowCuts}
              onChange={setAllowCuts}
              label="Cortar trechos parados longos"
              hint="Pula breakdowns mortos no meio da faixa alinhado ao compasso."
            />
            <Switch
              checked={useStems}
              onChange={setUseStems}
              label="Separar voz e bateria"
              hint="Evita vozes atropeladas. Bem mais lento."
            />
          </div>

          <div>
            <FieldLabel htmlFor="mix-model">Modelo</FieldLabel>
            <select
              id="mix-model"
              value={modelPath ?? ''}
              onChange={(e) => setModelPath(e.target.value || null)}
              className={inputClass}
            >
              <option value="">Padrão (não precisa de treino)</option>
              {models.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          {llmAvailable && (
            <div>
              <Switch
                checked={autoReview}
                onChange={setAutoReview}
                label="Revisar com IA ao terminar"
                hint={
                  llmHealth?.configured
                    ? llmHealth.key_source === 'saved'
                      ? `Chave salva no aplicativo (${llmHealth.key_hint ?? 'configurada'}).`
                      : 'Um modelo de linguagem confere e corrige o mix logo depois de criado.'
                    : `Cole a chave ${llmHealth?.env_var ?? 'AI_GATEWAY_API_KEY'} abaixo ou defina no terminal.`
                }
              />
              {autoReview && (
                <div className="mt-2 space-y-2">
                  <select
                    value={reviewModel}
                    aria-label="Modelo de linguagem da revisão"
                    onChange={(e) => setReviewModel(e.target.value)}
                    className={inputClass}
                  >
                    {(llmHealth?.suggested_models ?? []).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                  {selectedReviewNote && (
                    <p className="text-xs text-subtle">{selectedReviewNote}</p>
                  )}
                  {!llmHealth?.configured && (
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2">
                        <input
                          type="password"
                          value={reviewApiKey}
                          onChange={(e) => {
                            setReviewApiKey(e.target.value);
                            if (keyError) setKeyError(null);
                          }}
                          placeholder={`Chave ${llmHealth?.env_var ?? 'AI_GATEWAY_API_KEY'} (vck_…)`}
                          aria-label={`Chave ${llmHealth?.env_var ?? 'AI_GATEWAY_API_KEY'}`}
                          className={`${inputClass} flex-1 font-mono-studio`}
                        />
                        <Button
                          size="sm"
                          variant="secondary"
                          disabled={!reviewApiKey.trim()}
                          loading={savingKey}
                          onClick={async () => {
                            const trimmed = reviewApiKey.trim();
                            if (!trimmed) return;
                            setSavingKey(true);
                            setKeyError(null);
                            try {
                              const res = await api.saveAiGatewayKey(trimmed);
                              onLlmHealthChange?.(res.llm_review);
                              setReviewApiKey('');
                            } catch (err) {
                              setKeyError(err instanceof Error ? err.message : 'Erro ao salvar chave');
                            } finally {
                              setSavingKey(false);
                            }
                          }}
                        >
                          Salvar
                        </Button>
                      </div>
                      <label className="inline-flex items-center gap-2 text-xs text-muted cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={saveReviewApiKey}
                          onChange={(e) => setSaveReviewApiKey(e.target.checked)}
                          className="rounded border-line bg-well accent-accent"
                        />
                        <span>Salvar chave no aplicativo</span>
                      </label>
                      {keyError && <p className="text-xs text-bad">{keyError}</p>}
                    </div>
                  )}
                  <input
                    type="text"
                    value={reviewInstructions}
                    onChange={(e) => setReviewInstructions(e.target.value)}
                    placeholder="Pedido opcional (ex.: transições mais suaves)"
                    aria-label="Pedido para a revisão"
                    className={inputClass}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      </Disclosure>

      <div className="mt-5 pt-4 border-t border-line space-y-2">
        {hasPlan ? (
          <>
            <Button
              variant="primary"
              size="lg"
              className="w-full"
              disabled={!canCreate}
              onClick={() => {
                submit();
                setEditing(false);
              }}
              icon={<Sparkles className="w-4 h-4" />}
            >
              Refazer com {trackCount} músicas
            </Button>
            <Button variant="ghost" size="lg" className="w-full" onClick={() => setEditing(false)}>
              Cancelar
            </Button>
            <p className="text-xs text-subtle text-center">O mix atual será substituído.</p>
          </>
        ) : (
          <>
            <Button
              variant="primary"
              size="lg"
              className="w-full"
              disabled={!canCreate}
              onClick={submit}
              icon={<Sparkles className="w-4 h-4" />}
            >
              Criar mix com {trackCount} {trackCount === 1 ? 'música' : 'músicas'}
            </Button>
            {trackCount < 2 && (
              <p className="text-xs text-subtle text-center">Adicione pelo menos 2 músicas.</p>
            )}
          </>
        )}
      </div>
    </section>
  );
}

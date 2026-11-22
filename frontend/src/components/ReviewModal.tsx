import { useEffect, useState } from 'react';
import { AlertTriangle, ArrowRight, KeyRound, RefreshCw, ShieldCheck, X } from 'lucide-react';
import { api } from '../api/client';
import type { LlmReviewHealth, MixAuditData, PendingReviewData, ReviewReportData } from '../types/studio';
import { toPlainIssue } from '../utils/audit';
import { IssueList } from './TransitionDetail';
import { Button, Disclosure, FieldLabel, IconButton, Switch, inputClass } from './ui';

interface ReviewModalProps {
  open: boolean;
  isBusy: boolean;
  llmHealth: LlmReviewHealth | undefined;
  lastReview: ReviewReportData | null;
  pendingReview?: PendingReviewData | null;
  onApplyPending?: (overwrite: boolean) => Promise<void>;
  onDiscardPending?: () => Promise<void>;
  onClose: () => void;
  onRunReview: (opts: {
    model_id: string | null;
    api_key: string | null;
    max_turns: number;
    ddsp_steps: number;
    allow_reorder: boolean;
    allow_audio_audit: boolean;
    include_diagnostic_image: boolean;
    user_instructions: string | null;
  }) => void;
}

const DEFAULT_REVIEW_MODEL_ID = 'anthropic/claude-sonnet-5.5';

function isAllowedLlmModel(id: string): boolean {
  let clean = id.trim();
  if (clean.toLowerCase().startsWith('gateway:')) {
    clean = clean.slice('gateway:'.length).trim();
  }
  const lower = clean.toLowerCase();
  return (
    (lower.startsWith('anthropic/') && lower.length > 'anthropic/'.length) ||
    (lower.startsWith('google/gemini-') && lower.length > 'google/gemini-'.length)
  );
}

const VERDICT_LABEL: Record<ReviewReportData['verdict'], { label: string; className: string }> = {
  impeccable: { label: 'Impecável', className: 'text-ok' },
  improved: { label: 'Melhorado', className: 'text-accent' },
  approved: { label: 'Aprovado', className: 'text-ok' },
  needs_attention: { label: 'Precisa de atenção', className: 'text-warn' },
};

export function ReviewModal({
  open,
  isBusy,
  llmHealth,
  lastReview,
  pendingReview,
  onApplyPending,
  onDiscardPending,
  onClose,
  onRunReview,
}: ReviewModalProps) {
  const [pendingAction, setPendingAction] = useState<'apply' | 'discard' | null>(null);
  const defaultModel = llmHealth?.default_model ?? DEFAULT_REVIEW_MODEL_ID;
  const [modelId, setModelId] = useState(defaultModel);
  const [customModel, setCustomModel] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [instructions, setInstructions] = useState('');
  const [allowReorder, setAllowReorder] = useState(true);
  const [allowAudioAudit, setAllowAudioAudit] = useState(true);
  const [includeDiagImg, setIncludeDiagImg] = useState(false);
  const [maxTurns, setMaxTurns] = useState(10);

  const [audit, setAudit] = useState<MixAuditData | null>(null);
  const [loadingAudit, setLoadingAudit] = useState(false);

  const refreshAudit = async () => {
    setLoadingAudit(true);
    try {
      setAudit(await api.auditPlan());
    } catch {
      setAudit(null);
    } finally {
      setLoadingAudit(false);
    }
  };

  useEffect(() => {
    if (open) {
      setModelId(llmHealth?.default_model ?? DEFAULT_REVIEW_MODEL_ID);
      void refreshAudit();
    }
  }, [open, llmHealth?.default_model, lastReview]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const isConfigured = Boolean(llmHealth?.configured || apiKey.trim().length > 0);
  const suggestedModels = llmHealth?.suggested_models ?? [];
  const selectedModel = suggestedModels.find((m) => m.id === modelId);
  const customTrimmed = customModel.trim();
  const customModelInvalid = modelId === '__custom__' && customTrimmed.length > 0 && !isAllowedLlmModel(customTrimmed);
  const activeModel = modelId === '__custom__' ? customTrimmed || defaultModel : modelId;
  const verdict = lastReview ? VERDICT_LABEL[lastReview.verdict] : null;
  const envVar = llmHealth?.env_var ?? 'AI_GATEWAY_API_KEY';
  const openIssues = audit ? audit.issues.filter((i) => !i.resolved && i.severity !== 'info').map(toPlainIssue) : [];

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="review-title"
        onClick={(e) => e.stopPropagation()}
        className="animate-fade-in w-full max-w-[680px] max-h-[90vh] flex flex-col rounded-xl bg-panel border border-line-strong shadow-[0_24px_64px_-12px_rgba(0,0,0,0.8)]"
      >
        <div className="px-5 py-4 border-b border-line flex items-start justify-between gap-3 bg-panel/80">
          <div className="min-w-0">
            <h2 id="review-title" className="text-base font-semibold text-fg flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-fx" aria-hidden />
              Revisar mix com IA
            </h2>
            <p className="mt-1 text-[13px] text-muted">
              Um modelo de linguagem ouve, confere e corrige o mix: pontos de entrada e saída, graves, vozes e estilos.
            </p>
          </div>
          <IconButton label="Fechar" onClick={onClose}>
            <X className="w-4 h-4" />
          </IconButton>
        </div>

        <div className="p-5 space-y-6 overflow-y-auto flex-1">
          {/* Revisão guardada sem aplicar: terminou depois que o mix mudou */}
          {pendingReview && (
            <section aria-labelledby="review-pending" className="rounded-lg border border-warn/40 bg-warn/5 p-4 space-y-3">
              <h3 id="review-pending" className="text-[13px] font-semibold text-fg flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-warn" aria-hidden />
                Revisão guardada sem aplicar
              </h3>
              <p className="text-[13px] text-muted">
                A IA terminou depois que o mix mudou, então nada foi sobrescrito. A revisão levaria a nota de{' '}
                <span className="tabular-nums text-fg">{Math.round(pendingReview.review.score_before)}</span> para{' '}
                <span className="tabular-nums text-fg">{Math.round(pendingReview.review.score_after)}</span>.
              </p>
              {pendingReview.user_changes.length > 0 ? (
                <div>
                  <p className="text-xs text-muted mb-1">O que mudou no mix depois que a revisão começou:</p>
                  <ul className="list-disc pl-5 space-y-0.5 text-xs text-fg max-h-32 overflow-y-auto">
                    {pendingReview.user_changes.map((c) => (
                      <li key={c}>{c}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="text-xs text-muted">O mix voltou a ficar igual ao que a IA revisou: dá para usar a revisão sem perder nada.</p>
              )}
              {pendingReview.review.summary && (
                <p className="text-xs text-muted leading-relaxed">{pendingReview.review.summary}</p>
              )}
              {pendingReview.review.changes.length > 0 && (
                <div>
                  <p className="text-xs text-muted mb-1">
                    O que a revisão da IA alteraria ({pendingReview.review.changes.length}{' '}
                    {pendingReview.review.changes.length === 1 ? 'mudança' : 'mudanças'}):
                  </p>
                  <ol className="space-y-1.5 text-xs max-h-36 overflow-y-auto pr-1">
                    {pendingReview.review.changes.map((ch) => (
                      <li key={ch.step}>
                        <span className="text-fg">{ch.summary}</span>
                        {ch.reason && <span className="block text-[11px] text-subtle">{ch.reason}</span>}
                      </li>
                    ))}
                  </ol>
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                <Button
                  size="sm"
                  variant="primary"
                  loading={pendingAction === 'apply'}
                  disabled={isBusy || pendingAction !== null}
                  onClick={async () => {
                    setPendingAction('apply');
                    try {
                      await onApplyPending?.(pendingReview.user_changes.length > 0);
                    } finally {
                      setPendingAction(null);
                    }
                  }}
                >
                  {pendingReview.user_changes.length > 0 ? 'Usar a revisão e descartar essas mudanças' : 'Usar a revisão'}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  loading={pendingAction === 'discard'}
                  disabled={pendingAction !== null}
                  onClick={async () => {
                    setPendingAction('discard');
                    try {
                      await onDiscardPending?.();
                    } finally {
                      setPendingAction(null);
                    }
                  }}
                >
                  Manter o mix como está
                </Button>
              </div>
            </section>
          )}

          {/* Situação atual */}
          <section aria-labelledby="review-now">
            <div className="flex items-center justify-between gap-2 mb-2">
              <h3 id="review-now" className="text-[13px] font-semibold text-fg">
                Situação atual{audit && <span className="font-normal text-muted tabular-nums"> · nota {Math.round(audit.overall_score)}</span>}
              </h3>
              <Button size="sm" variant="ghost" onClick={() => void refreshAudit()} loading={loadingAudit} icon={<RefreshCw className="w-3.5 h-3.5" />}>
                Atualizar
              </Button>
            </div>
            {audit ? (
              <div className="max-h-44 overflow-y-auto pr-1">
                <IssueList issues={openIssues} okText="Nenhum problema encontrado. A IA ainda pode refinar detalhes." />
              </div>
            ) : (
              <p className="text-[13px] text-subtle">{loadingAudit ? 'Conferindo o mix…' : 'Conferência automática indisponível neste servidor.'}</p>
            )}
          </section>

          {/* Configuração */}
          <section className="space-y-4">
            {!isConfigured && (
              <p className="text-[13px] text-warn flex items-start gap-2">
                <KeyRound className="w-4 h-4 mt-0.5 shrink-0" aria-hidden />
                Falta a chave {envVar}. Defina no terminal antes de abrir o app ou cole abaixo.
              </p>
            )}

            <div>
              <FieldLabel htmlFor="review-model">Modelo</FieldLabel>
              <select id="review-model" value={modelId} onChange={(e) => setModelId(e.target.value)} className={inputClass}>
                {suggestedModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
                <option value="__custom__">Outro (Anthropic ou Google Gemini)…</option>
              </select>
              {modelId !== '__custom__' && selectedModel?.note && (
                <p className="mt-1.5 text-xs text-subtle">{selectedModel.note}</p>
              )}
              {modelId === '__custom__' && (
                <>
                  <input
                    type="text"
                    value={customModel}
                    onChange={(e) => setCustomModel(e.target.value)}
                    placeholder="ex.: anthropic/claude-sonnet-5.5 ou google/gemini-4-neon"
                    aria-label="Modelo personalizado"
                    className={`${inputClass} mt-2 font-mono-studio`}
                  />
                  {customModelInvalid && (
                    <p className="mt-1.5 text-xs text-warn">
                      Apenas modelos Anthropic (anthropic/…) ou Google Gemini (google/gemini-…) são permitidos.
                    </p>
                  )}
                </>
              )}
            </div>

            <div>
              <FieldLabel htmlFor="review-instructions">Pedido (opcional)</FieldLabel>
              <textarea
                id="review-instructions"
                rows={2}
                value={instructions}
                onChange={(e) => setInstructions(e.target.value)}
                placeholder="Ex.: transições mais longas e suaves, sem freio de vinil"
                className="w-full px-2.5 py-2 rounded-lg text-[13px] bg-well border border-line text-fg placeholder:text-subtle focus:outline-none focus:border-accent/60 resize-none"
              />
            </div>

            {(!llmHealth?.configured || showKeyInput) && (
              <div>
                <FieldLabel htmlFor="review-key">Chave {envVar} (só para esta revisão)</FieldLabel>
                <input
                  id="review-key"
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="vck_…"
                  className={`${inputClass} font-mono-studio`}
                />
              </div>
            )}

            <Disclosure title="Opções avançadas">
              <div className="space-y-4">
                <div className="divide-y divide-line">
                  <Switch checked={allowAudioAudit} onChange={setAllowAudioAudit} label="Conferir o áudio real" hint="Renderiza e mede volume, bumbo e graves de cada transição." />
                  <Switch checked={allowReorder} onChange={setAllowReorder} label="Pode mudar a ordem das músicas" />
                  <Switch checked={includeDiagImg} onChange={setIncludeDiagImg} label="Enviar imagem do espectro" hint="A IA também analisa o relatório visual." />
                </div>
                <div>
                  <FieldLabel value={maxTurns}>Máximo de rodadas</FieldLabel>
                  <input type="range" min={3} max={16} step={1} value={maxTurns} aria-label="Máximo de rodadas" onChange={(e) => setMaxTurns(parseInt(e.target.value, 10))} className="studio-slider w-full" />
                  <p className="mt-1.5 text-xs text-subtle">Mais rodadas permitem mais correções, com mais custo.</p>
                </div>
                {llmHealth?.configured && !showKeyInput && (
                  <Button size="sm" variant="ghost" onClick={() => setShowKeyInput(true)} icon={<KeyRound className="w-3.5 h-3.5" />}>
                    Usar outra chave nesta revisão
                  </Button>
                )}
              </div>
            </Disclosure>
          </section>

          {/* Última revisão */}
          {lastReview && verdict && (
            <section aria-labelledby="review-last" className="border-t border-line pt-5 space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 id="review-last" className="text-[13px] font-semibold text-fg">
                  Última revisão: <span className={verdict.className}>{verdict.label}</span>
                </h3>
                <span className="flex items-center gap-1.5 text-[13px] tabular-nums text-muted">
                  nota {Math.round(lastReview.score_before)}
                  <ArrowRight className="w-3.5 h-3.5" aria-label="para" />
                  <span className="text-fg font-medium">{Math.round(lastReview.score_after)}</span>
                </span>
              </div>
              <p className="text-[13px] text-muted leading-relaxed">{lastReview.summary}</p>

              {lastReview.changes.length > 0 && (
                <div>
                  <h4 className="text-xs font-medium text-muted mb-1.5">
                    {lastReview.changes.length} {lastReview.changes.length === 1 ? 'correção feita' : 'correções feitas'}
                  </h4>
                  <ol className="space-y-2 max-h-44 overflow-y-auto pr-1">
                    {lastReview.changes.map((ch) => (
                      <li key={ch.step} className="text-[13px]">
                        <span className="text-fg">{ch.summary}</span>
                        <span className="block text-xs text-subtle mt-0.5">{ch.reason}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              )}

              {lastReview.remaining_recommendations.length > 0 && (
                <div>
                  <h4 className="text-xs font-medium text-muted mb-1.5">Sugestões opcionais</h4>
                  <ul className="space-y-1 text-[13px] text-muted list-disc pl-5">
                    {lastReview.remaining_recommendations.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}

              {(lastReview.training_examples_saved ?? 0) > 0 && (
                <p className="text-xs text-muted">
                  {lastReview.training_examples_saved === 1
                    ? '1 transição aprovada foi guardada'
                    : `${lastReview.training_examples_saved} transições aprovadas foram guardadas`}{' '}
                  para treinar o modelo (aba Modelo de IA).
                </p>
              )}

              <p className="text-xs text-subtle tabular-nums">
                {lastReview.model_id} · {lastReview.turns_used} {lastReview.turns_used === 1 ? 'rodada' : 'rodadas'}
                {lastReview.usage?.total_tokens ? ` · ${lastReview.usage.total_tokens} tokens` : ''}
              </p>
            </section>
          )}
        </div>

        <div className="px-5 py-3.5 border-t border-line flex items-center justify-end gap-2">
          <Button variant="ghost" onClick={onClose}>
            Fechar
          </Button>
          <Button
            variant="primary"
            disabled={!isConfigured || customModelInvalid}
            loading={isBusy}
            onClick={() => {
              onRunReview({
                model_id: activeModel,
                api_key: apiKey.trim() || null,
                max_turns: maxTurns,
                ddsp_steps: 120,
                allow_reorder: allowReorder,
                allow_audio_audit: allowAudioAudit,
                include_diagnostic_image: includeDiagImg,
                user_instructions: instructions.trim() || null,
              });
              onClose();
            }}
            icon={<ShieldCheck className="w-4 h-4" />}
          >
            Revisar agora
          </Button>
        </div>
      </div>
    </div>
  );
}

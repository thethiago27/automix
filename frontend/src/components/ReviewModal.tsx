import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Copy,
  FileText,
  FolderOpen,
  KeyRound,
  RefreshCw,
  ShieldCheck,
  Trash2,
  X,
} from 'lucide-react';
import { api, getNativeBridge } from '../api/client';
import type {
  LlmReviewHealth,
  LlmTranscriptMessage,
  MixAuditData,
  PendingReviewData,
  ReviewReportData,
  SavedReviewDetail,
  SavedReviewSummary,
} from '../types/studio';
import { toPlainIssue } from '../utils/audit';
import { IssueList } from './TransitionDetail';
import { Button, Disclosure, FieldLabel, IconButton, Switch, inputClass } from './ui';

interface ReviewModalProps {
  open: boolean;
  isBusy: boolean;
  llmHealth: LlmReviewHealth | undefined;
  lastReview: ReviewReportData | null;
  pendingReview?: PendingReviewData | null;
  onLlmHealthChange?: (next: LlmReviewHealth) => void;
  onApplyPending?: (overwrite: boolean) => Promise<void>;
  onDiscardPending?: () => Promise<void>;
  onClose: () => void;
  onRunReview: (opts: {
    model_id: string | null;
    api_key: string | null;
    save_api_key: boolean;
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

function formatDateTime(ts: number | undefined): string {
  if (!ts) return '—';
  try {
    return new Date(ts * 1000).toLocaleString('pt-BR', {
      dateStyle: 'short',
      timeStyle: 'short',
    });
  } catch {
    return '—';
  }
}

function formatJsonBlock(value: unknown): string {
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function formatDetailAsText(detail: SavedReviewDetail): string {
  const lines: string[] = [
    `Revisão ${detail.review_id} · ${formatDateTime(detail.created_at)}`,
    `Modelo: ${detail.model_id} | Veredito: ${detail.verdict} | Nota: ${detail.score_before.toFixed(1)} -> ${detail.score_after.toFixed(1)}`,
    `Turnos: ${detail.turns_used} | Duração: ${detail.duration_seconds.toFixed(2)}s`,
  ];
  if (detail.user_instructions) lines.push(`Pedido: ${detail.user_instructions}`);
  lines.push('', 'Resumo:', detail.summary || '(sem resumo)');
  if (detail.changes.length > 0) {
    lines.push('', 'Correções aplicadas:');
    for (const ch of detail.changes) {
      lines.push(`${ch.step}. [${ch.target}] ${ch.summary} — ${ch.reason}`);
    }
  }
  if (detail.transcript.length > 0) {
    lines.push('', 'Transcrição completa do LLM:');
    for (const msg of detail.transcript) {
      lines.push(`\n[${msg.index}] ${msg.role} (fase=${msg.phase}, turno=${msg.turn})`);
      for (const part of msg.parts) {
        if (part.kind === 'reasoning') lines.push(`[Raciocínio]\n${part.text}`);
        else if (part.kind === 'text') lines.push(`[Texto]\n${part.text}`);
        else if (part.kind === 'tool_call' || part.kind === 'builtin_tool_call') {
          lines.push(`[Tool Call: ${part.tool_name}]\n${formatJsonBlock(part.tool_args)}`);
        } else if (part.kind === 'tool_result' || part.kind === 'builtin_tool_return') {
          lines.push(`[Tool Result: ${part.tool_name}${part.is_error ? ' ERRO' : ''}]\n${formatJsonBlock(part.result)}`);
        } else if (part.kind === 'file') {
          lines.push(`[Arquivo: ${part.filename ?? 'anexo'} (${part.media_type}, ${part.size_bytes} bytes)]`);
        }
      }
    }
  }
  return lines.join('\n');
}

const VERDICT_LABEL: Record<ReviewReportData['verdict'], { label: string; className: string }> = {
  impeccable: { label: 'Impecável', className: 'text-ok' },
  improved: { label: 'Melhorado', className: 'text-accent' },
  approved: { label: 'Aprovado', className: 'text-ok' },
  needs_attention: { label: 'Precisa de atenção', className: 'text-warn' },
};

const ROLE_LABEL: Record<LlmTranscriptMessage['role'], string> = {
  system: 'Sistema',
  user: 'Prompt',
  assistant: 'LLM',
  tool: 'Ferramentas',
  internal: 'Interno',
};

export function ReviewModal({
  open,
  isBusy,
  llmHealth,
  lastReview,
  pendingReview,
  onLlmHealthChange,
  onApplyPending,
  onDiscardPending,
  onClose,
  onRunReview,
}: ReviewModalProps) {
  const [modalTab, setModalTab] = useState<'review' | 'outputs'>('review');
  const [pendingAction, setPendingAction] = useState<'apply' | 'discard' | null>(null);
  const defaultModel = llmHealth?.default_model ?? DEFAULT_REVIEW_MODEL_ID;
  const [modelId, setModelId] = useState(defaultModel);
  const [customModel, setCustomModel] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [saveKey, setSaveKey] = useState(true);
  const [savingKey, setSavingKey] = useState(false);
  const [removingKey, setRemovingKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [instructions, setInstructions] = useState('');
  const [allowReorder, setAllowReorder] = useState(true);
  const [allowAudioAudit, setAllowAudioAudit] = useState(true);
  const [includeDiagImg, setIncludeDiagImg] = useState(false);
  const [maxTurns, setMaxTurns] = useState(10);

  const [audit, setAudit] = useState<MixAuditData | null>(null);
  const [loadingAudit, setLoadingAudit] = useState(false);

  const [savedReviews, setSavedReviews] = useState<SavedReviewSummary[]>([]);
  const [reviewsDir, setReviewsDir] = useState<string | null>(null);
  const [loadingList, setLoadingList] = useState(false);
  const [selectedReviewId, setSelectedReviewId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<SavedReviewDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [copiedMode, setCopiedMode] = useState<'text' | 'json' | null>(null);

  const bridge = getNativeBridge();

  const refreshAudit = useCallback(async () => {
    setLoadingAudit(true);
    try {
      setAudit(await api.auditPlan());
    } catch {
      setAudit(null);
    } finally {
      setLoadingAudit(false);
    }
  }, []);

  const loadReviewDetail = useCallback(async (reviewId: string) => {
    setSelectedReviewId(reviewId);
    setLoadingDetail(true);
    try {
      setSelectedDetail(await api.getReview(reviewId));
    } catch {
      setSelectedDetail(null);
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  const refreshSavedReviews = useCallback(
    async (preferId?: string | null) => {
      setLoadingList(true);
      try {
        const res = await api.listReviews();
        setSavedReviews(res.reviews);
        setReviewsDir(res.reviews_dir);
        const targetId =
          (preferId && res.reviews.some((r) => r.review_id === preferId) && preferId) ||
          (selectedReviewId && res.reviews.some((r) => r.review_id === selectedReviewId) && selectedReviewId) ||
          res.reviews[0]?.review_id ||
          null;
        if (targetId) {
          void loadReviewDetail(targetId);
        } else {
          setSelectedReviewId(null);
          setSelectedDetail(null);
        }
      } catch {
        setSavedReviews([]);
      } finally {
        setLoadingList(false);
      }
    },
    [loadReviewDetail, selectedReviewId]
  );

  useEffect(() => {
    if (open) {
      setModelId(llmHealth?.default_model ?? DEFAULT_REVIEW_MODEL_ID);
      void refreshAudit();
      void refreshSavedReviews(lastReview?.review_id);
    }
  }, [open, llmHealth?.default_model, lastReview?.review_id, refreshAudit, refreshSavedReviews]);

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

  const handleSaveKey = async () => {
    const trimmed = apiKey.trim();
    if (!trimmed) return;
    setSavingKey(true);
    setKeyError(null);
    try {
      const res = await api.saveAiGatewayKey(trimmed);
      onLlmHealthChange?.(res.llm_review);
      setApiKey('');
      setShowKeyInput(false);
    } catch (err) {
      setKeyError(err instanceof Error ? err.message : 'Não foi possível salvar a chave.');
    } finally {
      setSavingKey(false);
    }
  };

  const handleDeleteSavedKey = async () => {
    setRemovingKey(true);
    setKeyError(null);
    try {
      const res = await api.deleteAiGatewayKey();
      onLlmHealthChange?.(res.llm_review);
      setShowKeyInput(false);
    } catch (err) {
      setKeyError(err instanceof Error ? err.message : 'Não foi possível remover a chave salva.');
    } finally {
      setRemovingKey(false);
    }
  };

  const handleCopy = async (mode: 'text' | 'json') => {
    if (!selectedDetail || !navigator.clipboard?.writeText) return;
    const payload = mode === 'text' ? formatDetailAsText(selectedDetail) : JSON.stringify(selectedDetail, null, 2);
    try {
      await navigator.clipboard.writeText(payload);
      setCopiedMode(mode);
      window.setTimeout(() => setCopiedMode((cur) => (cur === mode ? null : cur)), 1800);
    } catch {
      // ignora erro de permissão de área de transferência
    }
  };

  const handleDeleteArchive = async (reviewId: string) => {
    setDeletingId(reviewId);
    try {
      await api.deleteReview(reviewId);
      const nextList = savedReviews.filter((r) => r.review_id !== reviewId);
      setSavedReviews(nextList);
      if (selectedReviewId === reviewId) {
        const nextId = nextList[0]?.review_id ?? null;
        if (nextId) void loadReviewDetail(nextId);
        else {
          setSelectedReviewId(null);
          setSelectedDetail(null);
        }
      }
    } finally {
      setDeletingId(null);
    }
  };

  const openSavedOutput = (reviewId?: string) => {
    setModalTab('outputs');
    if (reviewId) {
      void loadReviewDetail(reviewId);
    } else if (savedReviews.length === 0) {
      void refreshSavedReviews();
    }
  };

  const promptMessages = selectedDetail
    ? selectedDetail.transcript.filter((m) => m.role === 'system' || m.role === 'user')
    : [];
  const executionMessages = selectedDetail
    ? selectedDetail.transcript.filter((m) => m.role !== 'system' && m.role !== 'user')
    : [];

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="review-title"
        onClick={(e) => e.stopPropagation()}
        className="animate-fade-in w-full max-w-[780px] max-h-[90vh] flex flex-col rounded-xl bg-panel border border-line-strong shadow-[0_24px_64px_-12px_rgba(0,0,0,0.8)]"
      >
        <div className="px-5 pt-4 pb-3 border-b border-line bg-panel/80 space-y-3">
          <div className="flex items-start justify-between gap-3">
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

          <div role="tablist" aria-label="Seções da revisão com IA" className="flex items-center gap-1.5">
            <button
              type="button"
              role="tab"
              aria-selected={modalTab === 'review'}
              onClick={() => setModalTab('review')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                modalTab === 'review'
                  ? 'bg-raised text-fg border border-line-strong'
                  : 'text-muted hover:text-fg hover:bg-well/60 border border-transparent'
              }`}
            >
              Revisar
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={modalTab === 'outputs'}
              onClick={() => openSavedOutput()}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                modalTab === 'outputs'
                  ? 'bg-raised text-fg border border-line-strong'
                  : 'text-muted hover:text-fg hover:bg-well/60 border border-transparent'
              }`}
            >
              <FileText className="w-3.5 h-3.5" aria-hidden />
              <span>Outputs salvos</span>
              {savedReviews.length > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-well border border-line text-[10px] font-mono-studio text-accent">
                  {savedReviews.length}
                </span>
              )}
            </button>
          </div>
        </div>

        {modalTab === 'review' ? (
          <>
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
                    {pendingReview.review.review_id && (
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => openSavedOutput(pendingReview.review.review_id)}
                        icon={<FileText className="w-3.5 h-3.5" />}
                      >
                        Ver output completo
                      </Button>
                    )}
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
                {llmHealth?.configured ? (
                  <div className="rounded-lg border border-line bg-well/60 px-3 py-2.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs text-muted min-w-0">
                      <KeyRound className="w-3.5 h-3.5 text-ok shrink-0" aria-hidden />
                      <span className="truncate">
                        {llmHealth.key_source === 'saved'
                          ? `Chave salva no aplicativo${llmHealth.key_hint ? ` · ${llmHealth.key_hint}` : ''}`
                          : llmHealth.key_source === 'env'
                            ? `Variável ${envVar}${llmHealth.key_hint ? ` · ${llmHealth.key_hint}` : ''}`
                            : `AI Gateway autenticado (${llmHealth.key_source ?? 'ativo'})`}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => {
                          setShowKeyInput((v) => !v);
                          setKeyError(null);
                        }}
                      >
                        {showKeyInput ? 'Cancelar' : 'Trocar chave'}
                      </Button>
                      {llmHealth.has_saved_key && (
                        <Button
                          size="sm"
                          variant="danger"
                          loading={removingKey}
                          onClick={() => void handleDeleteSavedKey()}
                        >
                          Remover chave salva
                        </Button>
                      )}
                    </div>
                  </div>
                ) : (
                  <p className="text-[13px] text-warn flex items-start gap-2">
                    <KeyRound className="w-4 h-4 mt-0.5 shrink-0" aria-hidden />
                    Falta a chave {envVar}. Cole abaixo e salve no aplicativo ou defina no terminal.
                  </p>
                )}

                {(!llmHealth?.configured || showKeyInput) && (
                  <div className="rounded-lg border border-line bg-well/40 p-3 space-y-2">
                    <FieldLabel htmlFor="review-key">Chave {envVar}</FieldLabel>
                    <div className="flex items-center gap-2">
                      <input
                        id="review-key"
                        type="password"
                        value={apiKey}
                        onChange={(e) => {
                          setApiKey(e.target.value);
                          if (keyError) setKeyError(null);
                        }}
                        placeholder="vck_…"
                        className={`${inputClass} flex-1 font-mono-studio`}
                      />
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={!apiKey.trim()}
                        loading={savingKey}
                        onClick={() => void handleSaveKey()}
                      >
                        Salvar chave
                      </Button>
                    </div>
                    <label className="inline-flex items-center gap-2 text-xs text-muted cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={saveKey}
                        onChange={(e) => setSaveKey(e.target.checked)}
                        className="rounded border-line bg-well accent-accent"
                      />
                      <span>Salvar chave no aplicativo para próximas sessões</span>
                    </label>
                    {keyError && <p className="text-xs text-bad">{keyError}</p>}
                  </div>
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

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs text-subtle tabular-nums">
                      {lastReview.model_id} · {lastReview.turns_used} {lastReview.turns_used === 1 ? 'rodada' : 'rodadas'}
                      {lastReview.usage?.total_tokens ? ` · ${lastReview.usage.total_tokens} tokens` : ''}
                    </p>
                    {lastReview.review_id && (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => openSavedOutput(lastReview.review_id)}
                        icon={<FileText className="w-3.5 h-3.5" />}
                      >
                        Ver output completo do LLM
                      </Button>
                    )}
                  </div>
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
                  const trimmedKey = apiKey.trim();
                  onRunReview({
                    model_id: activeModel,
                    api_key: trimmedKey || null,
                    save_api_key: Boolean(trimmedKey) && saveKey,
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
          </>
        ) : (
          <>
            <div className="flex-1 min-h-0 flex flex-col md:flex-row overflow-hidden">
              {/* Lista lateral de outputs salvos */}
              <div className="md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-line flex flex-col max-h-48 md:max-h-none">
                <div className="px-3.5 py-2.5 border-b border-line flex items-center justify-between gap-2 bg-well/30">
                  <span className="text-[11px] font-mono-studio uppercase tracking-wider text-muted">
                    Histórico ({savedReviews.length})
                  </span>
                  <IconButton
                    label="Atualizar outputs salvos"
                    onClick={() => void refreshSavedReviews()}
                    className="w-6 h-6"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />
                  </IconButton>
                </div>
                <div className="overflow-y-auto flex-1 p-2 space-y-1">
                  {savedReviews.length === 0 ? (
                    <p className="px-2 py-4 text-xs text-subtle text-center">
                      {loadingList ? 'Carregando outputs…' : 'Nenhuma revisão salva neste projeto ainda.'}
                    </p>
                  ) : (
                    savedReviews.map((item) => {
                      const active = item.review_id === selectedReviewId;
                      const itemVerdict = VERDICT_LABEL[item.verdict];
                      return (
                        <button
                          key={item.review_id}
                          type="button"
                          onClick={() => void loadReviewDetail(item.review_id)}
                          className={`w-full text-left px-2.5 py-2 rounded-lg border transition-colors cursor-pointer ${
                            active
                              ? 'bg-raised border-accent/50'
                              : 'bg-transparent border-transparent hover:bg-well/60 hover:border-line'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1.5">
                            <span className={`text-[11px] font-medium ${itemVerdict.className}`}>
                              {itemVerdict.label}
                            </span>
                            <span className="text-[11px] font-mono-studio tabular-nums text-fg">
                              {Math.round(item.score_before)}→{Math.round(item.score_after)}
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] font-mono-studio text-muted truncate">{item.model_id}</p>
                          <div className="mt-1 flex items-center justify-between gap-1 text-[10px] text-subtle">
                            <span>{formatDateTime(item.created_at)}</span>
                            <span>
                              {item.changes_count} {item.changes_count === 1 ? 'ajuste' : 'ajustes'}
                            </span>
                          </div>
                          {item.conflict && (
                            <span className="mt-1 inline-block text-[10px] px-1.5 py-0.5 rounded bg-warn/15 text-warn">
                              Pendente (conflito)
                            </span>
                          )}
                        </button>
                      );
                    })
                  )}
                </div>
              </div>

              {/* Detalhe completo e transcrição */}
              <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4">
                {loadingDetail ? (
                  <p className="text-xs text-muted">Carregando transcrição completa…</p>
                ) : !selectedDetail ? (
                  <div className="py-10 text-center space-y-1.5">
                    <p className="text-[13px] text-muted">Selecione uma revisão para inspecionar o output completo do LLM.</p>
                    {reviewsDir && (
                      <p className="text-[11px] font-mono-studio text-subtle break-all">Pasta: {reviewsDir}</p>
                    )}
                  </div>
                ) : (
                  <>
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`text-xs font-semibold ${VERDICT_LABEL[selectedDetail.verdict].className}`}>
                            {VERDICT_LABEL[selectedDetail.verdict].label}
                          </span>
                          <span className="text-xs font-mono-studio text-fg tabular-nums">
                            nota {selectedDetail.score_before.toFixed(1)} → {selectedDetail.score_after.toFixed(1)}
                          </span>
                          {selectedDetail.conflict && (
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-warn/15 text-warn">
                              Guardada por conflito
                            </span>
                          )}
                        </div>
                        <p className="text-xs font-mono-studio text-muted">
                          {selectedDetail.model_id} · {formatDateTime(selectedDetail.created_at)} ·{' '}
                          {selectedDetail.turns_used} {selectedDetail.turns_used === 1 ? 'turno' : 'turnos'} ·{' '}
                          {selectedDetail.duration_seconds.toFixed(2)}s
                        </p>
                        {selectedDetail.usage?.total_tokens ? (
                          <p className="text-[11px] font-mono-studio text-subtle tabular-nums">
                            Tokens: {selectedDetail.usage.input_tokens ?? 0} in / {selectedDetail.usage.output_tokens ?? 0} out
                            {' '}({selectedDetail.usage.total_tokens} total
                            {selectedDetail.usage.reasoning_tokens ? `, ${selectedDetail.usage.reasoning_tokens} reasoning` : ''}
                            {selectedDetail.usage.cache_read_tokens ? `, ${selectedDetail.usage.cache_read_tokens} cache` : ''})
                          </p>
                        ) : null}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => void handleCopy('text')}
                          icon={copiedMode === 'text' ? <Check className="w-3.5 h-3.5 text-ok" /> : <Copy className="w-3.5 h-3.5" />}
                        >
                          {copiedMode === 'text' ? 'Copiado!' : 'Copiar texto'}
                        </Button>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => void handleCopy('json')}
                          icon={copiedMode === 'json' ? <Check className="w-3.5 h-3.5 text-ok" /> : <Copy className="w-3.5 h-3.5" />}
                        >
                          {copiedMode === 'json' ? 'Copiado!' : 'Copiar JSON'}
                        </Button>
                        {bridge && selectedDetail.saved_log_path && (
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => void bridge.reveal_in_finder(selectedDetail.saved_log_path!)}
                            icon={<FolderOpen className="w-3.5 h-3.5" />}
                          >
                            Finder
                          </Button>
                        )}
                        <Button
                          size="sm"
                          variant="danger"
                          loading={deletingId === selectedDetail.review_id}
                          onClick={() => void handleDeleteArchive(selectedDetail.review_id)}
                          icon={<Trash2 className="w-3.5 h-3.5" />}
                        >
                          Excluir
                        </Button>
                      </div>
                    </div>

                    {selectedDetail.user_instructions && (
                      <div className="rounded-lg border border-line bg-well/50 px-3 py-2 text-xs">
                        <span className="text-subtle">Pedido do usuário: </span>
                        <span className="text-fg">{selectedDetail.user_instructions}</span>
                      </div>
                    )}

                    <div className="space-y-1.5">
                      <h4 className="text-xs font-medium text-muted">Resumo</h4>
                      <p className="text-[13px] text-fg leading-relaxed whitespace-pre-wrap">{selectedDetail.summary}</p>
                    </div>

                    {selectedDetail.highlights.length > 0 && (
                      <div className="space-y-1">
                        <h4 className="text-xs font-medium text-muted">Destaques</h4>
                        <ul className="list-disc pl-5 space-y-0.5 text-xs text-muted">
                          {selectedDetail.highlights.map((h, i) => (
                            <li key={i}>{h}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {selectedDetail.changes.length > 0 && (
                      <div className="space-y-1.5">
                        <h4 className="text-xs font-medium text-muted">
                          Correções aplicadas ({selectedDetail.changes.length})
                        </h4>
                        <ol className="space-y-1.5 text-xs">
                          {selectedDetail.changes.map((ch) => (
                            <li key={ch.step} className="rounded-lg border border-line bg-well/40 px-3 py-2">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-fg font-medium">{ch.summary}</span>
                                <span className="font-mono-studio text-subtle tabular-nums shrink-0">
                                  {ch.score_before.toFixed(1)}→{ch.score_after.toFixed(1)}
                                </span>
                              </div>
                              <p className="text-subtle mt-0.5">{ch.reason}</p>
                            </li>
                          ))}
                        </ol>
                      </div>
                    )}

                    {/* Transcrição completa */}
                    <div className="space-y-2.5 pt-2 border-t border-line">
                      <h4 className="text-xs font-medium text-muted">Transcrição completa do LLM</h4>

                      {promptMessages.length > 0 && (
                        <Disclosure title={`Prompt inicial enviado ao LLM (${promptMessages.length} msg)`}>
                          <div className="space-y-2">
                            {promptMessages.map((msg) => (
                              <div key={msg.index} className="rounded-lg border border-line bg-well/40 p-2.5 space-y-1.5">
                                <span className="text-[10px] font-mono-studio uppercase tracking-wider text-subtle">
                                  {ROLE_LABEL[msg.role]} · #{msg.index}
                                </span>
                                {msg.parts.map((part, pIdx) =>
                                  part.kind === 'text' ? (
                                    <pre key={pIdx} className="text-[11px] font-mono-studio text-muted whitespace-pre-wrap break-words max-h-56 overflow-y-auto">
                                      {part.text}
                                    </pre>
                                  ) : part.kind === 'file' ? (
                                    <p key={pIdx} className="text-[11px] text-accent font-mono-studio">
                                      Anexo: {part.filename ?? 'arquivo'} ({part.media_type}, {part.size_bytes} bytes)
                                    </p>
                                  ) : null
                                )}
                              </div>
                            ))}
                          </div>
                        </Disclosure>
                      )}

                      {executionMessages.length === 0 ? (
                        <p className="text-xs text-subtle">Nenhuma resposta registrada nesta execução.</p>
                      ) : (
                        <div className="space-y-2.5">
                          {executionMessages.map((msg) => (
                            <div
                              key={msg.index}
                              className={`rounded-lg border p-3 space-y-2 ${
                                msg.role === 'assistant'
                                  ? 'border-line-strong bg-well/65'
                                  : 'border-line bg-well/30'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2 text-[10px] font-mono-studio text-subtle">
                                <span>
                                  {ROLE_LABEL[msg.role]} · turno {msg.turn} · fase {msg.phase}
                                </span>
                                {msg.usage?.total_tokens ? (
                                  <span className="tabular-nums">
                                    {msg.usage.input_tokens ?? 0} in / {msg.usage.output_tokens ?? 0} out
                                  </span>
                                ) : null}
                              </div>

                              {msg.parts.map((part, pIdx) => {
                                if (part.kind === 'reasoning') {
                                  return (
                                    <div key={pIdx} className="rounded-md border border-fx/25 bg-fx/5 p-2.5 space-y-1">
                                      <span className="block text-[10px] font-mono-studio uppercase tracking-wider text-fx">
                                        Raciocínio (Thinking)
                                      </span>
                                      <pre className="text-xs text-muted whitespace-pre-wrap break-words font-sans leading-relaxed">
                                        {part.text}
                                      </pre>
                                    </div>
                                  );
                                }
                                if (part.kind === 'text') {
                                  return (
                                    <div key={pIdx} className="space-y-1">
                                      <span className="block text-[10px] font-mono-studio uppercase tracking-wider text-subtle">
                                        Texto emitido
                                      </span>
                                      <p className="text-[13px] text-fg whitespace-pre-wrap break-words leading-relaxed">
                                        {part.text}
                                      </p>
                                    </div>
                                  );
                                }
                                if (part.kind === 'tool_call' || part.kind === 'builtin_tool_call') {
                                  return (
                                    <div key={pIdx} className="rounded-md border border-line bg-base/60 p-2.5 space-y-1">
                                      <span className="block text-[11px] font-mono-studio text-accent">
                                        → {part.tool_name}
                                      </span>
                                      <pre className="text-[11px] font-mono-studio text-muted whitespace-pre-wrap break-words max-h-48 overflow-y-auto">
                                        {formatJsonBlock(part.tool_args)}
                                      </pre>
                                    </div>
                                  );
                                }
                                if (part.kind === 'tool_result' || part.kind === 'builtin_tool_return') {
                                  return (
                                    <details key={pIdx} className="rounded-md border border-line bg-base/40 px-2.5 py-1.5">
                                      <summary className="cursor-pointer text-[11px] font-mono-studio text-muted flex items-center gap-2">
                                        <span>
                                          ← Resultado de {part.tool_name}
                                          {part.is_error ? ' (ERRO)' : ''}
                                        </span>
                                      </summary>
                                      <pre className="mt-1.5 text-[11px] font-mono-studio text-subtle whitespace-pre-wrap break-words max-h-60 overflow-y-auto">
                                        {formatJsonBlock(part.result)}
                                      </pre>
                                    </details>
                                  );
                                }
                                if (part.kind === 'file') {
                                  return (
                                    <p key={pIdx} className="text-[11px] font-mono-studio text-subtle">
                                      Anexo: {part.filename ?? 'arquivo'} ({part.media_type}, {part.size_bytes} bytes)
                                    </p>
                                  );
                                }
                                return null;
                              })}
                            </div>
                          ))}
                        </div>
                      )}

                      {selectedDetail.progress_logs.length > 0 && (
                        <Disclosure title={`Logs de execução (${selectedDetail.progress_logs.length})`}>
                          <pre className="text-[11px] font-mono-studio text-subtle whitespace-pre-wrap break-words bg-well/40 border border-line rounded-lg p-2.5 max-h-44 overflow-y-auto">
                            {selectedDetail.progress_logs.join('\n')}
                          </pre>
                        </Disclosure>
                      )}

                      {(selectedDetail.saved_log_path || selectedDetail.saved_markdown_path) && (
                        <div className="text-[11px] font-mono-studio text-subtle space-y-0.5 pt-1">
                          {selectedDetail.saved_log_path && <p className="break-all">JSON: {selectedDetail.saved_log_path}</p>}
                          {selectedDetail.saved_markdown_path && <p className="break-all">Markdown: {selectedDetail.saved_markdown_path}</p>}
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>

            <div className="px-5 py-3.5 border-t border-line flex items-center justify-end gap-2">
              <Button variant="ghost" onClick={onClose}>
                Fechar
              </Button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

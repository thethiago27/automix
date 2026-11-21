import { useEffect, useState } from 'react';
import { Check, Code2, Copy, FolderOpen, Save } from 'lucide-react';
import type { MixPlanData } from '../types/studio';
import { Button, EmptyState } from './ui';

interface YamlEditorViewProps {
  plan: MixPlanData | null;
  onApplyYaml: (yamlText: string) => Promise<void>;
  onSaveYaml: () => Promise<void>;
  onLoadYaml: () => void;
}

export function YamlEditorView({ plan, onApplyYaml, onSaveYaml, onLoadYaml }: YamlEditorViewProps) {
  const [text, setText] = useState(plan?.yaml ?? '');
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setText(plan?.yaml ?? '');
    setDirty(false);
  }, [plan?.yaml]);

  const handleApply = async () => {
    setSaving(true);
    try {
      await onApplyYaml(text);
      setDirty(false);
    } finally {
      setSaving(false);
    }
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  if (!plan && !text) {
    return (
      <EmptyState
        icon={<Code2 className="w-6 h-6" />}
        title="Nenhum mix aberto"
        actions={
          <Button variant="secondary" size="lg" onClick={onLoadYaml} icon={<FolderOpen className="w-4 h-4" />}>
            Abrir mix.yaml…
          </Button>
        }
      >
        O mix.yaml é o roteiro do mix em texto: ordem, pontos de entrada e saída, transições e efeitos. Crie um mix ou abra
        um arquivo existente.
      </EmptyState>
    );
  }

  return (
    <div className="h-full flex flex-col p-6 gap-4 max-w-[1200px] mx-auto">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-accent">
            Set Blueprint
          </span>
          <h1 className="text-xl font-semibold text-fg tracking-[-0.02em] mt-0.5">mix.yaml</h1>
          <p className="text-[13px] text-muted mt-0.5 truncate">
            {plan?.plan_path ? (
              <span className="selectable font-mono-studio text-xs">{plan.plan_path}</span>
            ) : (
              'O roteiro do mix em texto. Edite e aplique para atualizar o mix.'
            )}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="ghost" onClick={onLoadYaml} icon={<FolderOpen className="w-4 h-4" />}>
            Abrir…
          </Button>
          <Button variant="ghost" onClick={() => void handleCopy()} disabled={!text} icon={copied ? <Check className="w-4 h-4 text-ok" /> : <Copy className="w-4 h-4" />}>
            {copied ? 'Copiado' : 'Copiar'}
          </Button>
          <Button variant="secondary" onClick={() => void onSaveYaml()} disabled={!plan} icon={<Save className="w-4 h-4" />}>
            Salvar como…
          </Button>
          <Button variant="primary" onClick={() => void handleApply()} disabled={!dirty} loading={saving}>
            {saving ? 'Validando…' : 'Aplicar alterações'}
          </Button>
        </div>
      </div>

      <div className="flex-1 min-h-0 studio-panel rounded-xl overflow-hidden flex flex-col">
        <textarea
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setDirty(true);
          }}
          spellCheck={false}
          aria-label="Conteúdo do mix.yaml"
          className="flex-1 w-full h-full p-4 bg-well text-fg/90 font-mono-studio text-xs leading-relaxed resize-none focus:outline-none"
        />
        {dirty && (
          <p className="shrink-0 px-4 py-2 border-t border-line text-xs text-warn">
            Alterações não aplicadas. Clique em “Aplicar alterações” para atualizar o mix.
          </p>
        )}
      </div>
    </div>
  );
}

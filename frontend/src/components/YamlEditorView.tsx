import { useEffect, useState } from 'react';
import { Check, Code2, Copy, FolderOpen, Save, Sparkles } from 'lucide-react';
import type { MixPlanData } from '../types/studio';

interface YamlEditorViewProps {
  plan: MixPlanData | null;
  onApplyYaml: (yamlText: string) => Promise<void>;
  onSaveYaml: () => Promise<void>;
  onLoadYaml: () => void;
}

export function YamlEditorView({
  plan,
  onApplyYaml,
  onSaveYaml,
  onLoadYaml,
}: YamlEditorViewProps) {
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

  return (
    <div className="h-full flex flex-col p-5 gap-3 max-w-[1280px] mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Code2 className="w-4 h-4 text-cyan-300" />
          <div>
            <h3 className="text-sm font-semibold text-white">Roteiro Declarativo (mix.yaml)</h3>
            <p className="text-[11px] font-mono-studio text-slate-400">
              {plan?.plan_path ?? 'Edição bidirecional sincronizada com Timeline e Transições DDSP'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={onLoadYaml}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] cursor-pointer"
          >
            <FolderOpen className="w-3.5 h-3.5 text-slate-400" /> Abrir YAML
          </button>
          <button
            onClick={() => void handleCopy()}
            disabled={!text}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] disabled:opacity-40 cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5 text-slate-400" />}
            {copied ? 'Copiado' : 'Copiar'}
          </button>
          <button
            onClick={() => void onSaveYaml()}
            disabled={!plan}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-cyan-200 bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 disabled:opacity-40 cursor-pointer"
          >
            <Save className="w-3.5 h-3.5" /> Salvar Como...
          </button>
          <button
            onClick={() => void handleApply()}
            disabled={!dirty || saving}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold text-[#051018] bg-gradient-to-r from-cyan-300 to-emerald-300 hover:brightness-110 disabled:opacity-35 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {saving ? 'Validando...' : 'Validar & Aplicar'}
          </button>
        </div>
      </div>

      <div className="flex-1 studio-panel rounded-2xl overflow-hidden flex flex-col">
        {plan || text ? (
          <textarea
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setDirty(true);
            }}
            spellCheck={false}
            className="flex-1 w-full h-full p-4 bg-[#070a12] text-cyan-100/90 font-mono-studio text-xs leading-relaxed resize-none focus:outline-none"
          />
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center text-center p-8 text-slate-400 text-xs">
            Gere um AutoMix ou carregue um arquivo <code className="text-cyan-300">mix.yaml</code> para inspecionar e editar o roteiro completo.
          </div>
        )}
      </div>
    </div>
  );
}

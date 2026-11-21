import { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Brain,
  Check,
  ChevronDown,
  Code2,
  Compass,
  FolderOpen,
  Save,
  Wand2,
  Wrench,
} from 'lucide-react';
import type { StudioStep, StudioTab, StudioTool } from '../types/studio';

interface TopBarProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  trackCount: number;
  transitionCount: number;
  hasPlan: boolean;
  hasRender: boolean;
  onLoadYaml: () => void;
  onSaveYaml: () => void;
}

const STEPS: { id: StudioStep; label: string }[] = [
  { id: 'library', label: 'Músicas' },
  { id: 'mix', label: 'Mix' },
  { id: 'export', label: 'Exportar' },
];

const TOOLS: { id: StudioTool; label: string; hint: string; icon: typeof Compass }[] = [
  { id: 'camelot', label: 'Harmonia', hint: 'Roda de Camelot e músicas compatíveis', icon: Compass },
  { id: 'fxlab', label: 'Efeitos', hint: 'Aplicar efeitos no ritmo de uma música', icon: Wand2 },
  { id: 'trainer', label: 'Modelo de IA', hint: 'Treinar o modelo com as suas músicas', icon: Brain },
  { id: 'yaml', label: 'Editar mix.yaml', hint: 'O roteiro do mix em texto', icon: Code2 },
];

export function TopBar({
  activeTab,
  onSelectTab,
  trackCount,
  transitionCount,
  hasPlan,
  hasRender,
  onLoadYaml,
  onSaveYaml,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const stepDone: Record<StudioStep, boolean> = {
    library: trackCount >= 2,
    mix: hasPlan,
    export: hasRender,
  };
  const stepMeta: Record<StudioStep, string | null> = {
    library: trackCount > 0 ? String(trackCount) : null,
    mix: transitionCount > 0 ? `${transitionCount} transições` : null,
    export: null,
  };

  const activeTool = TOOLS.find((t) => t.id === activeTab) ?? null;

  const pickTool = (id: StudioTool) => {
    setMenuOpen(false);
    onSelectTab(id);
  };

  return (
    <header className="h-14 shrink-0 px-4 grid grid-cols-[1fr_auto_1fr] items-center gap-4 border-b border-line bg-panel z-30">
      {/* Marca */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="w-8 h-8 rounded-lg bg-accent-soft flex items-center justify-center">
          <AudioWaveform className="w-[18px] h-[18px] text-accent" aria-hidden />
        </div>
        <span className="text-[15px] font-semibold tracking-[-0.01em] text-fg">
          AutoMix <span className="font-normal text-muted">Studio</span>
        </span>
      </div>

      {/* Fluxo principal */}
      <nav aria-label="Etapas" className="flex items-center">
        {STEPS.map((step, i) => {
          const active = activeTab === step.id;
          const done = stepDone[step.id];
          return (
            <div key={step.id} className="flex items-center">
              {i > 0 && <span aria-hidden className="w-6 h-px bg-line-strong mx-1" />}
              <button
                type="button"
                onClick={() => onSelectTab(step.id)}
                aria-current={active ? 'step' : undefined}
                className={`flex items-center gap-2 h-9 pl-1.5 pr-3 rounded-lg transition-colors duration-150 cursor-pointer ${
                  active ? 'bg-raised text-fg' : 'text-muted hover:text-fg hover:bg-raised/60'
                }`}
              >
                <span
                  className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-semibold tabular-nums ${
                    active
                      ? 'bg-accent text-accent-fg'
                      : done
                        ? 'bg-accent-soft text-accent'
                        : 'border border-line-strong text-muted'
                  }`}
                >
                  {done && !active ? <Check className="w-3.5 h-3.5" strokeWidth={3} aria-label="concluída" /> : i + 1}
                </span>
                <span className="text-[13px] font-medium">{step.label}</span>
                {stepMeta[step.id] && (
                  <span className="text-xs text-subtle tabular-nums">{stepMeta[step.id]}</span>
                )}
              </button>
            </div>
          );
        })}
      </nav>

      {/* Ferramentas */}
      <div className="flex justify-end">
        <div ref={menuRef} className="relative">
          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            className={`flex items-center gap-2 h-8 px-3 rounded-lg text-[13px] font-medium border transition-colors duration-150 cursor-pointer ${
              activeTool
                ? 'bg-raised text-fg border-line-strong'
                : 'text-muted border-line hover:text-fg hover:bg-raised'
            }`}
          >
            {activeTool ? <activeTool.icon className="w-4 h-4" aria-hidden /> : <Wrench className="w-4 h-4" aria-hidden />}
            <span>{activeTool ? activeTool.label : 'Ferramentas'}</span>
            <ChevronDown className={`w-3.5 h-3.5 transition-transform ${menuOpen ? 'rotate-180' : ''}`} aria-hidden />
          </button>

          {menuOpen && (
            <div
              role="menu"
              className="animate-fade-in absolute right-0 top-[calc(100%+6px)] w-72 p-1.5 rounded-xl bg-raised border border-line-strong shadow-[0_16px_40px_-8px_rgba(0,0,0,0.7)]"
            >
              {TOOLS.map((tool) => {
                const Icon = tool.icon;
                const active = activeTab === tool.id;
                return (
                  <button
                    key={tool.id}
                    type="button"
                    role="menuitem"
                    onClick={() => pickTool(tool.id)}
                    className={`w-full flex items-start gap-3 px-2.5 py-2 rounded-lg text-left transition-colors cursor-pointer ${
                      active ? 'bg-hover' : 'hover:bg-hover'
                    }`}
                  >
                    <Icon className={`w-4 h-4 mt-0.5 shrink-0 ${active ? 'text-accent' : 'text-muted'}`} aria-hidden />
                    <span className="min-w-0">
                      <span className="block text-[13px] font-medium text-fg">{tool.label}</span>
                      <span className="block text-xs text-subtle">{tool.hint}</span>
                    </span>
                  </button>
                );
              })}
              <div className="my-1.5 h-px bg-line" />
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setMenuOpen(false);
                  onLoadYaml();
                }}
                className="w-full flex items-center gap-3 px-2.5 py-2 rounded-lg text-left text-[13px] text-fg hover:bg-hover transition-colors cursor-pointer"
              >
                <FolderOpen className="w-4 h-4 text-muted" aria-hidden />
                Abrir mix.yaml…
              </button>
              <button
                type="button"
                role="menuitem"
                disabled={!hasPlan}
                onClick={() => {
                  setMenuOpen(false);
                  onSaveYaml();
                }}
                className="w-full flex items-center gap-3 px-2.5 py-2 rounded-lg text-left text-[13px] text-fg hover:bg-hover transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent"
              >
                <Save className="w-4 h-4 text-muted" aria-hidden />
                Salvar mix.yaml…
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

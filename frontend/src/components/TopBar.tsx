import { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Brain,
  Check,
  ChevronDown,
  Code2,
  Compass,
  FolderOpen,
  MoreHorizontal,
  Save,
  Wand2,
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

const QUICK_TOOLS: { id: StudioTool; label: string; hint: string; icon: typeof Compass }[] = [
  { id: 'camelot', label: 'Harmonia', hint: 'Roda de Camelot e músicas compatíveis', icon: Compass },
  { id: 'fxlab', label: 'Efeitos', hint: 'Aplicar efeitos no ritmo de uma música', icon: Wand2 },
];

const MORE_TOOLS: { id: StudioTool; label: string; hint: string; icon: typeof Compass }[] = [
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
    mix: transitionCount > 0 ? `${transitionCount}` : null,
    export: null,
  };

  const activeMoreTool = MORE_TOOLS.find((t) => t.id === activeTab) ?? null;

  const pickTool = (id: StudioTool) => {
    setMenuOpen(false);
    onSelectTab(id);
  };

  return (
    <header className="h-14 shrink-0 px-4 grid grid-cols-[1fr_auto_1fr] items-center gap-4 border-b border-line bg-gradient-to-b from-[#131926] to-[#0e131d] shadow-[inset_0_-1px_0_rgba(255,255,255,0.03)] z-30">
      {/* Marca */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={() => onSelectTab(hasPlan ? 'mix' : 'library')}
          className="flex items-center gap-2.5 text-left group cursor-pointer"
        >
          <div className="w-8 h-8 rounded-lg bg-well border border-accent/35 flex items-center justify-center shadow-[inset_0_0_12px_rgba(34,211,238,0.16),0_0_12px_-4px_rgba(34,211,238,0.45)] group-hover:border-accent/65 transition-colors">
            <AudioWaveform className="w-[18px] h-[18px] text-accent" aria-hidden />
          </div>
          <div className="leading-tight">
            <span className="block text-[14.5px] font-semibold tracking-[-0.02em] text-fg">
              AutoMix <span className="font-normal text-muted">Studio</span>
            </span>
            <span className="block text-[9.5px] font-mono-studio tracking-[0.14em] uppercase text-subtle">
              AI DJ Engine
            </span>
          </div>
        </button>
      </div>

      {/* Fluxo principal em cavidade tátil */}
      <nav
        aria-label="Etapas"
        className="flex items-center p-1 rounded-xl bg-well border border-line shadow-[inset_0_2px_6px_rgba(0,0,0,0.6)]"
      >
        {STEPS.map((step, i) => {
          const active = activeTab === step.id;
          const done = stepDone[step.id];
          return (
            <div key={step.id} className="flex items-center">
              {i > 0 && <span aria-hidden className="w-4 h-px bg-line-strong/70 mx-0.5" />}
              <button
                type="button"
                onClick={() => onSelectTab(step.id)}
                aria-current={active ? 'step' : undefined}
                className={`flex items-center gap-2 h-8 pl-1.5 pr-3 rounded-lg transition-all duration-150 cursor-pointer ${
                  active
                    ? 'bg-raised text-fg border border-line-strong/80 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_2px_8px_rgba(0,0,0,0.5)]'
                    : 'border border-transparent text-muted hover:text-fg hover:bg-raised/45'
                }`}
              >
                <span
                  className={`w-5 h-5 rounded-full flex items-center justify-center text-[11px] font-mono-studio font-bold tabular-nums ${
                    active
                      ? 'bg-accent text-accent-fg shadow-[0_0_8px_rgba(34,211,238,0.5)]'
                      : done
                        ? 'bg-ok/15 text-ok border border-ok/35'
                        : 'border border-line-strong text-subtle'
                  }`}
                >
                  {done && !active ? <Check className="w-3 h-3" strokeWidth={3} aria-label="concluída" /> : i + 1}
                </span>
                <span className="text-[13px] font-medium">{step.label}</span>
                {stepMeta[step.id] && (
                  <span
                    className={`text-[11px] font-mono-studio px-1.5 py-0.5 rounded-md leading-none ${
                      active ? 'bg-well text-accent' : 'bg-raised/80 text-subtle'
                    }`}
                  >
                    {stepMeta[step.id]}
                  </span>
                )}
              </button>
            </div>
          );
        })}
      </nav>

      {/* Ferramentas rápidas + menu */}
      <div className="flex items-center justify-end gap-1.5">
        <div className="hidden md:flex items-center gap-1 p-0.5 rounded-lg bg-well/80 border border-line">
          {QUICK_TOOLS.map((tool) => {
            const Icon = tool.icon;
            const active = activeTab === tool.id;
            return (
              <button
                key={tool.id}
                type="button"
                onClick={() => onSelectTab(tool.id)}
                title={tool.hint}
                aria-current={active ? 'page' : undefined}
                className={`flex items-center gap-1.5 h-7 px-2.5 rounded-md text-xs font-medium transition-all cursor-pointer ${
                  active
                    ? 'bg-raised text-accent border border-accent/35 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                    : 'border border-transparent text-muted hover:text-fg hover:bg-raised/60'
                }`}
              >
                <Icon className="w-3.5 h-3.5" aria-hidden />
                <span>{tool.label}</span>
              </button>
            );
          })}
        </div>

        <div ref={menuRef} className="relative">
          <button
            type="button"
            onClick={() => setMenuOpen((v) => !v)}
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            className={`flex items-center gap-1.5 h-8 px-2.5 rounded-lg text-xs font-medium border transition-colors duration-150 cursor-pointer ${
              activeMoreTool
                ? 'bg-raised text-accent border-accent/35'
                : 'bg-raised/60 text-muted border-line hover:text-fg hover:bg-raised hover:border-line-strong'
            }`}
          >
            {activeMoreTool ? (
              <>
                <activeMoreTool.icon className="w-3.5 h-3.5" aria-hidden />
                <span>{activeMoreTool.label}</span>
              </>
            ) : (
              <>
                <MoreHorizontal className="w-4 h-4" aria-hidden />
                <span className="hidden lg:inline">Mais</span>
              </>
            )}
            <ChevronDown className={`w-3.5 h-3.5 transition-transform ${menuOpen ? 'rotate-180' : ''}`} aria-hidden />
          </button>

          {menuOpen && (
            <div
              role="menu"
              className="animate-fade-in absolute right-0 top-[calc(100%+6px)] w-72 p-1.5 rounded-xl bg-panel border border-line-strong shadow-[0_20px_48px_-12px_rgba(0,0,0,0.85)]"
            >
              {/* No mobile/janela estreita, mostra também Harmonia e Efeitos no menu */}
              <div className="md:hidden">
                {QUICK_TOOLS.map((tool) => {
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
              </div>

              {MORE_TOOLS.map((tool) => {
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

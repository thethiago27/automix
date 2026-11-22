import { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Brain,
  Check,
  ChevronDown,
  Code2,
  Compass,
  Disc3,
  ExternalLink,
  FolderGit2,
  FolderOpen,
  Layers,
  MoreHorizontal,
  Pencil,
  Plus,
  Save,
  Wand2,
  X,
} from 'lucide-react';
import { getNativeBridge } from '../api/client';
import type { ProjectSummary, StudioStep, StudioTab, StudioTool } from '../types/studio';
import { formatRelativeTime } from './ProjectsModal';
import { IconButton, inputClass } from './ui';

interface TopBarProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  trackCount: number;
  transitionCount: number;
  hasPlan: boolean;
  hasRender: boolean;
  isBusy: boolean;
  project: ProjectSummary | null;
  projects: ProjectSummary[];
  onOpenProject: (projectId: string) => void;
  onNewProject: () => void;
  onOpenProjectFolder: () => void;
  onManageProjects: () => void;
  onRenameActiveProject: (name: string) => Promise<boolean>;
  onLoadYaml: () => void;
  onSaveYaml: () => void;
}

const STEPS: { id: StudioStep; label: string }[] = [
  { id: 'library', label: 'Músicas' },
  { id: 'mix', label: 'Mix' },
  { id: 'export', label: 'Exportar' },
];

const QUICK_TOOLS: { id: StudioTool; label: string; hint: string; icon: typeof Compass }[] = [
  { id: 'console', label: 'Mesa DJ', hint: 'Mesa de DJ ao vivo com 2 decks, loops, crossfader e FX', icon: Disc3 },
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
  isBusy,
  project,
  projects,
  onOpenProject,
  onNewProject,
  onOpenProjectFolder,
  onManageProjects,
  onRenameActiveProject,
  onLoadYaml,
  onSaveYaml,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [projMenuOpen, setProjMenuOpen] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [renameVal, setRenameVal] = useState('');

  const menuRef = useRef<HTMLDivElement>(null);
  const projMenuRef = useRef<HTMLDivElement>(null);
  const bridge = getNativeBridge();

  useEffect(() => {
    if (!menuOpen && !projMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuOpen && menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
      if (projMenuOpen && projMenuRef.current && !projMenuRef.current.contains(e.target as Node)) {
        setProjMenuOpen(false);
        setRenaming(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMenuOpen(false);
        setProjMenuOpen(false);
        setRenaming(false);
      }
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen, projMenuOpen]);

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
  const otherProjects = projects.filter((p) => p.id !== project?.id && p.exists).slice(0, 6);

  const pickTool = (id: StudioTool) => {
    setMenuOpen(false);
    onSelectTab(id);
  };

  const startRename = () => {
    if (!project) return;
    setRenameVal(project.name);
    setRenaming(true);
  };

  const submitRename = async () => {
    const clean = renameVal.trim();
    if (!clean) return;
    const ok = await onRenameActiveProject(clean);
    if (ok) setRenaming(false);
  };

  return (
    <header className="h-14 shrink-0 px-4 grid grid-cols-[1fr_auto_1fr] items-center gap-3 border-b border-line bg-gradient-to-b from-[#131926] to-[#0e131d] shadow-[inset_0_-1px_0_rgba(255,255,255,0.03)] z-30">
      {/* Marca + Seletor de Projeto */}
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={() => onSelectTab(hasPlan ? 'mix' : 'library')}
          className="flex items-center gap-2 text-left group cursor-pointer shrink-0"
          title="AutoMix Studio"
        >
          <div className="w-8 h-8 rounded-lg bg-well border border-accent/35 flex items-center justify-center shadow-[inset_0_0_12px_rgba(34,211,238,0.16),0_0_12px_-4px_rgba(34,211,238,0.45)] group-hover:border-accent/65 transition-colors">
            <AudioWaveform className="w-[18px] h-[18px] text-accent" aria-hidden />
          </div>
          <div className="hidden xl:block leading-tight">
            <span className="block text-[14px] font-semibold tracking-[-0.02em] text-fg">
              AutoMix <span className="font-normal text-muted">Studio</span>
            </span>
            <span className="block text-[9px] font-mono-studio tracking-[0.14em] uppercase text-subtle">
              AI DJ Engine
            </span>
          </div>
        </button>

        <span aria-hidden className="text-line-strong text-base font-light select-none shrink-0">
          /
        </span>

        {/* Seletor do Projeto Ativo */}
        <div ref={projMenuRef} className="relative min-w-0">
          <button
            type="button"
            onClick={() => {
              setMenuOpen(false);
              setProjMenuOpen((v) => !v);
              setRenaming(false);
            }}
            aria-haspopup="menu"
            aria-expanded={projMenuOpen}
            title={project ? `Projeto ativo: ${project.name}\n${project.path}` : 'Selecionar projeto'}
            className={`flex items-center gap-2 h-8 px-2.5 rounded-lg border text-left transition-all cursor-pointer max-w-[230px] ${
              projMenuOpen
                ? 'bg-raised border-accent/45 text-fg'
                : 'bg-well/85 border-line text-fg hover:bg-raised/80 hover:border-line-strong'
            }`}
          >
            <FolderGit2 className="w-3.5 h-3.5 text-accent shrink-0" aria-hidden />
            <span className="text-[13px] font-medium truncate">
              {project?.name ?? 'Projeto'}
            </span>
            <ChevronDown
              className={`w-3.5 h-3.5 text-muted shrink-0 transition-transform ${projMenuOpen ? 'rotate-180' : ''}`}
              aria-hidden
            />
          </button>

          {projMenuOpen && (
            <div
              role="menu"
              className="animate-fade-in absolute left-0 top-[calc(100%+6px)] w-80 p-1.5 rounded-xl bg-panel border border-line-strong shadow-[0_20px_48px_-12px_rgba(0,0,0,0.85)]"
            >
              {/* Cabeçalho do projeto ativo */}
              {project && (
                <div className="px-2.5 py-2 rounded-lg bg-well/70 border border-line mb-1.5">
                  {renaming ? (
                    <div className="flex items-center gap-1">
                      <input
                        type="text"
                        autoFocus
                        value={renameVal}
                        onChange={(e) => setRenameVal(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void submitRename();
                          if (e.key === 'Escape') setRenaming(false);
                        }}
                        aria-label="Novo nome do projeto"
                        className={`${inputClass} h-7 text-xs flex-1`}
                      />
                      <IconButton label="Salvar nome" onClick={() => void submitRename()} className="w-7 h-7 text-ok">
                        <Check className="w-3.5 h-3.5" />
                      </IconButton>
                      <IconButton label="Cancelar" onClick={() => setRenaming(false)} className="w-7 h-7">
                        <X className="w-3.5 h-3.5" />
                      </IconButton>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="w-1.5 h-1.5 rounded-full bg-ok shrink-0" aria-hidden />
                          <span className="text-[13px] font-semibold text-fg truncate">{project.name}</span>
                        </div>
                        <p className="mt-0.5 text-[11px] font-mono-studio text-subtle">
                          {trackCount === 0
                            ? 'Projeto vazio'
                            : `${trackCount} ${trackCount === 1 ? 'música' : 'músicas'}`}
                          {hasPlan && ` · ${transitionCount} ${transitionCount === 1 ? 'transição' : 'transições'}`}
                          {' · salvo'}
                        </p>
                      </div>
                      <div className="flex items-center gap-0.5 shrink-0">
                        <IconButton label="Renomear projeto" onClick={startRename} className="w-7 h-7">
                          <Pencil className="w-3.5 h-3.5" />
                        </IconButton>
                        {bridge && (
                          <IconButton
                            label="Mostrar pasta no Finder"
                            onClick={() => {
                              setProjMenuOpen(false);
                              void bridge.reveal_in_finder(project.path);
                            }}
                            className="w-7 h-7"
                          >
                            <ExternalLink className="w-3.5 h-3.5" />
                          </IconButton>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Projetos recentes */}
              {otherProjects.length > 0 && (
                <div className="mb-1.5">
                  <span className="block px-2.5 pt-1 pb-1 text-[10px] font-mono-studio uppercase tracking-wider text-subtle">
                    Projetos recentes
                  </span>
                  <div className="max-h-52 overflow-y-auto space-y-0.5">
                    {otherProjects.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        role="menuitem"
                        disabled={isBusy}
                        onClick={() => {
                          setProjMenuOpen(false);
                          onOpenProject(p.id);
                        }}
                        title={isBusy ? 'Aguarde a tarefa atual terminar' : p.path}
                        className="w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg text-left hover:bg-hover transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                      >
                        <span className="min-w-0">
                          <span className="block text-[13px] font-medium text-fg truncate">{p.name}</span>
                          <span className="block text-[11px] font-mono-studio text-subtle">
                            {p.track_count === 0
                              ? 'Vazio'
                              : `${p.track_count} ${p.track_count === 1 ? 'música' : 'músicas'}`}
                            {p.has_plan ? ' · Mix' : ''}
                            {p.has_render ? ' · Master' : ''}
                          </span>
                        </span>
                        <span className="text-[11px] font-mono-studio text-subtle shrink-0">
                          {formatRelativeTime(p.updated_at)}
                        </span>
                      </button>
                    ))}
                  </div>
                  <div className="my-1.5 h-px bg-line" />
                </div>
              )}

              {/* Ações */}
              <button
                type="button"
                role="menuitem"
                disabled={isBusy}
                onClick={() => {
                  setProjMenuOpen(false);
                  onNewProject();
                }}
                className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-[13px] text-fg hover:bg-hover transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Plus className="w-4 h-4 text-accent" aria-hidden />
                Novo projeto…
              </button>
              <button
                type="button"
                role="menuitem"
                disabled={isBusy}
                onClick={() => {
                  setProjMenuOpen(false);
                  onOpenProjectFolder();
                }}
                className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-[13px] text-fg hover:bg-hover transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <FolderOpen className="w-4 h-4 text-muted" aria-hidden />
                Abrir pasta como projeto…
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setProjMenuOpen(false);
                  onManageProjects();
                }}
                className="w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-lg text-left text-[13px] text-fg hover:bg-hover transition-colors cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Layers className="w-4 h-4 text-muted" aria-hidden />
                  Gerenciar projetos…
                </span>
                {projects.length > 0 && (
                  <span className="px-1.5 py-0.5 rounded bg-well border border-line text-[10px] font-mono-studio text-subtle">
                    {projects.length}
                  </span>
                )}
              </button>
            </div>
          )}
        </div>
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
            onClick={() => {
              setProjMenuOpen(false);
              setMenuOpen((v) => !v);
            }}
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
                Importar mix.yaml…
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
                Exportar mix.yaml…
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Copy,
  Disc3,
  ExternalLink,
  FolderGit2,
  FolderOpen,
  FolderPlus,
  Pencil,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { getNativeBridge } from '../api/client';
import type { ProjectSummary } from '../types/studio';
import { formatTime } from '../utils/music';
import { Button, FieldLabel, IconButton, inputClass } from './ui';

interface ProjectsModalProps {
  open: boolean;
  startCreating?: boolean;
  studioRoot: string | null;
  projects: ProjectSummary[];
  isBusy: boolean;
  onClose: () => void;
  onCreateProject: (payload: { name: string; directory?: string | null; description?: string }) => Promise<boolean>;
  onOpenProject: (projectId: string) => Promise<void>;
  onOpenProjectFolder: () => Promise<void>;
  onRenameProject: (projectId: string, name: string, description?: string) => Promise<boolean>;
  onDuplicateProject: (projectId: string) => Promise<void>;
  onDeleteProject: (projectId: string, deleteFiles: boolean) => Promise<void>;
}

export function formatRelativeTime(ts: number): string {
  const diffSec = Math.max(0, Math.round(Date.now() / 1000 - ts));
  if (diffSec < 45) return 'agora';
  const min = Math.floor(diffSec / 60);
  if (min < 60) return `há ${min} min`;
  const hrs = Math.floor(min / 60);
  if (hrs < 24) return `há ${hrs}h`;
  const days = Math.floor(hrs / 24);
  if (days === 1) return 'ontem';
  if (days < 30) return `há ${days}d`;
  return new Date(ts * 1000).toLocaleDateString('pt-BR', { day: '2-digit', month: 'short' });
}

export function ProjectsModal({
  open,
  startCreating = false,
  studioRoot,
  projects,
  isBusy,
  onClose,
  onCreateProject,
  onOpenProject,
  onOpenProjectFolder,
  onRenameProject,
  onDuplicateProject,
  onDeleteProject,
}: ProjectsModalProps) {
  const [creating, setCreating] = useState(startCreating);
  const [newName, setNewName] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [newDir, setNewDir] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const [query, setQuery] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState('');
  const [editDesc, setEditDesc] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const bridge = getNativeBridge();

  useEffect(() => {
    if (open) {
      setCreating(startCreating);
      setNewName('');
      setNewDesc('');
      setNewDir('');
      setEditingId(null);
      setConfirmDeleteId(null);
      setQuery('');
    }
  }, [open, startCreating]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (editingId) setEditingId(null);
        else if (confirmDeleteId) setConfirmDeleteId(null);
        else if (creating) setCreating(false);
        else onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, editingId, confirmDeleteId, creating, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return projects;
    return projects.filter(
      (p) =>
        p.name.toLowerCase().includes(q) ||
        p.description.toLowerCase().includes(q) ||
        p.path.toLowerCase().includes(q)
    );
  }, [projects, query]);

  if (!open) return null;

  const handlePickNewFolder = async () => {
    if (!bridge) return;
    const picked = await bridge.pick_project_folder();
    if (picked) setNewDir(picked);
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = newName.trim();
    if (!clean) return;
    setSubmitting(true);
    try {
      const ok = await onCreateProject({
        name: clean,
        description: newDesc.trim(),
        directory: newDir.trim() || null,
      });
      if (ok) {
        setCreating(false);
        onClose();
      }
    } finally {
      setSubmitting(false);
    }
  };

  const beginEdit = (p: ProjectSummary) => {
    setConfirmDeleteId(null);
    setEditingId(p.id);
    setEditName(p.name);
    setEditDesc(p.description);
  };

  const commitEdit = async (p: ProjectSummary) => {
    const clean = editName.trim();
    if (!clean) return;
    setSubmitting(true);
    try {
      const ok = await onRenameProject(p.id, clean, editDesc.trim());
      if (ok) setEditingId(null);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="projects-modal-title"
        onClick={(e) => e.stopPropagation()}
        className="animate-fade-in w-full max-w-[740px] max-h-[86vh] flex flex-col rounded-xl bg-panel border border-line-strong shadow-[0_24px_64px_-12px_rgba(0,0,0,0.85)]"
      >
        {/* Cabeçalho */}
        <div className="px-5 py-4 border-b border-line flex items-start justify-between gap-3 bg-panel/80">
          <div className="min-w-0">
            <h2 id="projects-modal-title" className="text-base font-semibold text-fg flex items-center gap-2">
              <FolderGit2 className="w-4 h-4 text-accent" aria-hidden />
              Projetos
              <span className="px-1.5 py-0.5 rounded bg-well border border-line text-[11px] font-mono-studio text-muted">
                {projects.length}
              </span>
            </h2>
            <p className="mt-1 text-[13px] text-muted">
              Cada projeto salva automaticamente suas músicas, mix, revisões da IA e arquivos exportados.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button
              variant="secondary"
              size="sm"
              disabled={isBusy || submitting}
              onClick={() => void onOpenProjectFolder()}
              icon={<FolderOpen className="w-3.5 h-3.5" />}
            >
              Abrir pasta…
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={isBusy || submitting}
              onClick={() => setCreating((v) => !v)}
              icon={<Plus className="w-3.5 h-3.5" />}
            >
              Novo projeto
            </Button>
            <IconButton label="Fechar" onClick={onClose}>
              <X className="w-4 h-4" />
            </IconButton>
          </div>
        </div>

        {/* Conteúdo */}
        <div className="p-5 space-y-4 overflow-y-auto flex-1">
          {isBusy && (
            <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-warn/10 border border-warn/30 text-xs text-warn">
              <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden />
              Aguarde a tarefa atual terminar para trocar, criar ou remover projetos.
            </div>
          )}

          {/* Formulário inline de Novo Projeto */}
          {creating && (
            <form
              onSubmit={(e) => void handleCreate(e)}
              className="animate-fade-in studio-card rounded-xl p-4 border border-accent/35 space-y-3"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider font-mono-studio text-accent">
                  Novo projeto
                </span>
                <IconButton label="Cancelar criação" onClick={() => setCreating(false)} className="w-6 h-6">
                  <X className="w-3.5 h-3.5" />
                </IconButton>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <FieldLabel htmlFor="new-proj-name">Nome do projeto</FieldLabel>
                  <input
                    id="new-proj-name"
                    type="text"
                    autoFocus
                    required
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    placeholder="Ex.: Sunset Rooftop Set"
                    className={inputClass}
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="new-proj-desc">Notas (opcional)</FieldLabel>
                  <input
                    id="new-proj-desc"
                    type="text"
                    value={newDesc}
                    onChange={(e) => setNewDesc(e.target.value)}
                    placeholder="Ex.: House 124 BPM, abertura de festa"
                    className={inputClass}
                  />
                </div>
              </div>

              <div>
                <FieldLabel htmlFor="new-proj-dir">Pasta do projeto (opcional)</FieldLabel>
                <div className="flex gap-2">
                  <input
                    id="new-proj-dir"
                    type="text"
                    value={newDir}
                    onChange={(e) => setNewDir(e.target.value)}
                    placeholder={
                      studioRoot
                        ? `Padrão: ${studioRoot}/projects/…`
                        : 'Padrão: pasta de projetos do AutoMix'
                    }
                    className={`${inputClass} font-mono-studio text-xs`}
                  />
                  {bridge && (
                    <Button
                      variant="secondary"
                      onClick={() => void handlePickNewFolder()}
                      icon={<FolderPlus className="w-3.5 h-3.5" />}
                    >
                      Escolher…
                    </Button>
                  )}
                </div>
                <p className="mt-1 text-[11px] text-subtle">
                  Deixe em branco para criar automaticamente no workspace do AutoMix.
                </p>
              </div>

              <div className="flex items-center justify-end gap-2 pt-1">
                <Button variant="ghost" size="sm" onClick={() => setCreating(false)}>
                  Cancelar
                </Button>
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  loading={submitting}
                  disabled={!newName.trim() || isBusy}
                  icon={<Plus className="w-3.5 h-3.5" />}
                >
                  Criar e abrir
                </Button>
              </div>
            </form>
          )}

          {/* Busca */}
          {projects.length >= 4 && (
            <div className="relative">
              <Search className="w-4 h-4 text-subtle absolute left-3 top-1/2 -translate-y-1/2" aria-hidden />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Buscar projeto por nome, nota ou pasta…"
                aria-label="Buscar projetos"
                className={`${inputClass} pl-9 h-9`}
              />
            </div>
          )}

          {/* Lista de Projetos */}
          <ul className="space-y-2">
            {filtered.map((p) => {
              const isEditing = editingId === p.id;
              const isConfirmingDelete = confirmDeleteId === p.id;

              return (
                <li
                  key={p.id}
                  className={`rounded-xl border transition-all p-3.5 ${
                    p.is_active
                      ? 'bg-raised/90 border-accent/45 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                      : 'bg-well/55 border-line hover:border-line-strong hover:bg-raised/45'
                  }`}
                >
                  {isEditing ? (
                    <div className="space-y-2.5">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                        <input
                          type="text"
                          autoFocus
                          value={editName}
                          onChange={(e) => setEditName(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') void commitEdit(p);
                          }}
                          aria-label="Nome do projeto"
                          className={inputClass}
                        />
                        <input
                          type="text"
                          value={editDesc}
                          onChange={(e) => setEditDesc(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') void commitEdit(p);
                          }}
                          placeholder="Notas opcionais…"
                          aria-label="Notas do projeto"
                          className={inputClass}
                        />
                      </div>
                      <div className="flex justify-end gap-1.5">
                        <Button size="sm" variant="ghost" onClick={() => setEditingId(null)}>
                          Cancelar
                        </Button>
                        <Button
                          size="sm"
                          variant="primary"
                          loading={submitting}
                          disabled={!editName.trim()}
                          onClick={() => void commitEdit(p)}
                          icon={<Check className="w-3.5 h-3.5" />}
                        >
                          Salvar
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <Disc3
                              className={`w-4 h-4 shrink-0 ${p.is_active ? 'text-accent' : 'text-subtle'}`}
                              aria-hidden
                            />
                            <span className="text-[14px] font-semibold text-fg truncate">{p.name}</span>
                            {p.is_active && (
                              <span className="px-1.5 py-0.5 rounded bg-accent-soft border border-accent/40 text-[10px] font-mono-studio font-semibold uppercase tracking-wider text-accent">
                                Ativo
                              </span>
                            )}
                            {!p.is_managed && (
                              <span className="px-1.5 py-0.5 rounded bg-well border border-line text-[10px] font-mono-studio text-subtle">
                                Pasta externa
                              </span>
                            )}
                            {!p.exists && (
                              <span className="px-1.5 py-0.5 rounded bg-bad/15 border border-bad/40 text-[10px] font-mono-studio text-bad">
                                Pasta não encontrada
                              </span>
                            )}
                          </div>

                          {p.description && (
                            <p className="mt-1 text-xs text-muted line-clamp-1">{p.description}</p>
                          )}

                          {/* Metadados */}
                          <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11.5px] font-mono-studio text-subtle">
                            <span className={p.track_count > 0 ? 'text-fg/85' : 'text-subtle'}>
                              {p.track_count === 0
                                ? 'Vazio'
                                : p.track_count === 1
                                  ? '1 música'
                                  : `${p.track_count} músicas`}
                            </span>
                            {p.has_plan && (
                              <>
                                <span className="text-line-strong">·</span>
                                <span className="text-muted">
                                  {p.transition_count}{' '}
                                  {p.transition_count === 1 ? 'transição' : 'transições'}
                                  {p.estimated_duration_sec ? ` · ${formatTime(p.estimated_duration_sec)}` : ''}
                                </span>
                              </>
                            )}
                            {p.has_render && (
                              <>
                                <span className="text-line-strong">·</span>
                                <span className="text-ok">Exportado</span>
                              </>
                            )}
                            {p.review_score !== null && (
                              <>
                                <span className="text-line-strong">·</span>
                                <span className="inline-flex items-center gap-1 text-fx">
                                  <Sparkles className="w-3 h-3" aria-hidden />
                                  IA {Math.round(p.review_score)}
                                </span>
                              </>
                            )}
                            <span className="text-line-strong">·</span>
                            <span>{formatRelativeTime(p.updated_at)}</span>
                          </div>

                          <p
                            className="mt-1.5 text-[11px] font-mono-studio text-subtle/80 truncate selectable"
                            title={p.path}
                          >
                            {p.path}
                          </p>
                        </div>

                        {/* Ações */}
                        <div className="flex items-center gap-1 shrink-0">
                          {!p.is_active && p.exists && (
                            <Button
                              size="sm"
                              variant="secondary"
                              disabled={isBusy || submitting}
                              onClick={() => {
                                void onOpenProject(p.id).then(() => onClose());
                              }}
                            >
                              Abrir
                            </Button>
                          )}
                          {p.exists && (
                            <IconButton
                              label={`Renomear ${p.name}`}
                              disabled={submitting}
                              onClick={() => beginEdit(p)}
                              className="w-7 h-7"
                            >
                              <Pencil className="w-3.5 h-3.5" />
                            </IconButton>
                          )}
                          {p.exists && (
                            <IconButton
                              label={`Duplicar ${p.name}`}
                              disabled={isBusy || submitting}
                              onClick={() => {
                                void onDuplicateProject(p.id).then(() => onClose());
                              }}
                              className="w-7 h-7"
                            >
                              <Copy className="w-3.5 h-3.5" />
                            </IconButton>
                          )}
                          {bridge && p.exists && (
                            <IconButton
                              label="Mostrar pasta no Finder"
                              onClick={() => void bridge.reveal_in_finder(p.path)}
                              className="w-7 h-7"
                            >
                              <ExternalLink className="w-3.5 h-3.5" />
                            </IconButton>
                          )}
                          <IconButton
                            label={`Remover ${p.name}`}
                            disabled={isBusy || submitting}
                            onClick={() => setConfirmDeleteId(isConfirmingDelete ? null : p.id)}
                            className="w-7 h-7 hover:!text-bad"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </IconButton>
                        </div>
                      </div>

                      {/* Confirmação segura de remoção/exclusão */}
                      {isConfirmingDelete && (
                        <div className="mt-3 pt-3 border-t border-line flex flex-wrap items-center justify-between gap-2 animate-fade-in">
                          <span className="text-xs text-muted">
                            {p.is_managed && p.exists
                              ? 'Remover só da lista ou apagar também a pasta deste projeto?'
                              : 'Remover este projeto da lista? Os arquivos na pasta não serão apagados.'}
                          </span>
                          <div className="flex items-center gap-1.5">
                            <Button size="sm" variant="ghost" onClick={() => setConfirmDeleteId(null)}>
                              Cancelar
                            </Button>
                            <Button
                              size="sm"
                              variant="secondary"
                              disabled={isBusy || submitting}
                              onClick={() => {
                                setConfirmDeleteId(null);
                                void onDeleteProject(p.id, false);
                              }}
                            >
                              Remover da lista
                            </Button>
                            {p.is_managed && p.exists && (
                              <Button
                                size="sm"
                                variant="danger"
                                disabled={isBusy || submitting}
                                onClick={() => {
                                  setConfirmDeleteId(null);
                                  void onDeleteProject(p.id, true);
                                }}
                                icon={<Trash2 className="w-3.5 h-3.5" />}
                              >
                                Apagar pasta
                              </Button>
                            )}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </li>
              );
            })}
            {filtered.length === 0 && (
              <li className="py-8 text-center text-[13px] text-muted">
                Nenhum projeto encontrado para “{query}”.
              </li>
            )}
          </ul>
        </div>

        {/* Rodapé */}
        <div className="px-5 py-3 border-t border-line flex items-center justify-between gap-3 bg-well/40 text-xs text-subtle">
          <span className="truncate font-mono-studio" title={studioRoot ?? undefined}>
            Workspace: {studioRoot ?? '~/.automix'}
          </span>
          <span className="shrink-0">Modelos de IA e revisões são compartilhados entre projetos</span>
        </div>
      </div>
    </div>
  );
}

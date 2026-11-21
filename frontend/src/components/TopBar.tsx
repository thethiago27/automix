import {
  AudioWaveform,
  Brain,
  Code2,
  Compass,
  Disc3,
  Download,
  FolderOpen,
  Sliders,
  Sparkles,
  Wand2,
} from 'lucide-react';
import type { HealthInfo, MixPlanData, StudioTab } from '../types/studio';

interface TopBarProps {
  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  health: HealthInfo | null;
  trackCount: number;
  plan: MixPlanData | null;
  isBusy: boolean;
  onOpenAutoMix: () => void;
  onOpenRender: () => void;
  onLoadYaml: () => void;
}

const TABS: { id: StudioTab; label: string; icon: typeof Disc3 }[] = [
  { id: 'studio', label: 'Estúdio', icon: Disc3 },
  { id: 'transitions', label: 'Transições DDSP', icon: Sliders },
  { id: 'camelot', label: 'Camelot', icon: Compass },
  { id: 'fxlab', label: 'FX Lab', icon: Wand2 },
  { id: 'trainer', label: 'Rede Neural', icon: Brain },
  { id: 'yaml', label: 'mix.yaml', icon: Code2 },
];

export function TopBar({
  activeTab,
  onSelectTab,
  health,
  trackCount,
  plan,
  isBusy,
  onOpenAutoMix,
  onOpenRender,
  onLoadYaml,
}: TopBarProps) {
  const trCount = plan?.transitions.length ?? 0;

  return (
    <header className="h-14 shrink-0 px-4 flex items-center justify-between gap-3 border-b border-white/[0.07] bg-[#090c14]/95 backdrop-blur-xl z-20">
      {/* Brand */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="relative w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-400/25 via-violet-500/25 to-rose-400/25 border border-white/10 flex items-center justify-center shadow-[0_0_24px_rgba(34,211,238,0.18)]">
          <AudioWaveform className="w-5 h-5 text-cyan-300" />
          <span className="absolute -bottom-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-emerald-400 ring-2 ring-[#090c14]" />
        </div>
        <div className="leading-tight">
          <div className="flex items-center gap-2">
            <span className="text-[15px] font-semibold tracking-tight text-white">
              AutoMix <span className="text-cyan-300 font-light">Studio</span>
            </span>
            <span className="hidden xl:inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono-studio uppercase tracking-wider bg-white/[0.05] text-slate-400 border border-white/[0.06]">
              v{health?.version ?? '0.1.0'}
            </span>
          </div>
          <div className="flex items-center gap-1.5 text-[10px] text-slate-400 font-mono-studio">
            <span className="text-violet-300/90 uppercase">{health?.device ?? 'cpu'}</span>
            <span className="opacity-40">•</span>
            <span>DDSP + LR4 + TPT-SVF</span>
          </div>
        </div>
      </div>

      {/* Mode Switcher */}
      <nav className="flex items-center gap-1 p-1 rounded-xl bg-[#0e131f] border border-white/[0.06]">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          const badge =
            tab.id === 'transitions' && trCount > 0
              ? trCount
              : tab.id === 'studio' && trackCount > 0
                ? trackCount
                : null;
          return (
            <button
              key={tab.id}
              onClick={() => onSelectTab(tab.id)}
              className={`group relative flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
                active
                  ? 'bg-gradient-to-b from-white/[0.11] to-white/[0.05] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.12),0_2px_10px_rgba(0,0,0,0.4)]'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
              }`}
            >
              <Icon
                className={`w-3.5 h-3.5 transition-colors ${
                  active ? 'text-cyan-300' : 'text-slate-500 group-hover:text-slate-300'
                }`}
              />
              <span>{tab.label}</span>
              {badge !== null && (
                <span
                  className={`ml-0.5 px-1.5 py-0.2 rounded-full text-[10px] font-mono-studio ${
                    active ? 'bg-cyan-400/20 text-cyan-200' : 'bg-white/[0.06] text-slate-400'
                  }`}
                >
                  {badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Primary Studio CTAs */}
      <div className="flex items-center gap-2">
        <button
          onClick={onLoadYaml}
          title="Abrir roteiro mix.yaml existente"
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-300 bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.07] transition cursor-pointer"
        >
          <FolderOpen className="w-3.5 h-3.5 text-slate-400" />
          <span className="hidden lg:inline">Abrir YAML</span>
        </button>

        <button
          onClick={onOpenAutoMix}
          disabled={trackCount < 2 || isBusy}
          className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold text-[#061018] bg-gradient-to-r from-cyan-300 via-sky-300 to-violet-300 hover:brightness-110 disabled:opacity-35 disabled:cursor-not-allowed shadow-[0_0_20px_rgba(34,211,238,0.28)] cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>AutoMix AI</span>
        </button>

        <button
          onClick={onOpenRender}
          disabled={!plan || isBusy}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-emerald-100 bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/35 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
        >
          <Download className="w-3.5 h-3.5 text-emerald-300" />
          <span>Renderizar</span>
        </button>
      </div>
    </header>
  );
}

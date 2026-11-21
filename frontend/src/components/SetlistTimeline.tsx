import {
  ArrowDown,
  ArrowUp,
  ArrowRight,
  Disc3,
  Eye,
  Play,
  Sliders,
  Sparkles,
  Volume2,
  Zap,
} from 'lucide-react';
import type { MixPlanData, RenderResultData } from '../types/studio';
import { TRANSITION_STYLE_META, camelotStyle, formatTime } from '../utils/music';

interface SetlistTimelineProps {
  plan: MixPlanData;
  selectedTrackId: string | null;
  lastRender: RenderResultData | null;
  onSelectTrack: (trackId: string) => void;
  onEditTransition: (index: number) => void;
  onReorder: (order: string[]) => void;
  onPlayFullMix: () => void;
  onPlayTransitionsPreview: () => void;
  onOpenDiagnostic: () => void;
}

export function SetlistTimeline({
  plan,
  selectedTrackId,
  lastRender,
  onSelectTrack,
  onEditTransition,
  onReorder,
  onPlayFullMix,
  onPlayTransitionsPreview,
  onOpenDiagnostic,
}: SetlistTimelineProps) {
  const moveTrack = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= plan.tracks.length) return;
    const ids = plan.tracks.map((t) => t.id);
    const [moved] = ids.splice(index, 1);
    ids.splice(target, 0, moved);
    onReorder(ids);
  };

  // Calcula offsets absolutos para desenhar a linha do tempo de dois decks alternados (A / B)
  const timelineBlocks: {
    startSec: number;
    endSec: number;
    deck: 'A' | 'B';
    index: number;
  }[] = [];

  let cursor = 0;
  plan.tracks.forEach((trk, i) => {
    const start = cursor;
    const dur = Math.max(8, trk.playable_sec);
    const end = start + dur;
    timelineBlocks.push({ startSec: start, endSec: end, deck: i % 2 === 0 ? 'A' : 'B', index: i });
    const trOut = plan.transitions[i];
    cursor = trOut ? Math.max(start + 2, end - trOut.duration_sec) : end;
  });

  const totalSec = Math.max(1, timelineBlocks[timelineBlocks.length - 1]?.endSec ?? 1);

  return (
    <section className="studio-panel rounded-2xl p-4 space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400/20 to-rose-400/20 border border-white/10 flex items-center justify-center">
            <Disc3 className="w-4 h-4 text-cyan-300" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-white">Timeline do Setlist (Deck A / Deck B)</h3>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono-studio bg-violet-500/15 text-violet-200 border border-violet-400/25">
                {plan.master.energy_arc}
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-mono-studio">
              {plan.tracks.length} faixas · {plan.transitions.length} viradas · ~{formatTime(plan.estimated_duration_sec)} · Alvo {plan.master.target_lufs} LUFS
            </p>
          </div>
        </div>

        {/* Rendered Master Quick Controls */}
        {lastRender && (
          <div className="flex items-center gap-2">
            <button
              onClick={onPlayFullMix}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-[#04140e] bg-emerald-400 hover:bg-emerald-300 shadow-[0_0_16px_rgba(52,211,153,0.35)] transition cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Ouvir Set ({formatTime(lastRender.duration_seconds)})</span>
            </button>
            {lastRender.preview_url && (
              <button
                onClick={onPlayTransitionsPreview}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-cyan-200 bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/30 transition cursor-pointer"
              >
                <Volume2 className="w-3.5 h-3.5" />
                <span>Só Viradas</span>
              </button>
            )}
            {lastRender.diagnostic_url && (
              <button
                onClick={onOpenDiagnostic}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] transition cursor-pointer"
              >
                <Eye className="w-3.5 h-3.5 text-violet-300" />
                <span>Diagnóstico PNG</span>
              </button>
            )}
          </div>
        )}
      </div>

      {/* Visual Dual-Deck Overlapping Timeline */}
      <div className="relative rounded-xl bg-[#080b13] border border-white/[0.06] p-3 overflow-x-auto">
        <div className="min-w-[680px] relative space-y-2">
          {/* Deck A Lane */}
          <div className="flex items-stretch gap-2 h-14">
            <div className="w-14 shrink-0 rounded-lg bg-cyan-500/[0.07] border border-cyan-400/20 flex flex-col items-center justify-center">
              <span className="text-[9px] font-mono-studio font-bold text-cyan-300 tracking-wider">DECK A</span>
              <span className="w-4 h-0.5 rounded-full bg-cyan-400/70 mt-1" />
            </div>
            <div className="relative flex-1 rounded-lg bg-cyan-500/[0.03] border border-cyan-400/[0.08]">
              {timelineBlocks
                .filter((b) => b.deck === 'A')
                .map((b) => {
                  const t = plan.tracks[b.index];
                  const leftPct = (b.startSec / totalSec) * 100;
                  const widthPct = Math.max(8, ((b.endSec - b.startSec) / totalSec) * 100);
                  const selected = t.track_id !== null && t.track_id === selectedTrackId;
                  const cs = camelotStyle(t.key);
                  return (
                    <button
                      key={t.id}
                      onClick={() => t.track_id && onSelectTrack(t.track_id)}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      className={`absolute top-1.5 bottom-1.5 rounded-lg px-2.5 text-left flex flex-col justify-center overflow-hidden transition cursor-pointer ${
                        selected
                          ? 'bg-gradient-to-r from-cyan-400/30 to-sky-400/20 border border-cyan-300 shadow-[0_0_16px_rgba(34,211,238,0.28)]'
                          : 'bg-gradient-to-r from-cyan-500/18 to-cyan-500/10 hover:from-cyan-500/26 border border-cyan-400/30'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="text-[10px] font-mono-studio font-bold text-cyan-200">{t.id.toUpperCase()}</span>
                        <span className="text-[11px] font-medium text-white truncate">{t.name}</span>
                      </div>
                      <div className="flex items-center gap-1.5 mt-0.5">
                        <span className="text-[9px] font-mono-studio font-semibold" style={{ color: cs.text }}>
                          {t.key}
                        </span>
                        <span className="text-[9px] font-mono-studio text-slate-300">{t.bpm.toFixed(1)} BPM</span>
                        {t.pitch_shift_semitones !== 0 && (
                          <span className="text-[9px] font-mono-studio text-amber-300">
                            {t.pitch_shift_semitones > 0 ? `+${t.pitch_shift_semitones}` : t.pitch_shift_semitones}st
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
            </div>
          </div>

          {/* Transition Bridges Bar */}
          <div className="flex items-stretch gap-2 h-8">
            <div className="w-14 shrink-0 flex items-center justify-center">
              <span className="text-[8.5px] font-mono-studio text-violet-300/70 tracking-wider">DDSP</span>
            </div>
            <div className="relative flex-1">
              {plan.transitions.map((tr, idx) => {
                const blkB = timelineBlocks[idx + 1];
                if (!blkB) return null;
                const centerSec = blkB.startSec + tr.duration_sec * 0.5;
                const centerPct = Math.max(7, Math.min(93, (centerSec / totalSec) * 100));
                const meta = TRANSITION_STYLE_META[tr.style];
                const imp = tr.metrics.ddsp_improvement_pct;
                return (
                  <button
                    key={`${tr.from_id}-${tr.to_id}`}
                    onClick={() => onEditTransition(idx)}
                    style={{ left: `${centerPct}%` }}
                    title={`Editar transição ${tr.from_name} → ${tr.to_name}`}
                    className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#13192a] hover:bg-[#1c253d] border border-violet-400/45 shadow-[0_0_14px_rgba(167,139,250,0.22)] transition z-10 cursor-pointer whitespace-nowrap"
                  >
                    <Sliders className="w-3 h-3 text-violet-300" />
                    <span className="text-[10px] font-mono-studio font-semibold" style={{ color: meta.color }}>
                      {meta.short}
                    </span>
                    <span className="text-[10px] font-mono-studio text-slate-300">{tr.beats}B</span>
                    {imp !== undefined && (
                      <span className="text-[9px] font-mono-studio text-emerald-300">
                        {imp >= 0 ? `+${imp.toFixed(0)}%` : `${imp.toFixed(0)}%`}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Deck B Lane */}
          <div className="flex items-stretch gap-2 h-14">
            <div className="w-14 shrink-0 rounded-lg bg-rose-500/[0.07] border border-rose-400/20 flex flex-col items-center justify-center">
              <span className="text-[9px] font-mono-studio font-bold text-rose-300 tracking-wider">DECK B</span>
              <span className="w-4 h-0.5 rounded-full bg-rose-400/70 mt-1" />
            </div>
            <div className="relative flex-1 rounded-lg bg-rose-500/[0.03] border border-rose-400/[0.08]">
              {timelineBlocks
                .filter((b) => b.deck === 'B')
                .map((b) => {
                  const t = plan.tracks[b.index];
                  const leftPct = (b.startSec / totalSec) * 100;
                  const widthPct = Math.max(8, ((b.endSec - b.startSec) / totalSec) * 100);
                  const selected = t.track_id !== null && t.track_id === selectedTrackId;
                  const cs = camelotStyle(t.key);
                  return (
                    <button
                      key={t.id}
                      onClick={() => t.track_id && onSelectTrack(t.track_id)}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      className={`absolute top-1.5 bottom-1.5 rounded-lg px-2.5 text-left flex flex-col justify-center overflow-hidden transition cursor-pointer ${
                        selected
                          ? 'bg-gradient-to-r from-rose-400/30 to-orange-400/20 border border-rose-300 shadow-[0_0_16px_rgba(251,113,133,0.28)]'
                          : 'bg-gradient-to-r from-rose-500/18 to-orange-500/10 hover:from-rose-500/26 border border-rose-400/30'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="text-[10px] font-mono-studio font-bold text-rose-200">{t.id.toUpperCase()}</span>
                        <span className="text-[11px] font-medium text-white truncate">{t.name}</span>
                      </div>
                      <div className="flex items-center gap-1.5 mt-0.5">
                        <span className="text-[9px] font-mono-studio font-semibold" style={{ color: cs.text }}>
                          {t.key}
                        </span>
                        <span className="text-[9px] font-mono-studio text-slate-300">{t.bpm.toFixed(1)} BPM</span>
                        {t.pitch_shift_semitones !== 0 && (
                          <span className="text-[9px] font-mono-studio text-amber-300">
                            {t.pitch_shift_semitones > 0 ? `+${t.pitch_shift_semitones}` : t.pitch_shift_semitones}st
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Cue Sheet & Reorder Cards */}
      <div className="space-y-1.5">
        {plan.tracks.map((t, idx) => {
          const cs = camelotStyle(t.key);
          const trNext = plan.transitions[idx];
          const isDeckA = idx % 2 === 0;
          return (
            <div key={t.id} className="space-y-1.5">
              <div
                onClick={() => t.track_id && onSelectTrack(t.track_id)}
                className={`flex items-center gap-3 px-3 py-2 rounded-xl border transition cursor-pointer ${
                  t.track_id === selectedTrackId
                    ? 'bg-white/[0.07] border-cyan-400/40'
                    : 'bg-[#0c111c]/80 hover:bg-[#111827] border-white/[0.05]'
                }`}
              >
                <div className="flex flex-col gap-0.5">
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      moveTrack(idx, -1);
                    }}
                    disabled={idx === 0}
                    className="p-0.5 rounded text-slate-500 hover:text-white disabled:opacity-20 cursor-pointer"
                  >
                    <ArrowUp className="w-3 h-3" />
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      moveTrack(idx, 1);
                    }}
                    disabled={idx === plan.tracks.length - 1}
                    className="p-0.5 rounded text-slate-500 hover:text-white disabled:opacity-20 cursor-pointer"
                  >
                    <ArrowDown className="w-3 h-3" />
                  </button>
                </div>

                <span
                  className={`w-7 h-7 rounded-lg flex items-center justify-center text-[11px] font-mono-studio font-bold shrink-0 ${
                    isDeckA
                      ? 'bg-cyan-400/15 text-cyan-200 border border-cyan-400/30'
                      : 'bg-rose-400/15 text-rose-200 border border-rose-400/30'
                  }`}
                >
                  {isDeckA ? 'A' : 'B'}{idx + 1}
                </span>

                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-medium text-white truncate">{t.name}</span>
                    {t.fx.length > 0 && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded text-[9px] font-mono-studio bg-violet-500/20 text-violet-200 border border-violet-400/30">
                        <Zap className="w-2.5 h-2.5" />
                        {t.fx.map((f) => f.kind).join(', ')}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2.5 mt-0.5 text-[10px] font-mono-studio text-slate-400">
                    <span>CUE IN B{t.cue_in}</span>
                    <span>→</span>
                    <span>CUE OUT B{t.cue_out}</span>
                    <span>({formatTime(t.playable_sec)})</span>
                  </div>
                </div>

                <span
                  className="px-2 py-0.5 rounded text-[10px] font-mono-studio font-semibold shrink-0"
                  style={{ backgroundColor: cs.bg, color: cs.text, border: `1px solid ${cs.hex}44` }}
                >
                  {t.key}
                  {t.pitch_shift_semitones !== 0 ? ` (${t.pitch_shift_semitones > 0 ? '+' : ''}${t.pitch_shift_semitones}st)` : ''}
                </span>
                <span className="text-xs font-mono-studio text-slate-200 w-16 text-right shrink-0">
                  {t.bpm.toFixed(1)}
                </span>
              </div>

              {/* Transition connector chip */}
              {trNext && (
                <div className="pl-11 pr-2">
                  <button
                    onClick={() => onEditTransition(idx)}
                    className="w-full flex items-center justify-between gap-2 px-3 py-1.5 rounded-lg bg-gradient-to-r from-violet-500/[0.09] via-cyan-500/[0.06] to-transparent hover:from-violet-500/[0.16] border border-violet-400/20 text-left transition cursor-pointer"
                  >
                    <div className="flex items-center gap-2 text-[11px]">
                      <Sparkles className="w-3 h-3 text-violet-300" />
                      <span
                        className="font-mono-studio font-semibold"
                        style={{ color: TRANSITION_STYLE_META[trNext.style].color }}
                      >
                        {TRANSITION_STYLE_META[trNext.style].title}
                      </span>
                      <span className="font-mono-studio text-slate-400">
                        {trNext.beats} batidas ({trNext.duration_sec.toFixed(1)}s)
                      </span>
                      <span className="text-slate-500">·</span>
                      <span className="font-mono-studio text-slate-300 inline-flex items-center gap-1">
                        {trNext.bpm_a.toFixed(1)} <ArrowRight className="w-2.5 h-2.5" /> {trNext.bpm_b.toFixed(1)} BPM
                      </span>
                      <span className="text-slate-500">·</span>
                      <span className="font-mono-studio text-slate-300">
                        {trNext.key_a} → {trNext.key_b} ({trNext.camelot_relation})
                      </span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {trNext.metrics.ddsp_improvement_pct !== undefined && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px] font-mono-studio">
                          DDSP {trNext.metrics.ddsp_improvement_pct >= 0 ? '+' : ''}
                          {trNext.metrics.ddsp_improvement_pct.toFixed(1)}%
                        </span>
                      )}
                      <span className="text-[10px] text-cyan-300 font-medium">Editar virada →</span>
                    </div>
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

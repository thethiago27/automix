import {
  AudioWaveform,
  FolderPlus,
  Pause,
  Play,
  Plus,
  Sliders,
  Sparkles,
  Wand2,
} from 'lucide-react';
import type {
  MixPlanData,
  PlanTrackEntry,
  RenderResultData,
  TrackSummary,
  TrackWaveformData,
} from '../types/studio';
import { camelotStyle, formatTime } from '../utils/music';
import { SetlistTimeline } from './SetlistTimeline';
import { WaveformCanvas } from './WaveformCanvas';

interface StudioWorkspaceProps {
  tracks: TrackSummary[];
  selectedTrack: TrackSummary | null;
  waveform: TrackWaveformData | null;
  plan: MixPlanData | null;
  lastRender: RenderResultData | null;
  playingUrl: string | null;
  isPlaying: boolean;
  playheadSec: number;
  isBusy: boolean;
  onSelectTrack: (trackId: string) => void;
  onPlayTrackAt: (track: TrackSummary, sec?: number) => void;
  onUpdatePlanTrack: (trackIndex: number, patch: Record<string, unknown>) => Promise<void>;
  onEditTransition: (idx: number) => void;
  onReorderPlan: (order: string[]) => void;
  onOpenFxForTrack: (trackId: string) => void;
  onPickFiles: () => void;
  onPickFolder: () => void;
  onLoadDemo: () => void;
  onOpenAutoMix: () => void;
  onPlayFullMix: () => void;
  onPlayTransitionsPreview: () => void;
  onOpenDiagnostic: () => void;
}

export function StudioWorkspace({
  tracks,
  selectedTrack,
  waveform,
  plan,
  lastRender,
  playingUrl,
  isPlaying,
  playheadSec,
  isBusy,
  onSelectTrack,
  onPlayTrackAt,
  onUpdatePlanTrack,
  onEditTransition,
  onReorderPlan,
  onOpenFxForTrack,
  onPickFiles,
  onPickFolder,
  onLoadDemo,
  onOpenAutoMix,
  onPlayFullMix,
  onPlayTransitionsPreview,
  onOpenDiagnostic,
}: StudioWorkspaceProps) {
  // Empty State Hero
  if (tracks.length === 0) {
    return (
      <div className="h-full flex items-center justify-center p-8 overflow-y-auto">
        <div className="max-w-[660px] w-full studio-panel rounded-3xl p-8 text-center relative overflow-hidden">
          <div className="pointer-events-none absolute -top-24 left-1/2 -translate-x-1/2 w-[380px] h-[200px] bg-gradient-to-b from-cyan-400/20 via-violet-500/15 to-transparent blur-3xl" />

          <div className="relative">
            <div className="mx-auto w-16 h-16 rounded-2xl bg-gradient-to-br from-cyan-400/25 via-violet-500/25 to-rose-400/25 border border-white/15 flex items-center justify-center shadow-[0_0_40px_rgba(34,211,238,0.22)] mb-5">
              <AudioWaveform className="w-8 h-8 text-cyan-300" />
            </div>

            <h1 className="text-2xl font-bold tracking-tight text-white">
              Bem-vindo ao AutoMix <span className="text-cyan-300 font-light">Studio</span>
            </h1>
            <p className="text-sm text-slate-400 max-w-lg mx-auto mt-2 leading-relaxed">
              Analise espectro, tonalidade Camelot e estrutura das suas faixas, otimize transições sem choque de grave via <span className="text-violet-300">PyTorch DDSP</span> e masterize sets prontos para pista.
            </p>

            {/* Studio Engine Chips */}
            <div className="mt-6 grid grid-cols-3 gap-2.5 text-left">
              {[
                { title: 'Isolador LR4 24dB', sub: 'Fase plana 0.00 dB + TPT-SVF', col: 'text-cyan-300' },
                { title: 'DDSP + PolicyNet', sub: 'Curvas contínuas sem bass clash', col: 'text-violet-300' },
                { title: 'TempoRamp R3', sub: 'Kick phase sync sub-ms + EBU R128', col: 'text-rose-300' },
              ].map((c) => (
                <div key={c.title} className="rounded-xl bg-[#0a0f1a]/90 border border-white/[0.06] p-3">
                  <p className={`text-xs font-semibold font-mono-studio ${c.col}`}>{c.title}</p>
                  <p className="text-[11px] text-slate-400 mt-0.5 leading-snug">{c.sub}</p>
                </div>
              ))}
            </div>

            {/* CTAs */}
            <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
              <button
                onClick={onPickFiles}
                disabled={isBusy}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs font-semibold text-[#051018] bg-gradient-to-r from-cyan-300 via-sky-300 to-violet-300 hover:brightness-110 shadow-[0_0_24px_rgba(34,211,238,0.3)] transition cursor-pointer"
              >
                <Plus className="w-4 h-4" /> Importar Músicas
              </button>
              <button
                onClick={onPickFolder}
                disabled={isBusy}
                className="flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-medium text-slate-100 bg-white/[0.06] hover:bg-white/[0.11] border border-white/[0.08] transition cursor-pointer"
              >
                <FolderPlus className="w-4 h-4 text-violet-300" /> Abrir Pasta
              </button>
              <button
                onClick={onLoadDemo}
                disabled={isBusy}
                className="flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-semibold text-emerald-200 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/35 transition cursor-pointer"
              >
                <Sparkles className="w-4 h-4 text-emerald-300" /> Testar com Set Demo (4 faixas)
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Locate selected track inside active MixPlan (if present)
  const planTrackIndex = plan && selectedTrack
    ? plan.tracks.findIndex((pt) => pt.track_id === selectedTrack.track_id)
    : -1;
  const planEntry: PlanTrackEntry | null = planTrackIndex >= 0 && plan ? plan.tracks[planTrackIndex] : null;

  const trackUrl = selectedTrack ? `/api/audio/track/${encodeURIComponent(selectedTrack.track_id)}` : null;
  const isSelectedPlaying = isPlaying && playingUrl === trackUrl;
  const activePlayhead = playingUrl === trackUrl ? playheadSec : null;
  const cs = selectedTrack ? camelotStyle(selectedTrack.key) : null;

  return (
    <div className="h-full overflow-y-auto p-5 space-y-4">
      {/* Deck Inspector & RGB Waveform */}
      {selectedTrack && (
        <section className="studio-panel rounded-2xl p-4 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <button
                onClick={() => onPlayTrackAt(selectedTrack)}
                className={`w-10 h-10 shrink-0 rounded-xl flex items-center justify-center transition cursor-pointer ${
                  isSelectedPlaying
                    ? 'bg-cyan-400 text-[#051018] shadow-[0_0_20px_rgba(34,211,238,0.55)]'
                    : 'bg-white/[0.08] hover:bg-cyan-400/25 text-white border border-white/10'
                }`}
              >
                {isSelectedPlaying ? (
                  <Pause className="w-4 h-4 fill-current" />
                ) : (
                  <Play className="w-4 h-4 fill-current ml-0.5" />
                )}
              </button>

              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-semibold text-white truncate">{selectedTrack.name}</h2>
                  {planEntry && (
                    <span className="px-2 py-0.5 rounded-md text-[10px] font-mono-studio font-bold bg-cyan-400/20 text-cyan-200 border border-cyan-400/35">
                      SET #{planTrackIndex + 1}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2.5 mt-0.5 text-xs font-mono-studio text-slate-400 flex-wrap">
                  {cs && (
                    <span
                      className="px-1.5 py-0.2 rounded font-semibold"
                      style={{ backgroundColor: cs.bg, color: cs.text }}
                    >
                      {selectedTrack.key} ({selectedTrack.key_short})
                    </span>
                  )}
                  <span className="text-slate-200">{selectedTrack.bpm.toFixed(2)} BPM</span>
                  <span>·</span>
                  <span>{formatTime(selectedTrack.duration)}</span>
                  <span>·</span>
                  <span>{selectedTrack.lufs.toFixed(1)} LUFS</span>
                  <span>·</span>
                  <span>TP {selectedTrack.true_peak_db.toFixed(1)} dB</span>
                  {selectedTrack.drop !== null && (
                    <>
                      <span>·</span>
                      <span className="text-amber-300">DROP B{selectedTrack.drop}</span>
                    </>
                  )}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <div className="hidden xl:flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-[#0a0f1a] border border-white/[0.06] text-[10px] font-mono-studio text-slate-400">
                <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-rose-400" /> Low</span>
                <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-cyan-300" /> Mid</span>
                <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-sky-100" /> High</span>
              </div>
              <button
                onClick={() => onOpenFxForTrack(selectedTrack.track_id)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium text-violet-200 bg-violet-500/15 hover:bg-violet-500/25 border border-violet-400/30 transition cursor-pointer"
              >
                <Wand2 className="w-3.5 h-3.5" /> Abrir no FX Lab
              </button>
            </div>
          </div>

          {/* 3-Band RGB Waveform */}
          {waveform ? (
            <WaveformCanvas
              data={waveform}
              cueIn={planEntry?.cue_in}
              cueOut={planEntry?.cue_out}
              fxSpecs={planEntry?.fx ?? []}
              playheadSec={activePlayhead}
              height={186}
              onSeekSec={(sec) => onPlayTrackAt(selectedTrack, sec)}
              onChangeCues={
                planEntry
                  ? (cIn, cOut) => {
                      void onUpdatePlanTrack(planTrackIndex, { cue_in: cIn, cue_out: cOut });
                    }
                  : undefined
              }
            />
          ) : (
            <div className="h-[186px] rounded-xl bg-[#090d16] border border-white/[0.06] flex items-center justify-center text-xs text-slate-500 font-mono-studio">
              Calculando waveform RGB 3-bandas (LR4)...
            </div>
          )}

          {/* Plan Track Cue & Trim Strip */}
          {planEntry && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex flex-wrap items-center gap-3 text-xs font-mono-studio">
                <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-cyan-500/10 border border-cyan-400/25">
                  <span className="text-[10px] text-cyan-300">CUE IN</span>
                  <button
                    onClick={() => void onUpdatePlanTrack(planTrackIndex, { cue_in: Math.max(0, planEntry.cue_in - 4) })}
                    className="px-1.5 rounded bg-white/[0.06] hover:bg-white/[0.15] text-slate-200 cursor-pointer"
                  >
                    -4
                  </button>
                  <span className="text-white font-semibold w-9 text-center">B{planEntry.cue_in}</span>
                  <button
                    onClick={() => void onUpdatePlanTrack(planTrackIndex, { cue_in: Math.min(planEntry.cue_out - 8, planEntry.cue_in + 4) })}
                    className="px-1.5 rounded bg-white/[0.06] hover:bg-white/[0.15] text-slate-200 cursor-pointer"
                  >
                    +4
                  </button>
                </div>

                <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-rose-500/10 border border-rose-400/25">
                  <span className="text-[10px] text-rose-300">CUE OUT</span>
                  <button
                    onClick={() => void onUpdatePlanTrack(planTrackIndex, { cue_out: Math.max(planEntry.cue_in + 8, planEntry.cue_out - 4) })}
                    className="px-1.5 rounded bg-white/[0.06] hover:bg-white/[0.15] text-slate-200 cursor-pointer"
                  >
                    -4
                  </button>
                  <span className="text-white font-semibold w-9 text-center">B{planEntry.cue_out}</span>
                  <button
                    onClick={() => void onUpdatePlanTrack(planTrackIndex, { cue_out: Math.min(selectedTrack.beats_count - 1, planEntry.cue_out + 4) })}
                    className="px-1.5 rounded bg-white/[0.06] hover:bg-white/[0.15] text-slate-200 cursor-pointer"
                  >
                    +4
                  </button>
                </div>

                <div className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/[0.04] border border-white/[0.07]">
                  <span className="text-[10px] text-slate-400 mr-1">PITCH</span>
                  {[-1, 0, 1].map((st) => (
                    <button
                      key={st}
                      onClick={() => void onUpdatePlanTrack(planTrackIndex, { pitch_shift_semitones: st })}
                      className={`px-2 py-0.5 rounded text-[11px] cursor-pointer ${
                        planEntry.pitch_shift_semitones === st
                          ? 'bg-amber-400/25 text-amber-200 font-bold'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {st > 0 ? `+${st}` : st}st
                    </button>
                  ))}
                </div>
              </div>

              <span className="text-[11px] text-slate-400">
                Dica: arraste as alças <span className="text-cyan-300">IN</span> / <span className="text-rose-300">OUT</span> diretamente na waveform
              </span>
            </div>
          )}
        </section>
      )}

      {/* Setlist Timeline OR AutoMix Callout */}
      {plan ? (
        <SetlistTimeline
          plan={plan}
          selectedTrackId={selectedTrack?.track_id ?? null}
          lastRender={lastRender}
          onSelectTrack={onSelectTrack}
          onEditTransition={onEditTransition}
          onReorder={onReorderPlan}
          onPlayFullMix={onPlayFullMix}
          onPlayTransitionsPreview={onPlayTransitionsPreview}
          onOpenDiagnostic={onOpenDiagnostic}
        />
      ) : (
        <section className="studio-panel rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4 border border-cyan-400/20">
          <div className="flex items-center gap-3.5">
            <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-cyan-400/25 to-violet-500/25 border border-cyan-400/30 flex items-center justify-center">
              <Sliders className="w-5 h-5 text-cyan-300" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                {tracks.length >= 2
                  ? `${tracks.length} faixas prontas para AutoMix AI`
                  : 'Adicione mais 1 música para criar seu AutoMix'}
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                O planejador calcula a ordem harmônica ótima, escolhe os melhores cues e otimiza cada virada com gradiente DDSP.
              </p>
            </div>
          </div>
          <button
            onClick={onOpenAutoMix}
            disabled={tracks.length < 2 || isBusy}
            className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs font-semibold text-[#051018] bg-gradient-to-r from-cyan-300 via-sky-300 to-violet-300 hover:brightness-110 disabled:opacity-35 shadow-[0_0_24px_rgba(34,211,238,0.28)] transition cursor-pointer"
          >
            <Sparkles className="w-4 h-4" /> Gerar Setlist &amp; Transições DDSP
          </button>
        </section>
      )}
    </div>
  );
}

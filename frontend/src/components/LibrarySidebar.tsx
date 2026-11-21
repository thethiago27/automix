import { useRef, useState } from 'react';
import {
  FolderPlus,
  Music2,
  Pause,
  Play,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import type { MixPlanData, TrackSummary } from '../types/studio';
import { camelotStyle, formatTime } from '../utils/music';

interface LibrarySidebarProps {
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  selectedTrackId: string | null;
  playingUrl: string | null;
  isPlaying: boolean;
  isBusy: boolean;
  onSelectTrack: (trackId: string) => void;
  onPlayTrack: (track: TrackSummary) => void;
  onDeleteTrack: (trackId: string) => void;
  onPickFiles: () => void;
  onPickFolder: () => void;
  onUploadFiles: (files: File[]) => void;
  onLoadDemo: () => void;
}

export function LibrarySidebar({
  tracks,
  plan,
  selectedTrackId,
  playingUrl,
  isPlaying,
  isBusy,
  onSelectTrack,
  onPlayTrack,
  onDeleteTrack,
  onPickFiles,
  onPickFolder,
  onUploadFiles,
  onLoadDemo,
}: LibrarySidebarProps) {
  const [query, setQuery] = useState('');
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const planIndexByTrackId = new Map<string, number>();
  plan?.tracks.forEach((pt, idx) => {
    if (pt.track_id) planIndexByTrackId.set(pt.track_id, idx + 1);
  });

  const filtered = tracks.filter((t) => {
    if (!query.trim()) return true;
    const q = query.toLowerCase();
    return (
      t.name.toLowerCase().includes(q) ||
      t.key.toLowerCase().includes(q) ||
      String(Math.round(t.bpm)).includes(q)
    );
  });

  const avgBpm =
    tracks.length > 0 ? tracks.reduce((s, t) => s + t.bpm, 0) / tracks.length : 0;

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length > 0) {
      onUploadFiles(files);
    }
  };

  return (
    <aside
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className={`relative w-[308px] shrink-0 h-full flex flex-col border-r border-white/[0.07] bg-[#0a0e17]/90 transition-colors ${
        dragging ? 'ring-2 ring-inset ring-cyan-400/60 bg-cyan-950/20' : ''
      }`}
    >
      {/* Hidden browser file fallback */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".wav,.mp3,.flac,.m4a,.ogg,.aiff,.aif,audio/*"
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          if (files.length > 0) onUploadFiles(files);
          e.target.value = '';
        }}
      />

      {/* Header */}
      <div className="p-3.5 border-b border-white/[0.06] space-y-2.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Music2 className="w-4 h-4 text-cyan-300" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Biblioteca
            </h2>
            <span className="px-1.5 py-0.5 rounded-md bg-white/[0.06] text-[10px] font-mono-studio text-slate-400">
              {tracks.length}
            </span>
          </div>
          {tracks.length > 0 && (
            <span className="text-[11px] font-mono-studio text-slate-400">
              Ø {avgBpm.toFixed(1)} BPM
            </span>
          )}
        </div>

        {/* Import Action Row */}
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={onPickFiles}
            disabled={isBusy}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg text-xs font-medium bg-white/[0.06] hover:bg-white/[0.11] text-slate-100 border border-white/[0.07] disabled:opacity-40 transition cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5 text-cyan-300" />
            <span>Músicas</span>
          </button>
          <button
            onClick={onPickFolder}
            disabled={isBusy}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg text-xs font-medium bg-white/[0.04] hover:bg-white/[0.09] text-slate-200 border border-white/[0.07] disabled:opacity-40 transition cursor-pointer"
          >
            <FolderPlus className="w-3.5 h-3.5 text-violet-300" />
            <span>Pasta</span>
          </button>
        </div>

        {/* Search */}
        {tracks.length > 0 && (
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filtrar nome, BPM ou Camelot..."
              className="w-full pl-8 pr-3 py-1.5 rounded-lg text-xs bg-[#0e1320] border border-white/[0.07] text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400/50"
            />
          </div>
        )}
      </div>

      {/* Track List */}
      <div className="flex-1 overflow-y-auto p-2.5 space-y-1.5">
        {tracks.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-4 py-8">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-cyan-400/15 to-violet-500/15 border border-white/[0.08] flex items-center justify-center mb-3">
              <Upload className="w-5 h-5 text-cyan-300" />
            </div>
            <p className="text-sm font-medium text-slate-200 mb-1">
              Arraste suas músicas aqui
            </p>
            <p className="text-xs text-slate-400 leading-relaxed mb-4">
              WAV, MP3, FLAC, M4A ou OGG. O AutoMix detecta BPM, Camelot, seções, drops e LUFS automaticamente.
            </p>
            <button
              onClick={onLoadDemo}
              disabled={isBusy}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-3 rounded-xl text-xs font-semibold text-cyan-100 bg-gradient-to-r from-cyan-500/20 via-violet-500/20 to-rose-500/20 hover:from-cyan-500/30 hover:to-rose-500/30 border border-cyan-400/30 transition cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5 text-cyan-300" />
              <span>Criar Set Demo (4 faixas)</span>
            </button>
          </div>
        ) : (
          filtered.map((track) => {
            const selected = selectedTrackId === track.track_id;
            const cStyle = camelotStyle(track.key);
            const setPos = planIndexByTrackId.get(track.track_id);
            const trackAudioUrl = `/api/audio/track/${encodeURIComponent(track.track_id)}`;
            const activePlaying = isPlaying && playingUrl === trackAudioUrl;

            return (
              <div
                key={track.track_id}
                onClick={() => onSelectTrack(track.track_id)}
                className={`group relative rounded-xl p-2.5 border transition-all cursor-pointer ${
                  selected
                    ? 'bg-gradient-to-r from-cyan-400/[0.11] to-violet-400/[0.07] border-cyan-400/40 shadow-[0_0_18px_rgba(34,211,238,0.12)]'
                    : 'bg-[#0f1421]/80 hover:bg-[#141b2c] border-white/[0.05] hover:border-white/[0.1]'
                }`}
              >
                <div className="flex items-start gap-2.5">
                  {/* Play/Pause mini button */}
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onPlayTrack(track);
                    }}
                    title={activePlaying ? 'Pausar' : 'Ouvir faixa'}
                    className={`mt-0.5 w-7 h-7 shrink-0 rounded-lg flex items-center justify-center transition cursor-pointer ${
                      activePlaying
                        ? 'bg-cyan-400 text-[#061018] shadow-[0_0_12px_rgba(34,211,238,0.65)]'
                        : 'bg-white/[0.06] text-slate-300 hover:bg-cyan-400/20 hover:text-cyan-200'
                    }`}
                  >
                    {activePlaying ? (
                      <Pause className="w-3.5 h-3.5 fill-current" />
                    ) : (
                      <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
                    )}
                  </button>

                  {/* Info */}
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-1.5">
                      <p className="text-xs font-medium text-slate-100 truncate">
                        {track.name}
                      </p>
                      {setPos !== undefined && (
                        <span
                          className={`shrink-0 px-1.5 py-0.2 rounded text-[9px] font-mono-studio font-semibold ${
                            setPos % 2 === 1
                              ? 'bg-cyan-400/20 text-cyan-200 border border-cyan-400/30'
                              : 'bg-rose-400/20 text-rose-200 border border-rose-400/30'
                          }`}
                        >
                          T{setPos}
                        </span>
                      )}
                    </div>

                    <div className="mt-1.5 flex items-center gap-1.5 flex-wrap">
                      <span
                        className="px-1.5 py-0.5 rounded text-[10px] font-mono-studio font-semibold"
                        style={{
                          backgroundColor: cStyle.bg,
                          color: cStyle.text,
                          border: `1px solid ${cStyle.hex}44`,
                        }}
                      >
                        {track.key}
                      </span>
                      <span className="text-[11px] font-mono-studio text-slate-300">
                        {track.bpm.toFixed(1)} <span className="text-slate-500">BPM</span>
                      </span>
                      <span className="text-[10px] font-mono-studio text-slate-500">
                        {formatTime(track.duration)}
                      </span>
                      <span className="text-[10px] font-mono-studio text-slate-500 ml-auto">
                        {track.lufs.toFixed(1)} <span className="opacity-70">LUFS</span>
                      </span>
                    </div>

                    {/* Energy & vocal bars */}
                    <div className="mt-2 flex items-center gap-2">
                      <div className="flex-1 h-1 rounded-full bg-white/[0.06] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-violet-400 to-rose-400"
                          style={{ width: `${Math.round(track.mean_energy * 100)}%` }}
                        />
                      </div>
                      <span className="text-[9px] font-mono-studio text-slate-500 uppercase">
                        E {Math.round(track.mean_energy * 100)}%
                      </span>
                    </div>
                  </div>
                </div>

                {/* Delete hover */}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteTrack(track.track_id);
                  }}
                  title="Remover da biblioteca"
                  className="opacity-0 group-hover:opacity-100 absolute top-2 right-2 p-1 rounded-md text-slate-500 hover:text-rose-300 hover:bg-rose-500/15 transition cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            );
          })
        )}
      </div>

      {/* Footer quick demo trigger when library has tracks */}
      {tracks.length > 0 && (
        <div className="p-2.5 border-t border-white/[0.06] flex items-center justify-between gap-2">
          <button
            onClick={onLoadDemo}
            disabled={isBusy}
            className="flex-1 flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg text-[11px] font-medium text-slate-300 bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.06] transition cursor-pointer"
          >
            <Sparkles className="w-3 h-3 text-violet-300" />
            <span>+ Pack Demo</span>
          </button>
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={isBusy}
            title="Upload via navegador"
            className="py-1.5 px-2.5 rounded-lg text-[11px] text-slate-400 hover:text-slate-200 bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.06] transition cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Drag overlay */}
      {dragging && (
        <div className="absolute inset-0 bg-[#07090e]/85 backdrop-blur-sm flex flex-col items-center justify-center pointer-events-none z-20">
          <Upload className="w-8 h-8 text-cyan-300 mb-2 animate-bounce" />
          <p className="text-sm font-semibold text-cyan-200">Solte os arquivos de áudio</p>
        </div>
      )}
    </aside>
  );
}

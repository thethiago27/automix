import { useMemo, useState } from 'react';
import { Compass, Play, Sparkles } from 'lucide-react';
import type { MixPlanData, TrackSummary } from '../types/studio';
import { CAMELOT_COLORS, CAMELOT_KEYS_MAP, camelotStyle, parseCamelotNumber } from '../utils/music';

interface CamelotWheelProps {
  tracks: TrackSummary[];
  plan: MixPlanData | null;
  onSelectTrack: (trackId: string) => void;
  onPlayTrack: (track: TrackSummary) => void;
}

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function describeArcSector(
  cx: number,
  cy: number,
  rInner: number,
  rOuter: number,
  startDeg: number,
  endDeg: number
): string {
  const p1 = polarToCartesian(cx, cy, rOuter, endDeg);
  const p2 = polarToCartesian(cx, cy, rOuter, startDeg);
  const p3 = polarToCartesian(cx, cy, rInner, startDeg);
  const p4 = polarToCartesian(cx, cy, rInner, endDeg);
  const largeArc = endDeg - startDeg <= 180 ? '0' : '1';
  return [
    `M ${p1.x} ${p1.y}`,
    `A ${rOuter} ${rOuter} 0 ${largeArc} 0 ${p2.x} ${p2.y}`,
    `L ${p3.x} ${p3.y}`,
    `A ${rInner} ${rInner} 0 ${largeArc} 1 ${p4.x} ${p4.y}`,
    'Z',
  ].join(' ');
}

function isHarmonicNeighbor(selectedKey: string, candidateKey: string): string | null {
  if (selectedKey === candidateKey) return 'Mesma tonalidade (100%)';
  const n1 = parseCamelotNumber(selectedKey);
  const l1 = selectedKey.slice(-1).toUpperCase();
  const n2 = parseCamelotNumber(candidateKey);
  const l2 = candidateKey.slice(-1).toUpperCase();

  let diff = (n2 - n1) % 12;
  if (diff > 6) diff -= 12;
  if (diff < -5) diff += 12;

  if (diff === 0 && l1 !== l2) return 'Relativa Maior/Menor (94%)';
  if (Math.abs(diff) === 1 && l1 === l2) return 'Quinta Adjacente ±1 (92%)';
  if (diff === 2 && l1 === l2) return 'Energy Boost +2 (80%)';
  if (Math.abs(diff) === 1 && l1 !== l2) return 'Diagonal (76%)';
  return null;
}

export function CamelotWheel({ tracks, plan, onSelectTrack, onPlayTrack }: CamelotWheelProps) {
  const [selectedKey, setSelectedKey] = useState<string>(() => {
    if (plan?.tracks[0]) return plan.tracks[0].key;
    if (tracks[0]) return tracks[0].key;
    return '8A';
  });

  const tracksByKey = useMemo(() => {
    const map = new Map<string, TrackSummary[]>();
    for (const t of tracks) {
      const list = map.get(t.key) ?? [];
      list.push(t);
      map.set(t.key, list);
    }
    return map;
  }, [tracks]);

  const cx = 250;
  const cy = 250;

  const planNodePositions = useMemo(() => {
    if (!plan) return [];
    // Agrupa faixas que compartilham a mesma tonalidade para espalhá-las suavemente no arco
    const groups = new Map<string, number[]>();
    plan.tracks.forEach((t, idx) => {
      const list = groups.get(t.key) ?? [];
      list.push(idx);
      groups.set(t.key, list);
    });
    return plan.tracks.map((t, idx) => {
      const num = parseCamelotNumber(t.key);
      const letter = t.key.slice(-1).toUpperCase();
      const siblings = groups.get(t.key) ?? [idx];
      const rank = siblings.indexOf(idx);
      const spreadDeg = siblings.length > 1 ? (rank - (siblings.length - 1) / 2) * 11 : 0;
      const angle = (num - 1) * 30 + spreadDeg;
      const r = letter === 'A' ? 132 : 194;
      return polarToCartesian(cx, cy, r, angle);
    });
  }, [plan]);

  // Harmonic matches for selectedKey
  const matchingTracks = useMemo(() => {
    return tracks
      .map((t) => ({ track: t, rel: isHarmonicNeighbor(selectedKey, t.key) }))
      .filter((x): x is { track: TrackSummary; rel: string } => x.rel !== null);
  }, [tracks, selectedKey]);

  return (
    <div className="h-full overflow-y-auto p-5">
      <div className="grid grid-cols-12 gap-5 max-w-[1360px] mx-auto">
        {/* SVG Camelot Wheel */}
        <div className="col-span-12 lg:col-span-7 studio-panel rounded-2xl p-5 flex flex-col items-center">
          <div className="w-full flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Compass className="w-4 h-4 text-cyan-300" />
              <h3 className="text-sm font-semibold text-white">Roda de Camelot Interativa</h3>
            </div>
            <span className="text-[11px] font-mono-studio text-slate-400">
              Anel Interno: Menor (A) · Externo: Maior (B)
            </span>
          </div>

          <svg viewBox="0 0 500 500" className="w-full max-w-[500px] h-auto select-none">
            <defs>
              <marker id="camelot-arrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffffff" />
              </marker>
            </defs>

            {/* Outer & Inner 12 slices */}
            {Array.from({ length: 12 }, (_, idx) => {
              const num = idx + 1;
              const startDeg = idx * 30 - 14.2;
              const endDeg = idx * 30 + 14.2;
              const col = CAMELOT_COLORS[num];

              return (['B', 'A'] as const).map((letter) => {
                const code = `${num}${letter}`;
                const rInner = letter === 'A' ? 88 : 158;
                const rOuter = letter === 'A' ? 154 : 224;
                const d = describeArcSector(cx, cy, rInner, rOuter, startDeg, endDeg);
                const labelPos = polarToCartesian(cx, cy, (rInner + rOuter) / 2, idx * 30);

                const isSelected = selectedKey === code;
                const neighborRel = isHarmonicNeighbor(selectedKey, code);
                const count = tracksByKey.get(code)?.length ?? 0;

                const fillOpacity = isSelected ? 0.58 : neighborRel ? 0.30 : count > 0 ? 0.22 : 0.08;
                const strokeOpacity = isSelected ? 1 : neighborRel ? 0.65 : count > 0 ? 0.45 : 0.14;

                return (
                  <g
                    key={code}
                    onClick={() => setSelectedKey(code)}
                    className="cursor-pointer transition-opacity"
                  >
                    <path
                      d={d}
                      fill={col.hex}
                      fillOpacity={fillOpacity}
                      stroke={col.hex}
                      strokeOpacity={strokeOpacity}
                      strokeWidth={isSelected ? 2.4 : 1.1}
                    />
                    <text
                      x={labelPos.x}
                      y={labelPos.y - 4}
                      textAnchor="middle"
                      fill={isSelected || count > 0 ? '#ffffff' : col.text}
                      fontSize={letter === 'A' ? '12' : '13'}
                      fontWeight="700"
                      className="font-mono-studio pointer-events-none"
                    >
                      {code}
                    </text>
                    <text
                      x={labelPos.x}
                      y={labelPos.y + 10}
                      textAnchor="middle"
                      fill="rgba(226,232,240,0.72)"
                      fontSize="9.5"
                      className="font-mono-studio pointer-events-none"
                    >
                      {CAMELOT_KEYS_MAP[code]}
                    </text>

                    {/* Track count badge on outer edge */}
                    {count > 0 && (() => {
                      const bp = polarToCartesian(cx, cy, rOuter - 11, idx * 30 + 9);
                      return (
                        <g transform={`translate(${bp.x}, ${bp.y})`}>
                          <circle r="7.5" fill="#090d16" stroke={col.hex} strokeWidth="1.3" />
                          <text
                            textAnchor="middle"
                            y="3"
                            fill="#ffffff"
                            fontSize="8.5"
                            fontWeight="700"
                            className="font-mono-studio"
                          >
                            {count}
                          </text>
                        </g>
                      );
                    })()}
                  </g>
                );
              });
            })}

            {/* Setlist Harmonic Trajectory Overlay */}
            {plan && plan.tracks.length >= 2 && (
              <g className="pointer-events-none">
                {plan.tracks.slice(0, -1).map((tA, idx) => {
                  const tB = plan.tracks[idx + 1];
                  const p1 = planNodePositions[idx];
                  const p2 = planNodePositions[idx + 1];
                  if (!p1 || !p2) return null;
                  const midX = (p1.x + p2.x) * 0.5 * 0.76 + cx * 0.24;
                  const midY = (p1.y + p2.y) * 0.5 * 0.76 + cy * 0.24;
                  return (
                    <path
                      key={`${tA.id}-${tB.id}`}
                      d={`M ${p1.x} ${p1.y} Q ${midX} ${midY} ${p2.x} ${p2.y}`}
                      fill="none"
                      stroke="#ffffff"
                      strokeOpacity="0.82"
                      strokeWidth="2"
                      strokeDasharray="5 4"
                      markerEnd="url(#camelot-arrow)"
                    />
                  );
                })}
                {plan.tracks.map((t, idx) => {
                  const p = planNodePositions[idx];
                  if (!p) return null;
                  return (
                    <g key={`node-${t.id}`} transform={`translate(${p.x}, ${p.y})`}>
                      <circle r="10.5" fill={idx % 2 === 0 ? '#22d3ee' : '#fb7185'} stroke="#07090e" strokeWidth="2" />
                      <text textAnchor="middle" y="3.5" fill="#07090e" fontSize="9.5" fontWeight="800" className="font-mono-studio">
                        {idx + 1}
                      </text>
                    </g>
                  );
                })}
              </g>
            )}

            {/* Center Hub */}
            <circle cx={cx} cy={cy} r="72" fill="#090d16" stroke="rgba(255,255,255,0.1)" strokeWidth="1.5" />
            <text x={cx} y={cy - 14} textAnchor="middle" fill={camelotStyle(selectedKey).text} fontSize="26" fontWeight="800" className="font-mono-studio">
              {selectedKey}
            </text>
            <text x={cx} y={cy + 6} textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="600">
              {CAMELOT_KEYS_MAP[selectedKey]}
            </text>
            <text x={cx} y={cy + 24} textAnchor="middle" fill="#64748b" fontSize="9.5" className="font-mono-studio">
              {matchingTracks.length} compatível(is)
            </text>
          </svg>
        </div>

        {/* Right Side Panel: Harmonic Matches & Setlist Flow */}
        <div className="col-span-12 lg:col-span-5 space-y-4">
          <div className="studio-panel rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h4 className="text-sm font-semibold text-white">
                  Faixas Compatíveis com <span style={{ color: camelotStyle(selectedKey).text }}>{selectedKey} ({CAMELOT_KEYS_MAP[selectedKey]})</span>
                </h4>
                <p className="text-[11px] text-slate-400">
                  Clique em qualquer setor da roda para explorar harmonia e energy boosts
                </p>
              </div>
            </div>

            {matchingTracks.length === 0 ? (
              <div className="rounded-xl bg-[#0a0e18] border border-white/[0.05] p-5 text-center text-xs text-slate-400">
                Nenhuma faixa da biblioteca está nos setores harmônicos vizinhos de {selectedKey}.
              </div>
            ) : (
              <div className="space-y-2 max-h-[300px] overflow-y-auto pr-1">
                {matchingTracks.map(({ track, rel }) => {
                  const cs = camelotStyle(track.key);
                  return (
                    <div
                      key={track.track_id}
                      onClick={() => onSelectTrack(track.track_id)}
                      className="flex items-center gap-3 p-2.5 rounded-xl bg-[#0b101b] hover:bg-[#121a2b] border border-white/[0.06] cursor-pointer transition"
                    >
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onPlayTrack(track);
                        }}
                        className="w-7 h-7 rounded-lg bg-white/[0.06] hover:bg-cyan-400/20 text-slate-200 flex items-center justify-center shrink-0 cursor-pointer"
                      >
                        <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
                      </button>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium text-white truncate">{track.name}</p>
                        <p className="text-[10px] text-emerald-300/90 mt-0.5">{rel}</p>
                      </div>
                      <span
                        className="px-2 py-0.5 rounded text-[10px] font-mono-studio font-bold"
                        style={{ backgroundColor: cs.bg, color: cs.text }}
                      >
                        {track.key}
                      </span>
                      <span className="text-[11px] font-mono-studio text-slate-300">{track.bpm.toFixed(1)}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Active Setlist Harmonic Journey */}
          <div className="studio-panel rounded-2xl p-4 space-y-3">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-violet-300" />
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Trajetória Harmônica do Set Atual
              </h4>
            </div>
            {plan && plan.tracks.length > 0 ? (
              <div className="space-y-1.5">
                {plan.tracks.map((t, idx) => {
                  const cs = camelotStyle(t.key);
                  const trNext = plan.transitions[idx];
                  return (
                    <div key={t.id} className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#0a0f1a] border border-white/[0.05]">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className={`w-5 h-5 rounded-full text-[10px] font-mono-studio font-bold flex items-center justify-center shrink-0 ${
                            idx % 2 === 0 ? 'bg-cyan-400 text-[#051018]' : 'bg-rose-400 text-[#18050b]'
                          }`}
                        >
                          {idx + 1}
                        </span>
                        <span className="text-xs text-slate-100 truncate">{t.name}</span>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <span className="px-1.5 py-0.5 rounded text-[10px] font-mono-studio font-bold" style={{ background: cs.bg, color: cs.text }}>
                          {t.key}
                        </span>
                        {t.pitch_shift_semitones !== 0 && (
                          <span className="text-[10px] font-mono-studio text-amber-300">
                            {t.pitch_shift_semitones > 0 ? `+${t.pitch_shift_semitones}` : t.pitch_shift_semitones}st
                          </span>
                        )}
                        {trNext && (
                          <span className="text-[10px] font-mono-studio text-emerald-300">
                            → {Math.round(trNext.camelot_score * 100)}%
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-xs text-slate-400">
                Gere um AutoMix para visualizar o caminho harmônico desenhado sobre a Roda de Camelot.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

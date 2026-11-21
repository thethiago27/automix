import { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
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
  if (selectedKey === candidateKey) return 'Mesmo tom';
  const n1 = parseCamelotNumber(selectedKey);
  const l1 = selectedKey.slice(-1).toUpperCase();
  const n2 = parseCamelotNumber(candidateKey);
  const l2 = candidateKey.slice(-1).toUpperCase();

  let diff = (n2 - n1) % 12;
  if (diff > 6) diff -= 12;
  if (diff < -5) diff += 12;

  if (diff === 0 && l1 !== l2) return 'Relativo maior/menor';
  if (Math.abs(diff) === 1 && l1 === l2) return 'Tom vizinho';
  if (diff === 2 && l1 === l2) return 'Sobe a energia (+2)';
  if (Math.abs(diff) === 1 && l1 !== l2) return 'Diagonal, combina com cuidado';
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
    <div className="h-full overflow-y-auto">
      <div className="max-w-[1200px] mx-auto p-6">
        <div className="mb-6">
          <span className="text-[10px] font-mono-studio font-semibold uppercase tracking-widest text-accent">
            Harmonic Mixing
          </span>
          <h1 className="text-xl font-semibold text-fg tracking-[-0.02em] mt-0.5">Roda de Camelot</h1>
          <p className="text-[13px] text-muted mt-0.5 max-w-[70ch]">
            Músicas em tons vizinhos na roda de Camelot soam perfeitas juntas. Clique num setor para inspecionar faixas compatíveis e ouvir no Deck DJ.
          </p>
        </div>
      <div className="grid grid-cols-12 gap-6">
        {/* Roda de Camelot */}
        <div className="col-span-12 lg:col-span-7 studio-panel rounded-xl p-5 flex flex-col items-center">
          <p className="w-full text-xs text-subtle mb-3">Anel interno: tons menores (A) · anel externo: tons maiores (B)</p>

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
                          <circle r="7.5" fill="#11141b" stroke={col.hex} strokeWidth="1.3" />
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
                      <circle r="10.5" fill="#eceff5" stroke="#0a0c11" strokeWidth="2" />
                      <text textAnchor="middle" y="3.5" fill="#0a0c11" fontSize="9.5" fontWeight="800" className="font-mono-studio">
                        {idx + 1}
                      </text>
                    </g>
                  );
                })}
              </g>
            )}

            {/* Center Hub */}
            <circle cx={cx} cy={cy} r="72" fill="#11141b" stroke="rgba(255,255,255,0.1)" strokeWidth="1.5" />
            <text x={cx} y={cy - 14} textAnchor="middle" fill={camelotStyle(selectedKey).text} fontSize="26" fontWeight="800" className="font-mono-studio">
              {selectedKey}
            </text>
            <text x={cx} y={cy + 6} textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="600">
              {CAMELOT_KEYS_MAP[selectedKey]}
            </text>
            <text x={cx} y={cy + 24} textAnchor="middle" fill="#a6aebd" fontSize="10">
              {matchingTracks.length} {matchingTracks.length === 1 ? 'música combina' : 'músicas combinam'}
            </text>
          </svg>
        </div>

        {/* Right Side Panel: Harmonic Matches & Setlist Flow */}
        <div className="col-span-12 lg:col-span-5 space-y-4">
          <section className="studio-panel rounded-xl p-5 space-y-3">
            <h2 className="text-base font-semibold text-fg">
              Combinam com {selectedKey} <span className="font-normal text-muted">({CAMELOT_KEYS_MAP[selectedKey]})</span>
            </h2>

            {matchingTracks.length === 0 ? (
              <p className="text-[13px] text-subtle">Nenhuma música sua está num tom que combina com {selectedKey}.</p>
            ) : (
              <ul className="divide-y divide-line max-h-[320px] overflow-y-auto">
                {matchingTracks.map(({ track, rel }) => {
                  const cs = camelotStyle(track.key);
                  return (
                    <li key={track.track_id} className="flex items-center gap-3 py-2">
                      <button
                        type="button"
                        onClick={() => onPlayTrack(track)}
                        aria-label={`Ouvir ${track.name}`}
                        title={`Ouvir ${track.name}`}
                        className="w-8 h-8 rounded-lg text-muted hover:text-fg hover:bg-raised flex items-center justify-center shrink-0 cursor-pointer"
                      >
                        <Play className="w-4 h-4 fill-current" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onSelectTrack(track.track_id)}
                        title="Ver no mix"
                        className="min-w-0 flex-1 text-left cursor-pointer"
                      >
                        <span className="block text-[13px] text-fg truncate">{track.name}</span>
                        <span className="block text-xs text-subtle">{rel}</span>
                      </button>
                      <span className="text-[13px] tabular-nums" style={{ color: cs.text }}>
                        {track.key}
                      </span>
                      <span className="w-16 text-right text-[13px] text-muted tabular-nums whitespace-nowrap">{track.bpm.toFixed(0)} BPM</span>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          <section className="studio-panel rounded-xl p-5 space-y-3">
            <h2 className="text-base font-semibold text-fg">Caminho do mix</h2>
            {plan && plan.tracks.length > 0 ? (
              <ol className="divide-y divide-line">
                {plan.tracks.map((t, idx) => {
                  const cs = camelotStyle(t.key);
                  const trNext = plan.transitions[idx];
                  return (
                    <li key={t.id} className="flex items-center justify-between gap-3 py-2">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="w-6 h-6 rounded-full bg-hover text-muted text-xs font-semibold tabular-nums flex items-center justify-center shrink-0">
                          {idx + 1}
                        </span>
                        <span className="text-[13px] text-fg truncate">{t.name}</span>
                      </div>
                      <div className="flex items-center gap-3 shrink-0 text-[13px] tabular-nums">
                        <span style={{ color: cs.text }}>
                          {t.key}
                          {t.pitch_shift_semitones !== 0 &&
                            ` (${t.pitch_shift_semitones > 0 ? '+' : '−'}${Math.abs(t.pitch_shift_semitones)})`}
                        </span>
                        {trNext && (
                          <span className="w-24 text-right text-subtle" title="Compatibilidade de tom com a próxima música">
                            combina {Math.round(trNext.camelot_score * 100)}%
                          </span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            ) : (
              <p className="text-[13px] text-subtle">Crie o mix para ver o caminho dele desenhado na roda.</p>
            )}
          </section>
        </div>
      </div>
      </div>
    </div>
  );
}

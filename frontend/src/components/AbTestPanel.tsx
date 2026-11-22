import { useEffect, useState } from 'react';
import { Ear, Play } from 'lucide-react';
import type { AbTestClip, AbTestData, AbVoteResult, ListeningScore } from '../types/studio';
import { Button } from './ui';

type Slot = 'a' | 'b';
type Choice = Slot | 'same';

interface AbTestPanelProps {
  index: number;
  resetKey?: string;
  hasModel: boolean;
  isBusy: boolean;
  onRun: (idx: number) => Promise<AbTestData | null>;
  onPlay: (slot: Slot, clip: AbTestClip, idx: number) => void;
  onVote: (testId: string, choice: Choice) => Promise<AbVoteResult | null>;
}

const WHO: Record<'rule' | 'net', string> = { rule: 'a regra fixa', net: 'o modelo' };

function scoreText(score: ListeningScore | null) {
  if (!score || score.total === 0) return null;
  return `Com este modelo até agora: modelo ${score.net_wins}, regra fixa ${score.rule_wins}, empates ${score.ties}.`;
}

/**
 * Teste de escuta às cegas: o servidor prepara a transição com o estilo da regra fixa e com o do modelo,
 * sorteia qual é A e qual é B, e só revela depois do voto. É a forma de decidir se o modelo vale a pena:
 * a concordância com a revisão da IA não serve, porque a IA segue as regras do próprio sistema.
 */
export function AbTestPanel({ index, resetKey, hasModel, isBusy, onRun, onPlay, onVote }: AbTestPanelProps) {
  const [test, setTest] = useState<AbTestData | null>(null);
  const [result, setResult] = useState<AbVoteResult | null>(null);
  const [heard, setHeard] = useState<Record<Slot, boolean>>({ a: false, b: false });
  const [preparing, setPreparing] = useState(false);
  const [voting, setVoting] = useState(false);

  useEffect(() => {
    setTest(null);
    setResult(null);
    setHeard({ a: false, b: false });
  }, [resetKey]);

  const prepare = async () => {
    setPreparing(true);
    setResult(null);
    setHeard({ a: false, b: false });
    try {
      setTest(await onRun(index));
    } finally {
      setPreparing(false);
    }
  };

  const play = (slot: Slot) => {
    if (!test || test.same_style) return;
    setHeard((h) => ({ ...h, [slot]: true }));
    onPlay(slot, test[slot], index);
  };

  const vote = async (choice: Choice) => {
    if (!test || test.same_style) return;
    setVoting(true);
    try {
      const res = await onVote(test.test_id, choice);
      if (res) setResult(res);
    } finally {
      setVoting(false);
    }
  };

  const ready = test !== null && !test.same_style && result === null;
  const bothHeard = heard.a && heard.b;

  return (
    <section aria-labelledby={`ab-${index}`} className="studio-panel rounded-xl p-4 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 id={`ab-${index}`} className="text-[13px] font-semibold text-fg flex items-center gap-1.5">
            <Ear className="w-3.5 h-3.5 text-fx" aria-hidden />
            Comparar às cegas: regra fixa ou modelo
          </h3>
          <p className="mt-1 text-xs text-muted max-w-[60ch] leading-snug">
            {hasModel
              ? 'Você ouve as duas versões desta transição sem saber qual é qual e escolhe a melhor. Os votos mostram se vale usar o modelo.'
              : 'Escolha um modelo treinado em Modelo de IA para comparar com a regra fixa.'}
          </p>
        </div>
        <Button
          variant="secondary"
          onClick={() => void prepare()}
          loading={preparing}
          disabled={!hasModel || isBusy}
          icon={<Ear className="w-4 h-4" />}
        >
          {preparing ? 'Preparando…' : result || test ? 'Comparar de novo' : 'Preparar comparação'}
        </Button>
      </div>

      {test?.same_style && (
        <p className="text-[13px] text-muted">
          A regra fixa e o modelo escolhem <span className="text-fg">{test.style_title}</span> aqui: não há o que comparar.
        </p>
      )}

      {ready && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2">
            {(['a', 'b'] as Slot[]).map((slot) => (
              <Button
                key={slot}
                variant={heard[slot] ? 'secondary' : 'primary'}
                onClick={() => play(slot)}
                icon={<Play className="w-4 h-4 fill-current" />}
              >
                Ouvir {slot.toUpperCase()}
              </Button>
            ))}
          </div>
          <div>
            <p className="text-xs text-muted mb-1.5">
              {bothHeard ? 'Qual soa melhor?' : 'Ouça as duas para votar.'}
            </p>
            <div className="grid grid-cols-3 gap-2">
              <Button size="sm" variant="secondary" disabled={!bothHeard} loading={voting} onClick={() => void vote('a')}>
                A soa melhor
              </Button>
              <Button size="sm" variant="secondary" disabled={!bothHeard} loading={voting} onClick={() => void vote('b')}>
                B soa melhor
              </Button>
              <Button size="sm" variant="ghost" disabled={!bothHeard} loading={voting} onClick={() => void vote('same')}>
                Tanto faz
              </Button>
            </div>
          </div>
        </div>
      )}

      {result && (
        <div className="rounded-lg border border-line px-3 py-2.5 space-y-1" role="status">
          <p className="text-[13px] text-fg">
            {result.winner === 'tie'
              ? 'Empate registrado.'
              : `Você preferiu ${WHO[result.winner]}.`}
          </p>
          <p className="text-xs text-muted">
            A era {WHO[result.a_is]} ({result.a_is === 'rule' ? result.rule_style_title : result.net_style_title}); B era{' '}
            {WHO[result.b_is]} ({result.b_is === 'rule' ? result.rule_style_title : result.net_style_title}).
          </p>
          {scoreText(result.listening_tests.model) && (
            <p className="text-xs text-subtle tabular-nums">{scoreText(result.listening_tests.model)}</p>
          )}
        </div>
      )}
    </section>
  );
}

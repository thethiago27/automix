# automix

**AutoMix DJ automático em Python** que analisa o espectro, a harmonia e a estrutura das músicas, aplica efeitos DJ sincronizados ao BPM e cria transições suaves usando **Engenharia de Som (DSP)**, **Matemática Musical** e **Machine Learning (DDSP + PyTorch)**.

Inspirado na arquitetura limpa e declarativa do [`thethiago27/reelbeat`](https://github.com/thethiago27/reelbeat): em vez de uma caixa-preta fechada, o `automix` analisa as faixas, gera um **roteiro editável em YAML (`mix.yaml`)** indexado em batidas e renderiza o set masterizado — além de gerar prévias rápidas das viradas com painel espectral em PNG.

```bash
automix auto musicas/ --render set_final.wav --preview
```

---

## O que ele faz

- **Análise espectral, rítmica e harmônica (`automix analyze`)**:
  - Grade de batidas e **downbeats** (compassos 4/4 e frases musicais) via `beat_this` (Transformer SOTA) ou `librosa` + inferência harmônica/grave de compasso;
  - Tonalidade musical por cromagrama CQT + ensemble **Sha'ath / Krumhansl-Schmuckler / Temperley**, mapeada na **Roda de Camelot (`1A–12A`, `1B–12B`)**;
  - Segmentação estrutural via **Matriz de Auto-Similaridade (SSM) + Novidade de Foote (Kernel Xadrez Gaussiano)** detectando *intro, verse, buildup, drop, breakdown, outro*, impactos, *risers* e candidatos ótimos de `cue_in` / `cue_out`;
  - Medição de loudness **ITU-R BS.1770-4 / EBU R128 (LUFS)** e **True Peak (dBTP)** com oversampling 4×.
- **Sequenciamento inteligente do setlist**:
  - Modela a playlist como um grafo ponderado (BPM incluindo *half/double-time*, distância Camelot + *pitch-shift* transparente $\pm 1$ semitom, similaridade timbral e arco de energia desejado) e resolve o caminho ótimo exato (**Held-Karp DP** para até 12 faixas; **2-opt** para bibliotecas maiores).
- **Transições automáticas com Machine Learning (DDSP + Rede Neural)**:
  - **Differentiable DJ Mixer em PyTorch**: otimiza por gradiente (zero-shot, funciona imediatamente em qualquer par de músicas!) as curvas contínuas de fader, EQ 3 bandas e filtro minimizando uma **função de perda psicoacústica** (continuidade de loudness, **zero choque de grave / Bass Swap**, **zero choque vocal**, mascaramento espectral ponderado pela distância harmônica **Tonnetz** e suavidade dos faders).
  - **`TransitionPolicyNet` (`1D-ResNet + BiGRU`)**: rede neural treinável (`automix train`) em modo *self-supervised* diretamente através do mixer diferenciável para classificar estilos de transição e prever curvas em milissegundos.
  - **Suporte a Stems (`drums`, `bass`, `vocals`, `other`)**: integra `demucs-mlx` (nativo Apple Silicon M4), `demucs` (PyTorch) e um separador DSP aditivo exato como fallback offline.
- **Revisão e Correção Automática com LLM (`automix review` / `--review`)**:
  - Agente revisor construído com o **Google Antigravity SDK (`google-antigravity`)** conectando diretamente à API do **Google Gemini** (`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.8-flash`);
  - A chave `GEMINI_API_KEY` (Google AI Studio) pode ser salva localmente pela interface ou CLI (`~/.automix/secrets.json`, permissão `0o600`), sem precisar reconfigurar variáveis de ambiente a cada sessão;
  - Todo output completo do LLM (raciocínio, respostas, chamadas/retornos de ferramentas, logs e resumo) é salvo automaticamente em `reviews/` (`.json` + `.md`) para conferência posterior pela interface ou editor;
  - Audita o roteiro gerado (choque de graves, choque vocal, compatibilidade Camelot/Tonnetz, alinhamento de compassos/frases, duração solo, coerência estilo ↔ FX e arco de energia);
  - Usa ferramentas reais de estúdio DJ (`ToolWithSchema`) para ajustar estilos, ativar stems, alinhar cues/pitch, reordenar o setlist, **re-otimizar as curvas DDSP** automaticamente, **auditar fisicamente o áudio DSP renderizado** (dips/surges de volume, pico `<250 Hz`, sync de kick e coerência de emendas) e **ouvir diretamente o áudio das transições** via entrada multimodal `types.Audio` (`--audio-listen` / `--review-audio-listen`), revertendo qualquer tentativa que não melhore o resultado.
  - **Ensina a rede neural**: as transições de revisões que não pioraram a nota (e terminaram com nota ≥ 70) viram exemplos de treino da `TransitionPolicyNet`, com o estilo final escolhido pela revisão como rótulo. Sem elas, a rede só aprende a imitar a regra fixa do planner; com elas, o treino mede (por validação cruzada por par de músicas, com intervalo de confiança) se a rede concorda com a revisão mais do que a regra fixa. Cada troca de estilo registra qual problema da auditoria estava aberto: as trocas "forçadas por bandeira" (a IA aplicou a regra do próprio prompt, ex.: graves batendo → `bass_swap`) ficam fora do treino por padrão (`--include-flag-forced` para incluir). No AutoMix Studio isso é automático e compartilhado entre projetos (`~/.automix/training/reviewed_transitions.jsonl`); na CLI, use `--training-data`.
  - **Não sobrescreve suas edições**: a revisão trabalha numa cópia do mix; se você mudar o mix enquanto ela roda, o resultado fica guardado como revisão pendente para você decidir. As edições da interface mandam a versão do mix (`If-Match`) e são recusadas (412) se ele mudou no meio. Qualquer tarefa longa pode ser cancelada.
  - **Regra × modelo se decide de ouvido**: na tela de cada transição, o teste às cegas toca a versão da regra fixa e a do modelo em ordem sorteada e guarda o seu voto.
- **Criar o mix com o motor ou com a IA (`--planner llm` / "Quem monta o mix" no Criar Mix)**:
  - **Motor AutoMix** (padrão): o sequenciador, o seletor de trechos e a regra + modelo embutido decidem tudo, rápido e sem internet;
  - **IA**: o LLM escolhe a ordem das músicas e, em cada transição, onde a música sai, onde a próxima entra, a duração e o estilo — mas **só entre os pontos alinhados ao compasso que o motor calcula** (`list_transition_options`). Com `--review-audio-listen` (ou **Escuta real** no Criar Mix), o Gemini também ouve trechos reais das músicas (`types.Audio`), pode pré-ouvir opções candidatas de transição (`preview_transition_option`) antes de enviar e confere de ouvido as viradas finais na revisão. O envio é conferido pelo mesmo laço do planner em modo rascunho (sem DDSP), que aponta o que não cabe com as opções viáveis mais próximas. O motor executa as escolhas (pitch, loops, stems, FX do estilo, curvas DDSP, rampas, cortes) e a revisão faz o ajuste final sem reordenar. Se a IA não terminar, o motor completa as transições que faltarem e o plano diz quais;
  - A IA vê, em cada opção, o estilo que o AutoMix escolheria ali (com o que ele aprendeu com você) e não vê a ordem do motor. Onde ela discorda, a escolha final vira um sinal fraco (peso 0,5, como as revisões) para o modelo embutido (`source: "llm_compose"` em `reviewed_transitions.jsonl`). A composição inteira (escolhas e transcrição) vai para `reviews/` junto com a revisão.
- **Workspace de projetos no AutoMix Studio (`automix gui`)**:
  - Cada set é tratado como um **projeto persistente** (`project.json`, `mix.yaml`, uploads, renders, prévias, efeitos e cache de waveforms) salvo automaticamente a cada alteração;
  - Ao reabrir o app, o último projeto ativo volta exatamente de onde você parou — com seletor rápido na barra superior para criar, trocar, duplicar, renomear ou abrir qualquer pasta do disco como projeto (`automix gui --project "Sunset Set"` ou `automix gui pasta_do_projeto/`).
- **Engenharia de Som (DSP) de estúdio**:
  - **Beatmatching com rampa contínua de BPM (`TempoRamp`)**: integração analítica exata de fase (curva linear e S-curve via substituição de Weierstrass com duração exata $T = 60N/\sqrt{B_0 B_1}$) + Rubber Band R3 (`pedalboard.time_stretch`) + **alinhamento sub-milissegundo do kick** via correlação cruzada `< 150 Hz`;
  - **Isolador EQ de 3 bandas Linkwitz-Riley LR4 (24 dB/oitava) + compensação All-Pass**: reconstrução plana de $0.00\text{ dB}$ de 20 Hz a 20 kHz sem *comb filtering*;
  - **Filtro ressonante DJ Color FX (Cytomic TPT-SVF)** compilado em JIT (`numba`): incondicionalmente estável mesmo em varreduras rápidas de frequência;
  - **Biblioteca de efeitos DJ sincronizados ao BPM (`automix fx`)**: `filter_sweep`, `echo_out` (delay ping-pong filtrado), `reverb_wash`, `beat_repeat` (stutter progressivo em build-ups), `vinyl_brake` (parada de toca-discos com interpolação cúbica), `flanger` e `eq_kill`;
  - **Master Bus**: normalização EBU R128 + **Limiter True-Peak 4× oversampled** com *look-ahead* em `-1.0 dBTP`.

---

## Instalação

Requer **Python 3.12+** (recomendado com [`uv`](https://docs.astral.sh/uv/)) e `ffmpeg` opcional para exportar MP3/M4A. Para revisão automática com LLM, configure sua chave do [Google AI Studio](https://aistudio.google.com/app/api-keys) para o Google Antigravity SDK:

```bash
export GEMINI_API_KEY="sua_chave_gemini"
```

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev,gui]"

# Opcional — modelos neurais SOTA (Beat This! + HTDemucs nativo no Apple Silicon):
uv pip install -e ".[sota]"

# Compilar o aplicativo desktop nativo macOS (SwiftUI + AVAudioEngine):
cd macos/AutoMixStudio && swift build -c release
```

---

## Comandos

| Comando | O que faz |
|---|---|
| `automix analyze musicas/` | Analisa BPM, Camelot, LUFS, drop, seções e salva `<faixa>.analysis.json` |
| `automix auto musicas/ --review --render --preview` | Sequencia, otimiza com DDSP, **revisa e corrige com Google Gemini (Antigravity SDK)** e renderiza |
| `automix auto musicas/ --planner llm` | **A IA monta o mix** (ordem, pontos, durações e estilos entre as opções do motor); o motor executa e a revisão ajusta |
| `automix review mix.yaml` | Audita e corrige automaticamente um `mix.yaml` existente via LLM (use `--audit-only` para auditoria local) |
| `automix render mix.yaml -o set.wav` | Renderiza o set completo masterizado (`.wav`, `.flac`, `.mp3`, `.m4a`) |
| `automix preview mix.yaml` | Gera áudio curto só das viradas (`mix_preview.wav`) + gráfico espectral e curvas (`mix_preview.png`) |
| `automix fx musica.mp3 --effect beat_repeat` | Aplica um efeito DJ sincronizado ao BPM em uma música individual |
| `automix train musicas/ -o policy.pt` | Treina a rede neural `TransitionPolicyNet` via DDSP na sua biblioteca de músicas |
| `automix-gui [projeto_ou_musicas]` | Inicia o servidor FastAPI e abre o app nativo macOS **AutoMix Studio** (`--project <nome_ou_pasta>` ou `--server-only`) |

### Exemplos práticos

```bash
# 1. Criar um automix completo a partir de uma pasta, com arco de energia crescente
automix auto musicas/ --arc ascending --lufs -14.0 -o mix.yaml --render set.wav --preview

# 2. Editar o mix.yaml à mão (trocar estilo, duração em batidas, cues ou FX) e re-renderizar
automix render mix.yaml -o set_editado.mp3

# 3. Adicionar um Echo Out sincronizado (dotted 8th) no compasso final ou Beat Repeat no build-up
automix fx faixa.wav --effect beat_repeat --at 28 --beats 4 -o faixa_buildup.wav
automix fx faixa.wav --effect echo_out --at 60 --beats 8 --subdivision 0.75 -o faixa_echo.wav

# 4. Treinar a rede neural na sua coleção e usar no planejamento
automix train musicas/ --epochs 40 --pairs 512 -o meu_dj.pt
automix auto musicas/ --model meu_dj.pt --render set_neural.wav

# 5. Deixar a IA montar o set (o motor executa) com um pedido criativo
automix auto musicas/ --planner llm --review-instructions "começar calmo e terminar no pico" --render set_ia.wav

# 6. Guardar as transições aprovadas pela revisão com LLM e treinar com elas
automix auto musicas/ --review --training-data revisadas.jsonl
automix review outro_mix.yaml --training-data revisadas.jsonl
automix train musicas/ --training-data revisadas.jsonl -o meu_dj.pt
```

---

## Arquitetura

Espelhando a separação limpa do `reelbeat`:

| Pasta | Papel |
|---|---|
| `src/automix/domain/` | Regras puras e matemática (zero I/O): `BeatGrid`, `TempoRamp`, Roda de Camelot/Tonnetz, `TrackAnalysis`, `MixPlan` |
| `src/automix/dsp/` | Engenharia de som pura: LR4+APF 3 bandas, Cytomic TPT-SVF (`numba`), Rubber Band time-map, Beat-Synced FX, EBU R128 + Limiter True-Peak 4× |
| `src/automix/analysis/` | Análise espectral, `beat_this`/`librosa`, SSM + Novidade de Foote, estimativa tonal e separação de stems (`demucs-mlx`/`demucs`/DSP) |
| `src/automix/ml/` | PyTorch `DifferentiableDJMixer`, `PsychoacousticMixLoss`, otimizador DDSP zero-shot, `TransitionPolicyNet` e trainer *self-supervised* |
| `src/automix/planner/` | Sequenciador em grafo (Held-Karp / 2-opt), seletor de pares `(cue_out, cue_in)` e `AutoMixPlanner` |
| `src/automix/reviewer/` | Auditor determinístico + Agente Revisor LLM via `google-antigravity` (Google Gemini direto) com ferramentas DJ reais |
| `src/automix/render/` | Renderizador multi-faixa com micro-crossfades de emenda, prévia das viradas e painel diagnóstico PNG |
| `src/automix/io/` | Serialização JSON/YAML |
| `src/automix/gui/` | AutoMix Studio API & Launcher: servidor FastAPI, streaming de áudio Range, waveforms RGB 3-bandas e launcher do app nativo macOS (`automix-gui`) |
| `macos/AutoMixStudio/` | Aplicativo desktop nativo macOS (Swift 6 + SwiftUI + AppKit + `AVAudioEngine` dual-deck com crossfader A/B e EQ 3 bandas) |
| `src/automix/cli.py` | Interface CLI |

---

## Desenvolvimento e Testes

```bash
ruff check src tests
pytest -v
```

Os testes verificam invariantes matemáticos e acústicos reais:
- Integral analítica e inversibilidade exata de `TempoRamp` (`constant`, `linear`, `s_curve`) contra quadratura numérica (`1e-8`);
- Resposta plana de magnitude (`< 0.01 dB` de 20 Hz a 20 kHz) do Isolador LR4 + All-Pass;
- Estabilidade incondicional do Cytomic TPT-SVF sob modulação extrema de cutoff e Q alto;
- Reconstrução aditiva exata dos stems DSP (`< 1e-5`);
- Redução efetiva de *bass clash* e perda psicoacústica pelo otimizador DDSP vs *equal-power*;
- Pipeline ponta a ponta completo via CLI com auditoria de LUFS e True Peak.

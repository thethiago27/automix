# Documento de Requisitos da Correção (Bugfix)

## Introduction

Uma revisão do backend Python do automix (`src/automix`: CLI `automix`, servidor do AutoMix Studio e pacotes de núcleo) encontrou oito bugs. Juntos, eles ferem regras do produto: nunca perder edições nem arquivos do usuário, mostrar na interface só mensagens pt-BR simples e gravar só dados de treino honestos. Os bugs 1 a 6 foram reproduzidos e os bugs 7 e 8 foram confirmados pela leitura do código. Alguns cenários secundários dos bugs reproduzidos também vêm da leitura do código: POST `/api/plan/load` em 1.4, a resposta 200 para `stem_mode` inválido em 1.6, a subpasta do projeto em 1.11 e o upload interrompido em 1.25. Este documento descreve, para cada bug, o comportamento atual, o comportamento esperado e o que precisa continuar igual.

| # | Bug | Condição do bug | Impacto |
|---|-----|-----------------|---------|
| 1 | Perfil DDSP do mashup com proporção percussiva negativa | Transição com `stem_mode: vocal_mashup_a` e perfil de A com mais de 4 batidas | Um valor fora de [0, 1] entra na otimização DDSP e um teste falha |
| 2 | `tempo_ramp`, `stem_mode` e `energy_arc` inválidos são aceitos e gravados | Valor fora do vocabulário vindo da API, do editor de YAML, de um `mix.yaml` ou do código | Com `tempo_ramp` inválido, o estúdio responde 500 em toda leitura, mesmo depois de reiniciar. `stem_mode` e `energy_arc` inválidos viram o padrão em silêncio |
| 3 | "Salvar como…" e `automix review -o` gravam caminhos relativos quebrados | YAML gravado numa pasta diferente da pasta base do plano | O arquivo salvo não acha as músicas, abri-lo estraga o plano do projeto e `review -o … --render` falha depois da revisão LLM |
| 4 | Edições inválidas respondem 500 em vez de 400 | Payload de edição de música, transição ou FX com valor fora do domínio, campo ausente ou tipo errado, ou reordenação que cria uma transição maior que a música | O app recebe "Internal Server Error" em vez de uma mensagem pt-BR |
| 5 | `automix gui` sempre quebra | Qualquer chamada de `automix gui` | O comando falha com `TypeError` antes de iniciar o servidor |
| 6 | `automix analyze --duration N` envenena o cache de análise | `--duration N` menor que a duração da música, sem `-o` | A análise parcial é reaproveitada como a da música inteira |
| 7 | Exemplos de treino do "Criar com IA" ignoram a queda da nota geral | Revisão de ajuste do mix composto pela IA que baixou a nota geral | Entram no treino exemplos de uma revisão que piorou o mix |
| 8 | Upload sobrescreve um arquivo de mesmo nome | Upload com nome que já existe em `uploads/` (ou repetido na mesma requisição) e conteúdo diferente | A música original se perde e os mixes passam a tocar outra música |

Termos usados neste documento:

- **O sistema**: o backend Python (CLI `automix`, `automix-gui` e o servidor da API do AutoMix Studio).
- **Pasta base do plano**: a pasta a partir da qual os caminhos relativos de `file` e `analysis` são resolvidos. Na CLI é a pasta do YAML. No estúdio é a pasta do projeto, ou a subpasta de onde o plano foi aberto quando o arquivo está dentro do projeto.
- **Sem mudar nada**: o plano em memória, a versão e o ETag do plano, a pilha de desfazer, o `mix.yaml` e o `project.json` ficam como estavam antes do pedido.
- **Vocabulários**: `tempo_ramp` aceita `constant`, `linear` e `s_curve`. `stem_mode` aceita `none`, `vocal_duck_a`, `vocal_bridge_a`, `drum_swap` e `vocal_mashup_a`. `energy_arc` aceita `warmup_peak_cooldown`, `ascending`, `club_peak`, `chill` e `keep_order`.

Observações de escopo:

- Bug 1: o teste `tests/test_mashup.py::test_ddsp_profile_of_mashup_mutes_b_vocal_until_the_last_bar` falhava na investigação. A árvore de trabalho atual já tem uma alteração não commitada, em andamento, que faz esse teste passar. O item continua no escopo para garantir a propriedade e evitar regressão.
- O app Swift (`macos/AutoMixStudio`) não precisa mudar: as rotas, os campos JSON e os valores dos vocabulários continuam os mesmos.
- Caches de análise parciais gravados antes da correção não são detectados. Rodar `automix analyze` de novo sem `--duration` os substitui.

## Bug Analysis

### Current Behavior (Defect)

O que acontece hoje quando cada condição de bug ocorre.

**Bug 1: perfil DDSP do mashup**

1.1 WHEN o perfil DDSP de uma transição com `stem_mode: vocal_mashup_a` é montado e o perfil de A tem mais de 4 batidas THEN o sistema gera, nas batidas depois do primeiro compasso, um `percussive_ratio` de A levemente negativo (`-2.4041263e-08` na batida 5, porque cos(π/2) em float32 vale `-4.37e-08`), fora do domínio [0, 1], e o teste `tests/test_mashup.py::test_ddsp_profile_of_mashup_mutes_b_vocal_until_the_last_bar` falha

**Bug 2: vocabulários de transição e do master sem validação**

1.2 WHEN um `TransitionSpec` é criado com `tempo_ramp` ou `stem_mode` fora do vocabulário, ou um `MasterConfig` é criado com `energy_arc` fora do vocabulário THEN o sistema aceita o valor sem erro, porque o domínio só confere `style` e `beats` da transição e `mix_mode` e `creativity` do master

1.3 WHEN PUT `/api/plan/transitions/{idx}` recebe um `tempo_ramp` inválido (por exemplo `{"tempo_ramp": "banana"}`) THEN o sistema confirma a edição (o plano em memória, a pilha de desfazer e o `mix.yaml` do projeto passam a conter `banana`), responde HTTP 500 logo depois e, a partir daí, GET `/api/state` também responde 500

1.4 WHEN PUT `/api/plan/yaml` (editor de YAML) ou POST `/api/plan/load` recebe um plano com `tempo_ramp` inválido (por exemplo o erro de digitação `tempo_ramp: scurve`) THEN o sistema aceita e grava o plano e deixa o estúdio respondendo 500 do mesmo jeito que em 1.3

1.5 WHEN o estúdio é reiniciado com um `mix.yaml` de projeto que contém um `tempo_ramp` inválido THEN o sistema continua respondendo 500 em GET `/api/state`, e só um novo PUT `/api/plan/yaml` com o YAML corrigido recupera o projeto

1.6 WHEN um plano chega com `stem_mode` inválido (por PUT `/api/plan/transitions/{idx}`, pelo editor de YAML ou num `mix.yaml` lido pela CLI) THEN o sistema aceita e grava o valor (a API responde 200), e o render e o otimizador DDSP o tratam em silêncio como `none`

1.7 WHEN a CLI recebe um `mix.yaml` com `tempo_ramp` inválido (por exemplo `automix render mix.yaml`) THEN o sistema carrega o plano sem erro e só falha mais tarde, no meio do render da transição

1.8 WHEN um `mix.yaml` (no `master`) ou um pedido POST `/api/plan/auto` traz `energy_arc` inválido THEN o sistema aceita e grava o valor no plano, e o sequenciamento e a auditoria o tratam em silêncio como `warmup_peak_cooldown`

**Bug 3: caminhos ao salvar fora da pasta base**

1.9 WHEN o usuário salva o mix numa pasta diferente da pasta base do plano ("Salvar como…" no app, que chama POST `/api/plan/save` com `path`) THEN o sistema grava o arquivo com os caminhos relativos à pasta base, sem reescrevê-los (por exemplo `file: uploads/a.wav` em `<tmp>/Desktop/meu_set.yaml`), e esses caminhos não existem a partir da pasta do arquivo

1.10 WHEN esse arquivo é aberto depois com POST `/api/plan/load` THEN o sistema resolve as músicas para caminhos que não existem (por exemplo `<tmp>/Desktop/uploads/a.wav`) e troca o plano do projeto por essa versão, gravando os caminhos errados, já absolutos, no `mix.yaml` do projeto (o plano anterior sobra só na pilha de desfazer)

1.11 WHEN a pasta base do plano é uma subpasta do projeto (plano aberto de `<projeto>/sets/x.yaml`) e o usuário salva o mix com POST `/api/plan/save`, com ou sem `path` THEN o sistema também regrava `<projeto>/mix.yaml` com caminhos relativos à subpasta e passa a usá-lo como arquivo do plano, e ao reabrir o projeto as músicas não são encontradas

1.12 WHEN `automix review plano.yaml -o <outra_pasta>/revisado.yaml` grava o plano revisado THEN o sistema mantém os caminhos relativos à pasta de `plano.yaml`, que ficam quebrados a partir de `<outra_pasta>`

1.13 WHEN o mesmo comando usa `--render` ou `--preview` THEN o sistema procura as músicas a partir de `<outra_pasta>` e falha com `FileNotFoundError` depois de já ter rodado a revisão LLM e gravado o YAML quebrado

**Bug 4: edições inválidas respondem 500**

1.14 WHEN PUT `/api/plan/tracks/{track_index}` recebe `fx`, `loops` ou `cuts` inválidos (efeito `kind: banana`, loop com `repeats: 1`, corte com `end_beat` menor que `start_beat` ou corte sem `end_beat`) THEN o sistema responde HTTP 500 "Internal Server Error"

1.15 WHEN PUT `/api/plan/transitions/{idx}` recebe um `style` desconhecido (por exemplo `banana`), `fx_out` ou `fx_in` com efeito desconhecido, `loop_a` ou `loop_b` inválido (por exemplo `repeats: 1`) ou `curves` incompletas (por exemplo `{"u": [0, 1]}`) THEN o sistema responde HTTP 500

1.16 WHEN POST `/api/plan/reorder` cria um par novo de músicas e uma delas tem menos de 4 batidas úteis (por exemplo a ordem `["t1", "t3", "t2"]` com uma música de 3 batidas) THEN o sistema responde HTTP 500, porque a transição nova recebe 4 batidas e não cabe na música

1.17 WHEN POST `/api/fx/apply-to-plan` ou POST `/api/fx/export` recebe um `kind` desconhecido THEN o sistema responde HTTP 500, enquanto POST `/api/fx/preview` já responde 400 no mesmo caso

**Bug 5: `automix gui`**

1.18 WHEN o usuário roda `automix gui`, com ou sem argumentos (por exemplo `AUTOMIX_HOME=/tmp/x automix gui --no-open --port 8799`) THEN o sistema sempre falha com `TypeError: launch_gui() got an unexpected keyword argument 'browser'`, mostra o traceback e sai com código 1 sem iniciar o servidor

1.19 WHEN o usuário consulta a ajuda de `automix gui` ou usa a opção `--browser` THEN o sistema descreve `--browser` como "abre no navegador em vez da janela desktop nativa", mas a interface web não existe mais (o app agora é nativo, em Swift), e a ajuda do comando, de `--no-open` e de `--debug` e a docstring do módulo da CLI também falam de navegador e DevTools

**Bug 6: cache de análise parcial**

1.20 WHEN `automix analyze faixa.wav --duration N` roda com N menor que a duração da música e sem `-o` THEN o sistema grava a análise parcial como o cache canônico `faixa.analysis.json`, com a impressão digital (tamanho, data e SHA-1) do arquivo inteiro

1.21 WHEN essa música é usada depois por `automix auto`, pela importação no estúdio, pela abertura de um projeto ou pelo render THEN o sistema reaproveita a análise parcial como se fosse a da música inteira (por exemplo, um WAV de 40 s analisado com `--duration 10` volta com `duration=10.0`, 20 batidas e a última batida em 9,7 s)

**Bug 7: treino do "Criar com IA"**

1.22 WHEN a revisão de ajuste de um mix composto pela IA ("Criar com IA" no estúdio, via POST `/api/plan/auto` com `planner: "llm"`, ou `automix auto --planner llm --training-data ARQUIVO` na CLI) termina com a nota geral do mix menor que a de antes do ajuste THEN o sistema grava mesmo assim, como exemplos de treino, as transições que individualmente terminaram com nota de pelo menos 70 e não pioraram

**Bug 8: upload com nome repetido**

1.23 WHEN POST `/api/tracks/upload` recebe um arquivo com o mesmo nome de outro que já está em `uploads/` e com conteúdo diferente THEN o sistema sobrescreve o arquivo existente sem aviso, a biblioteca e os mixes que apontavam para `uploads/<nome>` passam a tocar outra música e o áudio original se perde

1.24 WHEN uma mesma requisição de upload traz dois arquivos de áudio com o mesmo nome e conteúdos diferentes THEN o sistema fica só com o último e analisa o mesmo caminho duas vezes

1.25 WHEN a gravação de um upload é interrompida no meio (erro de disco ou processo encerrado) THEN o sistema pode deixar em `uploads/` um arquivo truncado com o nome final

### Expected Behavior (Correct)

O que deve acontecer nas mesmas condições. Cada cláusula 2.N corrige a cláusula 1.N.

**Bug 1: perfil DDSP do mashup**

2.1 WHEN o perfil DDSP de uma transição com `stem_mode: vocal_mashup_a` é montado THEN o sistema SHALL manter todo ganho por batida aplicado aos perfis de A e de B no intervalo [0, 1], com a parte instrumental de A exatamente 0 (nunca negativa) depois do primeiro compasso, de modo que `percussive_ratio` e `vocal_activity` de saída fiquem em [0, 1] sempre que os de entrada estiverem, e o teste `tests/test_mashup.py::test_ddsp_profile_of_mashup_mutes_b_vocal_until_the_last_bar` SHALL passar

**Bug 2: vocabulários de transição e do master sem validação**

2.2 WHEN um `TransitionSpec` ou um `MasterConfig` é criado com `tempo_ramp`, `stem_mode` ou `energy_arc` fora do vocabulário THEN o sistema SHALL recusar a criação com um `ValueError` em pt-BR que cite o campo, o valor recebido e as opções válidas, para que a CLI, o estúdio, o revisor e o compositor sigam a mesma regra

2.3 WHEN PUT `/api/plan/transitions/{idx}` recebe `tempo_ramp` ou `stem_mode` fora do vocabulário THEN o sistema SHALL responder HTTP 400 com `detail` em pt-BR no padrão das edições inválidas ("Essa mudança deixaria o mix inválido. Detalhe: …"), citando o valor recusado e as opções válidas, sem mudar nada

2.4 WHEN PUT `/api/plan/yaml` ou POST `/api/plan/load` recebe um plano com `tempo_ramp`, `stem_mode` ou `energy_arc` inválido THEN o sistema SHALL responder HTTP 400 com a mensagem atual de cada endpoint ("O mix.yaml tem um erro: …" ou "Não foi possível ler o arquivo: …") seguida do motivo em pt-BR, sem gravar nada e mantendo o plano atual

2.5 WHEN o estúdio abre um projeto cujo `mix.yaml` já contém um valor inválido (gravado antes da correção) THEN o sistema SHALL abrir sem erro 500 (GET `/api/state` responde 200), tratando o arquivo como um mix que não pôde ser lido, como já faz hoje com um `mix.yaml` corrompido

2.6 WHEN um plano chega com `stem_mode` inválido por qualquer caminho (API, editor de YAML ou `mix.yaml`) THEN o sistema SHALL recusá-lo como descrito em 2.2, 2.3, 2.4 e 2.7, e SHALL NOT trocá-lo em silêncio por `none`

2.7 WHEN a CLI recebe um `mix.yaml` com `tempo_ramp`, `stem_mode` ou `energy_arc` inválido (`automix render`, `automix preview` ou `automix review`) THEN o sistema SHALL recusar o plano na leitura, antes de carregar áudio ou chamar o LLM, mostrando `erro: …` com o motivo em pt-BR e saindo com código 1

2.8 WHEN um `mix.yaml` ou um pedido POST `/api/plan/auto` traz `energy_arc` inválido THEN o sistema SHALL recusar o `mix.yaml` na leitura (como em 2.4 e 2.7), e POST `/api/plan/auto` SHALL responder HTTP 400 com mensagem pt-BR simples antes de iniciar a tarefa, sem gravar plano

**Bug 3: caminhos ao salvar fora da pasta base**

2.9 WHEN o mix é salvo numa pasta diferente da pasta base do plano (POST `/api/plan/save` com `path`) THEN o sistema SHALL gravar cada `file` e cada `analysis` de modo que, a partir da pasta do próprio arquivo, apontem para os mesmos arquivos que o plano do projeto usa: caminho relativo quando o arquivo referenciado fica dentro da pasta de destino e caminho absoluto quando fica fora

2.10 WHEN um arquivo salvo como em 2.9 é aberto (POST `/api/plan/load`, `automix-gui --plan` ou `automix render`) THEN o sistema SHALL encontrar as mesmas músicas e análises do plano original, e o plano do projeto SHALL continuar apontando para arquivos que existem

2.11 WHEN a pasta base do plano é uma subpasta do projeto e o usuário salva o mix com POST `/api/plan/save`, com ou sem `path` THEN o sistema SHALL gravar `<projeto>/mix.yaml` com caminhos que resolvem a partir da pasta do projeto, e ao reabrir o projeto todas as músicas SHALL ser encontradas

2.12 WHEN `automix review plano.yaml -o <outra_pasta>/revisado.yaml` grava o plano revisado THEN o sistema SHALL aplicar a regra de 2.9 em relação a `<outra_pasta>`

2.13 WHEN o mesmo comando usa `--render` ou `--preview` THEN o sistema SHALL renderizar a partir das músicas certas, sem `FileNotFoundError`

**Bug 4: edições inválidas respondem 500**

2.14 WHEN PUT `/api/plan/tracks/{track_index}` recebe `fx`, `loops` ou `cuts` inválidos, inclusive com campo obrigatório ausente ou valor de tipo errado THEN o sistema SHALL responder HTTP 400 com `detail` em pt-BR simples no padrão "Essa mudança deixaria o mix inválido. Detalhe: …", sem mudar nada

2.15 WHEN PUT `/api/plan/transitions/{idx}` recebe `style`, `fx_out`, `fx_in`, `loop_a`, `loop_b` ou `curves` inválidos, inclusive com campo obrigatório ausente ou valor de tipo errado THEN o sistema SHALL responder HTTP 400 no mesmo padrão, sem mudar nada

2.16 WHEN POST `/api/plan/reorder` produziria uma transição que não cabe numa das músicas THEN o sistema SHALL responder HTTP 400 com `detail` em pt-BR simples, sem mudar nada

2.17 WHEN POST `/api/fx/apply-to-plan` ou POST `/api/fx/export` recebe um `kind` desconhecido THEN o sistema SHALL responder HTTP 400 com a mesma mensagem que POST `/api/fx/preview` usa ("Efeito desconhecido: …"), sem mudar o plano e sem gravar arquivo

**Bug 5: `automix gui`**

2.18 WHEN o usuário roda `automix gui [entradas] [--project] [--plan] [--workspace] [--host] [--port] [--no-open] [--debug]` THEN o sistema SHALL iniciar o AutoMix Studio como `automix-gui` faz com as mesmas opções: o servidor da API mais o app nativo, ou só o servidor, com o endereço impresso, quando houver `--no-open`

2.19 WHEN o usuário passa `--browser` para `automix gui` ou consulta a ajuda do comando THEN o sistema SHALL aceitar `--browser` como opção obsoleta, sem falhar, avisando em pt-BR e iniciando só o servidor (como `--no-open`), e a ajuda de `automix gui` e de suas opções, a docstring do módulo da CLI e o README SHALL descrever o app nativo, sem citar navegador nem DevTools

**Bug 6: cache de análise parcial**

2.20 WHEN `automix analyze` roda com `--duration N` menor que a duração da música e sem `-o` THEN o sistema SHALL mostrar o resumo da análise como hoje, mas SHALL NOT deixar no disco essa análise parcial como um cache válido da música inteira

2.21 WHEN essa música é usada depois por `automix auto`, pela importação no estúdio, pela abertura de um projeto ou pelo render THEN o sistema SHALL usar uma análise da música inteira, analisando de novo se preciso, e SHALL NOT usar a análise parcial

**Bug 7: treino do "Criar com IA"**

2.22 WHEN a revisão de ajuste de um mix composto pela IA termina com a nota geral do mix menor que a de antes do ajuste THEN o sistema SHALL NOT gravar nenhum exemplo de treino dessa composição, como já acontece com as revisões comuns

**Bug 8: upload com nome repetido**

2.23 WHEN POST `/api/tracks/upload` recebe um arquivo com o nome de outro que já está em `uploads/` e com conteúdo diferente THEN o sistema SHALL guardar o arquivo novo com um nome livre (por exemplo `nome (2).wav`, depois `nome (3).wav`), SHALL NOT alterar o arquivo existente, e a música nova SHALL entrar na biblioteca com esse nome

2.24 WHEN uma mesma requisição de upload traz dois arquivos com o mesmo nome e conteúdos diferentes THEN o sistema SHALL guardar e analisar os dois, com nomes distintos

2.25 WHEN a gravação de um upload é interrompida THEN o sistema SHALL NOT deixar um arquivo truncado com o nome final em `uploads/`, porque a gravação SHALL ser atômica (arquivo temporário trocado pelo nome final só no fim)

### Unchanged Behavior (Regression Prevention)

O que precisa continuar igual quando a condição de bug não ocorre.

**Bug 1: perfil DDSP do mashup**

3.1 WHEN o perfil DDSP é montado com `stem_mode` igual a `none`, `vocal_duck_a`, `vocal_bridge_a` ou `drum_swap` THEN o sistema SHALL CONTINUE TO produzir os mesmos perfis de hoje

3.2 WHEN o perfil DDSP é montado com `stem_mode: vocal_mashup_a` THEN o sistema SHALL CONTINUE TO seguir o desenho por compassos dos ganhos do render (`_vocal_mashup_gains`): instrumental em equal-power no 1º compasso, troca seca do grave na batida 4, voz de A até o último compasso e voz de B só no último. Os ganhos do render SHALL CONTINUE TO ser os mesmos de hoje

**Bug 2: vocabulários de transição e do master sem validação**

3.3 WHEN um plano usa só valores válidos de `tempo_ramp`, `stem_mode` e `energy_arc` THEN o sistema SHALL CONTINUE TO carregar, editar, salvar e renderizar esse plano como hoje, e `dump_mixplan` SHALL CONTINUE TO gerar o mesmo YAML, byte a byte

3.4 WHEN um `mix.yaml` omite `tempo_ramp`, `stem_mode` ou `energy_arc` THEN o sistema SHALL CONTINUE TO usar os padrões atuais (`s_curve`, `none` e `warmup_peak_cooldown`)

3.5 WHEN o planner, o compositor ou o revisor criam ou mudam transições THEN o sistema SHALL CONTINUE TO produzir os mesmos planos válidos de hoje, e a ferramenta `update_transition` do revisor SHALL CONTINUE TO recusar valores inválidos com a resposta atual (`{"ok": false, "error": …}`)

3.6 WHEN o app Swift, o prompt e as ferramentas do revisor e a opção `--arc` da CLI usam esses vocabulários THEN o sistema SHALL CONTINUE TO aceitar exatamente os mesmos valores de hoje, sem renomear nem acrescentar nenhum

**Bug 3: caminhos ao salvar fora da pasta base**

3.7 WHEN o destino fica na própria pasta base do plano (POST `/api/plan/save` sem `path` ou com `path` nessa pasta, `automix review` sem `-o` ou com `-o` na mesma pasta) THEN o sistema SHALL CONTINUE TO gravar nesse destino o mesmo YAML de hoje, byte a byte (o caso de `-o` na mesma pasta já é coberto por `tests/test_reviewer.py`)

3.8 WHEN POST `/api/plan/load` abre um arquivo THEN o sistema SHALL CONTINUE TO usar no lugar um arquivo de dentro do projeto e importar para `<projeto>/mix.yaml` uma cópia com caminhos reescritos quando o arquivo vem de fora, com a regra atual de caminhos (relativos dentro do projeto e absolutos fora dele)

3.9 WHEN `automix render`, `automix preview` ou `automix review` leem um plano THEN o sistema SHALL CONTINUE TO resolver os caminhos relativos a partir da pasta do YAML e aceitar caminhos absolutos

**Bug 4: edições inválidas respondem 500**

3.10 WHEN PUT `/api/plan/tracks/{track_index}`, PUT `/api/plan/transitions/{idx}`, POST `/api/plan/reorder`, POST `/api/fx/apply-to-plan` ou POST `/api/fx/export` recebem dados válidos THEN o sistema SHALL CONTINUE TO produzir o mesmo plano, a mesma resposta e os mesmos ajustes automáticos de hoje (encurtar transições vizinhas, descartar cortes que invadem transições, preencher o `at_beat` de loops, ajustar stems, FX e loops ao trocar de estilo e aplicar curvas de template)

3.11 WHEN esses endpoints já têm uma resposta de erro própria THEN o sistema SHALL CONTINUE TO usá-la com a mesma mensagem: 404 de música ou transição que não existe mais, 400 de transição maior que as músicas ("Uma transição de N batidas não cabe nessas músicas…"), 400 de ordem que não bate com o mix, 412 de `If-Match` vencido e 409 de mudança concorrente

3.12 WHEN POST `/api/fx/preview` recebe qualquer pedido THEN o sistema SHALL CONTINUE TO responder como hoje

**Bug 5: `automix gui`**

3.13 WHEN o usuário roda `automix-gui` THEN o sistema SHALL CONTINUE TO aceitar as mesmas opções (inclusive `--server-only` e `--app-binary`) e se comportar como hoje, com os testes atuais de `tests/test_gui_api.py` passando

3.14 WHEN o usuário roda os outros subcomandos de `automix` THEN o sistema SHALL CONTINUE TO se comportar como hoje

**Bug 6: cache de análise parcial**

3.15 WHEN `automix analyze` roda sem `--duration` THEN o sistema SHALL CONTINUE TO gravar o cache ao lado da música como hoje, e esse cache SHALL CONTINUE TO ser reaproveitado depois sem nova análise

3.16 WHEN `automix analyze` recebe uma única música e `-o caminho.json` THEN o sistema SHALL CONTINUE TO gravar a análise, parcial ou não, nesse caminho

3.17 WHEN um cache que já existe no disco (gravado antes da correção) é lido THEN o sistema SHALL CONTINUE TO aceitá-lo pelas regras atuais de impressão digital

**Bug 7: treino do "Criar com IA"**

3.18 WHEN a revisão de ajuste de um mix composto pela IA não baixa a nota geral THEN o sistema SHALL CONTINUE TO gravar os mesmos exemplos de hoje (filtros por transição de nota de pelo menos 70 e sem piora, e troca de estilo marcada como forçada quando veio de uma bandeira da auditoria), e os testes de `tests/test_compose_training.py` SHALL CONTINUE TO passar

3.19 WHEN uma revisão comum termina THEN o sistema SHALL CONTINUE TO escolher os exemplos de treino como hoje (`reviewed_transitions_from_result`)

**Bug 8: upload com nome repetido**

3.20 WHEN o nome do arquivo enviado ainda não existe em `uploads/` THEN o sistema SHALL CONTINUE TO gravá-lo com o nome original (só o nome, sem pastas), analisá-lo e responder `{"job_id": …, "count": …}` como hoje

3.21 WHEN o arquivo enviado tem o mesmo nome e o mesmo conteúdo de um que já está em `uploads/` THEN o sistema SHALL CONTINUE TO usar o arquivo existente, com o mesmo ID na biblioteca, sem criar uma cópia `nome (2)`

3.22 WHEN um upload traz arquivos sem extensão de áudio THEN o sistema SHALL CONTINUE TO ignorá-los e responder 400 com a mensagem atual quando nenhum arquivo é de áudio

**Geral**

3.23 WHEN `ruff check src tests` e `pytest -q` rodam THEN o sistema SHALL CONTINUE TO passar no lint e em todos os testes existentes

3.24 WHEN o app Swift chama a API THEN o sistema SHALL CONTINUE TO oferecer as mesmas rotas e os mesmos campos JSON. As correções só trocam respostas 500 e gravações erradas por respostas 400 com mensagem pt-BR e dão nomes novos a uploads repetidos

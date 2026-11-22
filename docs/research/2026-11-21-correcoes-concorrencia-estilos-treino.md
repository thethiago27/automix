# Pesquisa: lost update e cancelamento de jobs, escolha do estilo de transição, classificador com poucos dados

Data: 2026-11-21. Escopo: três problemas do `automix` (revisão por LLM sobrescreve edições; regra fixa de estilo
contestada pelo revisor; `TransitionPolicyNet` presa na classe majoritária e com overfitting).

Método: li as fontes primárias diretamente (texto das RFCs, páginas de docs.python.org / pytorch.org /
scikit-learn.org / keras.io / deeplearningbook.org, PDFs dos artigos em arXiv, nos anais ou em repositórios
institucionais). Citações entre aspas são literais. Quando só li o resumo ou a fonte bloqueou o acesso, digo
isso. Números que eu mesmo calculei a partir de fórmulas das fontes estão marcados como **(cálculo meu)**.
O código do repositório não foi alterado; as referências a ele (arquivo:linha) estão aqui para situar as
recomendações.

---

## Resumo: o que fazer no código

### Tópico 1: lost update e cancelamento (fontes fortes)

1. **Versão do plano + compare-and-set sob lock.** Ponha um `plan_version` (contador) ou um hash do plano
   serializado em `StudioState`. Todo lugar que troca **ou muta** `studio.plan` incrementa a versão. A revisão
   guarda a versão quando começa. No fim, **dentro de um único `with studio._lock:`**, aplica `rev.plan` só se
   a versão não mudou. Se mudou, não sobrescreve: guarda o resultado como "revisão pendente/em conflito". É o
   padrão *Optimistic Offline Lock* (Fowler/Rice, §1.3) com o mecanismo de contador do SQLAlchemy (§1.3). Uma
   versão que muda e não é conferida não protege nada.
   - Hoje `server.py:1056` faz `studio.plan = rev.plan` sem conferir nada, e há mutação **no lugar**
     (`server.py:1622`, `plan.master = MasterConfig(...)` no render). Um contador só funciona se esses pontos
     também o incrementarem. Um hash do conteúdo pega mutações no lugar de graça. A RFC deixa a forma de gerar o
     validador a cargo do serviço (RFC 9110 §8.8.3.1).
   - A atribuição `x.field = y` em si é atômica (FAQ do Python, §1.4). O defeito é lógico (ler, demorar, escrever
     por cima), não uma corrida de memória. Por isso o *conferir e atribuir* precisa estar na mesma seção
     crítica.
2. **Status HTTP, conforme o caso** (RFC 9110 / RFC 6585, §1.1–1.2):
   - **412 Precondition Failed:** o cliente mandou `If-Match` com o ETag que viu e ele não bate mais. Vale para os
     endpoints de edição chamados pela UI.
   - **409 Conflict:** o servidor percebe sozinho que aplicar a revisão velha conflita com o estado atual. É o caso
     do job de revisão, que não é uma requisição com `If-Match`. A RFC usa exatamente o exemplo de versionamento e
     pede que o corpo ajude a fazer o *merge*.
   - **428 Precondition Required:** só se o servidor passar a **exigir** `If-Match` nas mutações.
3. **Cancelamento cooperativo.** Cada `Job` ganha um `threading.Event`, e um endpoint `POST /api/jobs/{id}/cancel`
   faz `set()`. O código do job confere o evento entre turnos do LLM, entre passos de DDSP e entre épocas, e
   **obrigatoriamente antes de aplicar o resultado**. Python não tem como matar thread: "threads cannot be
   destroyed, stopped, suspended, resumed, or interrupted" (docs `threading`). `Future.cancel()` só cancela o que
   ainda não começou a rodar (§1.4).

### Tópico 2: como escolher a técnica de transição (evidência fraca a moderada; sem limiares numéricos)

0. **Ressalva principal: as trocas do LLM não são evidência independente.** O prompt de sistema do revisor
   (`reviewer/agent.py:60-67`) manda o LLM preferir `bass_swap` quando a auditoria acusa `BASS_CLASH_*`. Manda
   também usar `echo_out`/`filter_sweep`/`vinyl_brake_cut` em `HARMONIC_CLASH` e em saltos de BPM > 8%. As
   bandeiras vêm de limiares fixos em `reviewer/audit.py` (ex.: `ddsp_bass > 0.14`, `bpm_diff_pct > 8.0`).
   Além disso, `eq_blend` já recebe um *bass swap* suave por padrão (`ml/optimizer.py:69`), então
   eq_blend→bass_swap pode quase não mudar o áudio. Treinar a rede com esses rótulos ensina, em boa parte, **as
   regras do prompt e da auditoria**, e não o gosto de DJs. Registre qual bandeira motivou cada troca antes de
   usá-la como rótulo.
1. **Bass swap como padrão nas mixagens beat-matched de música eletrônica:** apoio moderado e qualitativo.
   - O único sistema publicado e avaliado que descreve a curva de EQ usa troca de graves (e agudos) em **todas** as
     transições (Vande Veire & De Bie 2018, §4.3).
   - O blog da Pioneer DJ cita "swapping the bass EQ" no house e "clean bass swaps" no trance.
   - **Não encontrei estatística** de quantas transições reais usam bass swap. Kim et al. 2020 deixa a análise de
     EQ para trabalho futuro, e o DAFx 2022 é um artigo de método (§2.1–2.2).
   - Isso **sustenta** as trocas eq_blend→bass_swap e filter_sweep→bass_swap. Não sustenta o limiar
     `perc_avg >= 0.42`.
2. **Tonalidade incompatível → `filter_sweep`: sem fonte primária.**
   - A literatura usa a compatibilidade de tom para **escolher a próxima música** (Vande Veire 2018, §4.2.1), não
     para escolher a técnica.
   - Há evidência contra dar peso grande ao tom: Kell & Tzanetakis 2013 não acharam efeito significativo de tom em
     114 sets reais.
   - A Native Instruments chama o círculo de "a guide rather than a rulebook".
   - Recomendo tirar `camelot_score` da escolha de `filter_sweep`, ou tratá-lo como hipótese a testar por audição.
3. **Diferença grande de BPM: evitar blend longo tem apoio.**
   - Kim et al. 2020: 94,5% das faixas foram ajustadas menos de 10%.
   - Ishizaki et al. 2009: o desconforto relatado tem pico em ±10% e média em +22,7%/−14,8%.
   - Os limiares 9%/16% são compatíveis com isso, mas não vêm de nenhuma fonte.
   - Dividir o ajuste entre as duas faixas (Ishizaki) reduz pela metade o estiramento de cada uma. Uma diferença de
     16% vira cerca de 8% por faixa, o que pode tornar o blend viável **(inferência minha)**.
   - `echo_out` para saltos abruptos de tempo ou gênero tem só apoio anedótico (entrevistas no blog da Pioneer DJ).
4. **Vocais sobrepostos:** a literatura evita o choque **escolhendo cue/música** (Vande Veire: choque = ≥ 2
   compassos vocais sobrepostos). Não encontrei regra de técnica. "echo-outs on vocals" no tech house é só
   descrição editorial (Pioneer DJ).
5. **Validar por audição.** Chen et al. 2022 e Vande Veire 2018 avaliaram com testes de escuta (136 e 18
   participantes). Comparar "regra" com "rede" pelo acordo com um LLM que segue as mesmas regras é circular.

### Tópico 3: classes desbalanceadas, poucos dados (fontes fortes para as técnicas; hoje não existe métrica de validação sobre as revisões)

0. **Correção de premissa: o 58,6% de validação não mede as revisões e não vem de um split agrupado.** O código
   (`trainer.py:360-432`) mostra três coisas:
   - Com 15 revisados, `_split_by_pair` devolve tudo para o treino. Ele exige `MIN_REVIEWED_FOR_VALIDATION = 25` e
     `MIN_REVIEWED_PAIRS_FOR_VALIDATION = 5`, então `rev_val` fica vazio e os campos `reviewed_val_*` não são
     preenchidos (o relatório só ganha uma nota).
   - `val_style_accuracy` é calculado **só** sobre `rule_val`, ou seja, rótulos da regra.
   - `rule_val` sai de `_split`, que embaralha amostras individuais sem grupo. As amostras de regra são pares
     `(a, b)` sorteados **com reposição** da biblioteca (`_sample_training_pairs`, `trainer.py:145-147`), com jitter
     de cue/BPM. Numa biblioteca pequena, o mesmo par pode cair no treino e na validação.
   - **Consequência:** 99,2% contra 58,6% mede quanto a rede deixa de **imitar a regra** fora do treino. Ainda não
     diz nada sobre generalizar as revisões. Um early stopping que monitorasse esse conjunto selecionaria para imitar
     a regra.
1. **Peso por classe:**
   - Fórmula `n_samples / (n_classes * np.bincount(y))` (scikit-learn) ou número efetivo `(1−β^n)/(1−β)` (Cui et al.
     2019). Calcule sobre os rótulos **realmente usados no treino**: regra + revisados, com o `reviewed_weight=4`.
   - Com contagens tão pequenas (9/4/2), o peso de Cui com β ≥ 0,99 fica praticamente igual ao inverso da frequência
     **(cálculo meu, §3.3)**.
   - **Armadilha:** a normalização por Σ w_{y_n} da doc do PyTorch só vale com `reduction='mean'`. O código usa
     `reduction="none"` (`trainer.py:271`) e depois normaliza pelos pesos **de amostra** (`trainer.py:392`). Com
     `weight=`, o termo de classificação de cada exemplo fica multiplicado por w[y], sem renormalizar, e isso
     interage com `_CLS_WEIGHT=0.35` e com `reviewed_weight`.
   - Classes ausentes no conjunto precisam de tratamento explícito: o tensor de pesos tem de ter C entradas.
2. **Focal loss não é o primeiro passo.** γ=2 e α=0,25 foram ajustados para detecção densa, com cerca de 100 mil
   âncoras por imagem (Lin et al. 2017). Não há base para transplantar esses valores para 15 exemplos.
3. **Criar uma métrica sobre as revisões, com validação cruzada por par.**
   - Com 15 revisados, a única forma de ter algum número é `LeaveOneGroupOut` (ou `GroupKFold`) sobre os pares de
     músicas (docs scikit-learn §3.1.2.4). Cada dobra treina sem um par e mede nele.
   - Reporte o acordo rede-vs-revisão **pareado** com o acordo regra-vs-revisão nas mesmas dobras, com intervalo de
     confiança.
   - As dobras terão poucos exemplos: 3 acertos em 5 tem IC 95% de 15% a 95% **(cálculo meu, Clopper-Pearson)**, e
     Varoquaux 2018 mostra cerca de ±15% de erro de validação cruzada já com 30 amostras. Leia esse número como
     indicação, não como decisão.
   - Agrupe também o split das amostras de regra por par `(a, b)`, para o número de "imitar a regra" não vazar.
4. **Early stopping com retorno aos melhores pesos, monitorando a perda:**
   - Goodfellow et al. Alg. 7.1 e Prechelt 1998 devolvem os parâmetros com menor erro de validação. No Keras,
     `restore_best_weights` tem default `False`.
   - Monitore a **perda**, não a acurácia: com dobras de poucos exemplos, a acurácia anda em degraus grandes (20 pp
     com 5 exemplos).
   - Escolha o número de épocas pela perda média nas dobras de revisados (não só em `rule_val`) e retreine com todos
     os dados (Goodfellow, Alg. 7.2).

---

## Tópico 1: lost update e cancelamento de jobs

### 1.1 RFC 9110 (HTTP Semantics, 2022): ETag, If-Match, 412, 409

- **O que é um ETag.** "An entity tag is an opaque validator for differentiating between multiple representations
  of the same resource, regardless of whether those multiple representations are due to resource state changes
  over time, content negotiation resulting in multiple representations being valid at the same time, or both."
  (RFC 9110 §8.8.3)
- **Só o validador forte serve contra lost update.** "Strong validators are usable for all conditional requests,
  including cache validation, partial content ranges, and "lost update" avoidance. Weak validators are only usable
  when the client does not require exact equality with previously obtained representation data […]" (RFC 9110
  §8.8.1)
- **Como gerar o ETag fica a cargo do serviço.** "The principle behind entity tags is that only the service author
  knows the implementation of a resource well enough to select the most accurate and efficient validation mechanism
  for that resource, and that any such mechanism can be mapped to a simple sequence of octets for easy comparison."
  (RFC 9110 §8.8.3.1). Isso permite usar um contador de versão ou um hash do YAML do plano.
- **If-Match existe para o lost update.** "If-Match is most often used with state-changing methods (e.g., POST, PUT,
  DELETE) to prevent accidental overwrites when multiple user agents might be acting in parallel on the same
  resource (i.e., to prevent the "lost update" problem)." (RFC 9110 §13.1.1)
- **Comparação forte é obrigatória.** "An origin server MUST use the strong comparison function when comparing
  entity tags for If-Match (Section 8.8.3.2) […]" (RFC 9110 §13.1.1)
- **O que fazer quando a condição falha.** "An origin server that evaluates an If-Match condition MUST NOT perform
  the requested method if the condition evaluates to false. Instead, the origin server MAY indicate that the
  conditional request failed by responding with a 412 (Precondition Failed) status code." (RFC 9110 §13.1.1)
  - A RFC permite responder 2xx se a mudança parecer já aplicada, mas alerta: "For those kinds of resources, an
    origin server is better off being stringent in sending 412 for every failed precondition on an unsafe method."
    (RFC 9110 §13.1.1)
- **Definição de 412.** "The 412 (Precondition Failed) status code indicates that one or more conditions given in the
  request header fields evaluated to false when tested on the server (Section 13)." (RFC 9110 §15.5.13)
- **Definição de 409, com o exemplo de versionamento.** "The 409 (Conflict) status code indicates that the request
  could not be completed due to a conflict with the current state of the target resource. This code is used in
  situations where the user might be able to resolve the conflict and resubmit the request." […] "if versioning
  were being used and the representation being PUT included changes to a resource that conflict with those made by
  an earlier (third-party) request, the origin server might use a 409 response to indicate that it can't complete
  the request. In this case, the response representation would likely contain information useful for merging the
  differences based on the revision history." (RFC 9110 §15.5.10)

**Aplicação.** O job de revisão não é uma requisição HTTP com `If-Match`; é trabalho do próprio servidor. Quando ele
termina e a versão mudou, o servidor não deve aplicar o resultado. Ele deve guardar o resultado marcado como
conflito. Se houver um endpoint "aplicar revisão pendente", ele responde **409** com o diff (ex.: "o usuário mudou
cue_in da transição 3 depois que a revisão começou"). Os endpoints de edição da UI podem usar
`ETag`/`If-Match` → **412**.

### 1.2 RFC 6585 (Additional HTTP Status Codes, 2012): 428

- "The 428 status code indicates that the origin server requires the request to be conditional." (RFC 6585 §3)
- "Its typical use is to avoid the “lost update” problem, where a client GETs a resource's state, modifies it, and
  PUTs it back to the server, when meanwhile a third party has modified the state on the server, leading to a
  conflict." (RFC 6585 §3)
- "Responses using this status code SHOULD explain how to resubmit the request successfully." (RFC 6585 §3)

**Aplicação.** Use 428 só se o servidor passar a exigir `If-Match` em toda mutação do plano. Num app local com um
único usuário, o problema principal é o job interno (§1.1), não clientes HTTP concorrentes. Por isso 428 é
opcional.

### 1.3 Número de versão / compare-and-set

- **Optimistic Offline Lock (Fowler, PoEAA, autor do padrão: David Rice).**
  - Definição: "Prevents conflicts between concurrent business transactions by detecting a conflict and rolling back
    the transaction."
  - O problema que resolve: "Data integrity is at risk once two sessions begin to work on the same records and lost
    updates are quite possible."
  - A condição para funcionar: "So long as the validation and the updates occur within a single system transaction
    the business transaction will display consistency." (página do catálogo, martinfowler.com/eaaCatalog). Para o
    automix, a "single system transaction" é a seção crítica sob `studio._lock`.
  - **Lacuna:** a página do catálogo não descreve o mecanismo de número de versão. Li só a página, não o capítulo 16
    do livro.
- **Mecanismo de contador (SQLAlchemy 2.0, "Configuring a Version Counter").**
  - "a single table column that increments or otherwise updates its value each time an UPDATE to the mapped table
    occurs. This value is checked each time the ORM emits an UPDATE or DELETE against the row to ensure that the value
    held in memory matches the database value."
  - O UPDATE emitido: `UPDATE user SET version_id=:version_id, name=:name WHERE user.id = :user_id AND
    user.version_id = :user_version_id`.
  - "If zero rows match, that indicates our version of the data is stale, and a StaleDataError is raised."
  - Finalidade: "to detect when two concurrent transactions are modifying the same row at roughly the same time, or
    alternatively to provide a guard against the usage of a “stale” row […]".
  - O equivalente em memória é: `with lock: if studio.plan_version != v0: conflito; else: studio.plan = novo;
    studio.plan_version += 1`.
- **Atomicidade em Python (FAQ oficial, "What kinds of global value mutation are thread-safe?").**
  - Lista `x.field = y` entre as operações atômicas e `i = i+1` entre as que não são, e conclui: "When in doubt, use
    a mutex!" (docs.python.org/3/faq/library.html, Python 3.15.2).
  - Portanto, ler a versão, compará-la e atribuir é uma operação composta e precisa de lock.

**Situação no código (verificado só por leitura).**
- `StudioState` já tem `self._lock = threading.RLock()` (`state.py:485`). O `JobManager` tem outro lock
  (`state.py:88`), que protege só os campos do job.
- As atribuições a `studio.plan` em `server.py` (linhas 920, 964, 1056, 1097, 1156, 1229, 1301, 1436) não estão
  dentro de `with studio._lock` nas linhas que li.
- Há também mutação no lugar em `server.py:1622`.
- A revisão trabalha sobre `copy.deepcopy` do plano (`reviewer/session.py:45`), o que confirma o cenário descrito:
  uma cópia velha que volta por cima do plano atual.

### 1.4 Cancelamento cooperativo de threads em Python

- **Não existe kill de thread.** "Python’s Thread class supports a subset of the behavior of Java’s Thread class;
  currently, there are no priorities, no thread groups, and threads cannot be destroyed, stopped, suspended,
  resumed, or interrupted." (docs.python.org/3/library/threading.html, Python 3.15.2)
- **Threads daemon morrem de forma abrupta, e a doc recomenda `Event`.** "Daemon threads are abruptly stopped at
  shutdown. Their resources (such as open files, database transactions, etc.) may not be released properly. If you
  want your threads to stop gracefully, make them non-daemonic and use a suitable signalling mechanism such as an
  Event." (mesma página, Thread objects). Hoje o `JobManager` cria threads `daemon=True` (`state.py:115`). Um
  `save_mixplan` em andamento no encerramento do processo pode ficar pela metade.
- **`threading.Event`.** "An event object manages an internal flag that can be set to true with the set() method and
  reset to false with the clear() method. The wait() method blocks until the flag is true." `is_set()`: "Return True
  if and only if the internal flag is true." `wait(timeout)` devolve `False` se o tempo acabar (mesma página, Event
  objects).
- **`concurrent.futures.Future.cancel()` não interrompe o que já está rodando.** "Attempt to cancel the call. If the
  call is currently being executed or finished running and cannot be cancelled then the method will return False,
  otherwise the call will be cancelled and the method will return True." E `running()`: "Return True if the call is
  currently being executed and cannot be cancelled."
  (docs.python.org/3/library/concurrent.futures.html)
- **`Executor.shutdown(cancel_futures=True)`** também só cancela pendentes: "this method will cancel all pending
  futures that the executor has not started running. Any futures that are completed or running won’t be cancelled,
  regardless of the value of cancel_futures." (mesma página)

**Aplicação.**
- Trocar `JobManager` por `ThreadPoolExecutor` não resolve o cancelamento, porque `Future.cancel` não para um job
  que já está rodando.
- O caminho é cooperativo: um `Event` por job, conferido nos pontos de checagem (entre turnos do LLM, passos de
  DDSP, épocas) e no **commit**.
- Uma chamada HTTP bloqueante ao LLM não pode ser interrompida pelo `Event`. O job só percebe o cancelamento quando
  a chamada retorna. Timeouts na chamada de rede limitam essa espera. Isso é inferência minha: não pesquisei a doc do
  cliente HTTP.

### 1.5 FastAPI / Starlette: background tasks

- FastAPI: "You can define background tasks to be run *after* returning a response."
- Na seção "Caveat": "If you need to perform heavy background computation and you don't necessarily need it to be run
  by the same process (for example, you don't need to share memory, variables, etc), you might benefit from using
  other bigger tools like Celery." (fastapi.tiangolo.com/tutorial/background-tasks/)
- Starlette: "Starlette includes a `BackgroundTask` class for in-process background tasks." / "A background task
  should be attached to a response, and will run only once the response has been sent." / "In case one of the tasks
  raises an exception, the following tasks will not get the opportunity to be executed." (starlette.dev/background/)
- **As docs não mencionam cancelamento nem progresso.** Não dá para afirmar que é impossível, só que a documentação
  não oferece. O automix não usa `BackgroundTasks`: usa o próprio `JobManager` com threads, que é o que se ajusta a
  jobs de minutos com progresso. Nada aqui muda a recomendação do §1.4.

---

## Tópico 2: como DJs escolhem a técnica de transição

### 2.0 Antes da literatura: o que as 12 trocas do LLM realmente medem

Dados do usuário: o LLM trocou o estilo em 12 de 15 transições (eq_blend→bass_swap 5×, filter_sweep→bass_swap 4×,
filter_sweep→echo_out 3×). O que o código mostra:

- O prompt do revisor (`reviewer/agent.py:60-67`) diz literalmente:
  - "`BASS_CLASH_HIGH` / `BASS_CLASH_MODERATE`: prefira `bass_swap`";
  - "`HARMONIC_CLASH`: […] OU reduza para 8 batidas com `echo_out`, `filter_sweep`, `drop_swap` ou
    `vinyl_brake_cut`";
  - "`BPM_JUMP_LARGE`: […] em saltos > 8%, prefira 8 batidas com `echo_out`/`vinyl_brake_cut`/`filter_sweep`".
- Essas bandeiras saem de limiares fixos de `reviewer/audit.py`: `BASS_CLASH_HIGH` se `ddsp_bass > 0.14 or
  max_sim_bass > 0.36`; `BASS_CLASH_MODERATE` se `ddsp_bass > 0.085`; `BPM_JUMP_LARGE` se `bpm_diff_pct > 8.0 and
  tr.beats >= 16`.
- `eq_blend` usa a curva equal-power com "Bass swap suave por padrão mesmo em eq_blend" (`ml/optimizer.py:65-71`).
  A diferença para `bass_swap` é o formato da troca, não a presença dela.

Consequência: as trocas são, em grande parte, o LLM aplicando as regras do próprio sistema. Elas indicam que a regra
do planner e a auditoria discordam entre si. **Não indicam o que DJs fazem.** A literatura abaixo é que diz algo
sobre isso.

### 2.1 Kim, Choi, Sacks, Yang, Nam — "A Computational Analysis of Real-World DJ Mixes using Mix-To-Track Subsequence Alignment" (ISMIR 2020)

- **Dados:** 1.557 mixes do 1001Tracklists, 13.728 faixas, 20.765 transições, "mostly focuses on House and Trance
  music" (§2, Tabela 1).
- **Tempo:** "86.1% of the tempo are adjusted less than 5%, 94.5% are less than 10%, and 98.6% are less than 20%"
  (§6.1). O que se mede é o ajuste de cada faixa em relação ao original, não a diferença de BPM entre as duas faixas
  do par.
- **Tom:** "Only 2.5% among the total 24,202 tracks are transposed and, among those transposed tracks, 94.3% of them
  are only one semitone transposed." (§6.2)
- **Duração da transição:** o histograma de durações "has peaks at every phrase" (a cada 32 batidas). "This
  indicates that DJs consider the repetitive structures in the dominant genres of music when they make transitions
  or set cue points." (§6.3, Fig. 6)
- **Cue points:** "23.6% of the total cue point pairs have zero deviation. 40.4% of them were within one measure
  (4 beats), 73.6% were within 8 measures and 86.2% were within 16 measures." (§6.4)
- **EQ / bass swap: o artigo não analisa.** Na conclusão, isso fica como trabalho futuro: "we plan to analyze the
  transition region in a mix to investigate DJ mixing techniques. For example, it is possible to estimate the gain
  changes in the cross-faded region […]" (§7)

**Relação com a regra.** O artigo sustenta tratar diferenças grandes de tempo como exceção (raramente se estica além
de 10%), mas não define 9% nem 16%. Ele sustenta transições em múltiplos de 32 batidas e cue points em fronteiras de
frase. Ele **não diz nada** sobre bass swap versus eq_blend versus filtro.

### 2.2 Kim, Yang, Nam — EQ e fader em mixes reais (NIME 2021; DAFx 2022)

- **NIME 2021** ("Reverse-Engineering The Transition Regions of Real-World DJ Mixes using Sub-band Analysis with
  Convex Optimization"). Li só o resumo, via metadados da OpenAlex; a página do NIME/PubPub recusou acesso. Propõe
  estimar "the mixing gain trajectories between the two tracks using sub-band analysis with constrained convex
  optimization", avaliado por reconstrução e por um teste com 14 participantes.
- **DAFx 2022** ("Joint Estimation of Fader and Equalizer Gains of DJ Mixers Using Convex Optimization", texto
  completo):
  - **Dados:** 5.040 mixes do MixesDB com 50.742 transições (Tabela 1).
  - **Exemplo de bass swap como prática:** "they can increase the fader gain of one track while decreasing the low
    shelving filter (or low EQ) for the next track at the same time" (§1).
  - **Suposição de monotonicidade, não um achado:** "In most cases, DJs make a previous track fade out and a next
    track fade in in a transition region. From this observation, we assume that any fader or EQ gains of a previous
    track always decrease and gains of a next track always increase." (§3.4)
  - **Observação sobre energia:** "real-world DJ mixes have relatively constant energy through transitions" (§5.1),
    usada para explicar por que dados sintéticos com queda de energia no meio são mais fáceis.
  - **Exemplo único:** a Fig. 4 mostra o low shelf da faixa seguinte subindo por volta de 1:33 (§5.3).
  - **É um artigo de método:** não traz estatística de quantas transições usam corte de graves.

**Relação com a regra.** Isso confirma que fader + EQ de 3 bandas é o vocabulário básico e que manter a energia
constante é o normal. **Não dá números** sobre a frequência do bass swap nem critérios de escolha.

### 2.3 Schwarz & Fourer — reverse engineering de mixes e UnmixDB

- O artigo principal é **"Methods and Datasets for DJ-Mix Reverse Engineering"**, publicado no CMMR 2019 (anais
  LNCS 2021, DOI 10.1007/978-3-030-70210-6_2). **Não é do ISMIR.** O HAL recusou acesso automatizado, então não li o
  texto completo.
- O UnmixDB é um dataset publicado no Zenodo em 2018 (10.5281/zenodo.1422384). Não verifiquei em que evento foi
  apresentado. Pelo resumo, as
  mixes são **sintéticas**: "the middle track is embedded in a realistic context of beat-aligned linear cross fading
  to the other tracks". A janela de cue-in "lasts for 4 measures". Os efeitos são variantes do `sox`.
- O trabalho seguinte (André, Fourer, Schwarz 2024, arXiv 2410.04198) define a tarefa de "Unmixing to estimate the
  cue regions where cross-fading is applied and the curves for gain and equalization" (§I) e troca DTW + estimação
  de fades por NMF multipasso.

**Relação com a regra.** São trabalhos de **método e dataset**. Como o UnmixDB usa crossfade linear artificial, ele
nada diz sobre a prática real de EQ. Não sustentam nem contradizem a escolha de estilo.

### 2.4 Zehren, Alunno, Bientinesi — "Automatic Detection of Cue Points for DJ Mixing" (arXiv 2007.08411, 2020)

Li o preprint de 2020. Existe uma versão de periódico (Computer Music Journal, 2023), que não li.

- **Regras tiradas de entrevistas com DJs profissionais:**
  - "Rule 1 Novelty. A switch point marks a position of high novelty in rhythmic density, loudness, timbre, and/or
    harmony."
  - "Rule 2 Sections detection. A switch point always occurs on the downbeat at the start of a period."
  - "Rule 3 Salience detection. The section following a switch point has to be able to stand on its own in the mix."
    (§3)
- Os autores avisam: "We repeat that these rules are not intended to model the techniques used by human DJs." (§3)
- Em EDM, "every period of four bars anticipates the potential start of a new music section" (§3).
- **Resultado:** "about 96% of the points generated by our methodology are of good quality for use in a DJ mix"
  (resumo). A precisão contra as anotações foi de 86% com todas as regras, contra 65% do Mixed In Key (§5.2). Dataset
  de 134 faixas.

**Relação com a regra.** Trata de **onde** entrar e sair (no downbeat de início de período, onde há novidade), não de
qual técnica usar.

### 2.5 Chen, Hsu, Liao, Martínez Ramírez, Mitsufuji, Yang — "Automatic DJ Transitions with Differentiable Audio Effects and Generative Adversarial Networks" (ICASSP 2022)

- **O que é modelado:** só **EQ e fader**. "the generator of the model uses two differentiable digital signal
  processing components, an equalizer (EQ) and a fader" (resumo). São 4 bandas (baixa, média, média-alta e alta, separadas por 3 passa-baixas
  cujos cortes variam em 20–300, 300–5.000 e 5.000–20.000 Hz, §3.3) e 24 parâmetros. Não há eco, filtro ressonante nem corte.
- **Geração de pares:** diferença de BPM "no greater than five" e de tom "no greater than two semitones", com
  pitch-shift e time-stretch para igualar. A transição é fixada em 8 compassos (§3.1).
- **Baseline "Rule":** "Depending on the presence or absence of vocals, Rule applies one of the following four
  transitions types; vocal to vocal (V-V), non-vocal to vocal (NV-V), vocal to non-vocal (V-NV) and non-vocal to
  non-vocal (NV-NV). For each transition type, a specific fading pattern and EQ preset is applied." O artigo não
  publica os presets (§4).
- **Resultado:** "there is no significant difference among GAN, Linear and Rule" (136 participantes válidos de 188,
  §4). Comentários de DJs experientes: transições rápidas são "in particular unpleasant for the V-V type of
  transition". O GAN "makes good use of the high-pass filter when mixing vocals and background music" (§4).

**Relação com a regra.** Fraco para escolher técnica: uma regra baseada em vocal não superou o crossfade linear em
teste de escuta. O artigo sustenta a ideia de que vocal-vocal pede cuidado (evitar transição rápida), mas é
comentário qualitativo.

### 2.6 Vande Veire & De Bie — "From raw audio to a seamless mix: creating an automated DJ system for Drum and Bass" (EURASIP JASMP 2018)

Li o texto completo (repositório da Univ. de Gent).

- **Tempo fixo e time-stretch:** "The tempo is fixed at 175 BPM for the entire mix." (§4.1)
- **Tom, usado na escolha da música e não na técnica:** "The allowed key changes for the next song are going a
  perfect fifth up or down (i.e., changing to the dominant or subdominant key) or changing to the relative key of
  the key of the current song." Faixas um semitom acima ou abaixo de uma tonalidade compatível podem entrar com
  pitch-shift (§4.2.1). Os autores registram que trabalho recente "questions the use of harmonic mixing based on the
  musical key in specific cases" (§4.2.1).
- **Tipos de transição:** *double drop*, *rolling* e *relaxed*, definidos por **estrutura** (onde ficam os cues em
  relação ao drop, com fades de 16 ou 32 compassos). A escolha é pseudoaleatória por uma cadeia de Markov (Tabela 3),
  **não por características acústicas** (§4.2.3).
- **Vocais, resolvidos na escolha de cue/música:** "A vocal clash is detected if at least two “vocal” measures
  overlap; a one-measure overlap is tolerated. Only the songs and cue points are considered that do not lead to a
  vocal clash. If however all candidates lead to a clash, the clash is tolerated for that transition." (§4.2.4). O
  detector evitou 69,3% dos choques e descartou por engano 16,5% dos não-choques (§5.5).
- **A curva de EQ, que é um bass swap (mais agudos) em toda transição:** "During the fade-in, the volume of the next
  song gradually rises to full level, while its bass and treble remain almost entirely filtered out. At the end of
  the fade-in, a switch occurs between the songs: the bass and treble of the next song are quickly increased to full
  level, and at the same time the bass and treble of the previous song are filtered out. […] This particular
  equalization pattern ensures that the bass and treble of only one song will be heard at any point during the
  crossfade, leading to a clean, unsaturated sound of the resulting mix." (§4.3)
- **Avaliação:** 18 fãs de Drum and Bass. O teste comparou **seleção de faixas**, não o padrão de EQ: mix padrão
  3,89 contra 2,39 sem descritor de estilo, com 17 de 18 preferindo a padrão (Tabela 5). Houve feedback de "bad
  harmonic mixing or vocal clashes in some transitions" (§5.6).

**Relação com a regra e com o LLM.** É o apoio mais direto ao **bass swap como técnica padrão** em blends
beat-matched, o que sustenta eq_blend→bass_swap e filter_sweep→bass_swap. Limites: vale só para Drum and Bass, o
padrão de EQ não foi avaliado isoladamente e não há regra de técnica condicionada a tom, vocal ou energia.

### 2.7 Ishizaki, Hoashi, Takishima — "Full-Automatic DJ Mixing System with Optimal Tempo Adjustment based on Measurement Function of User Discomfort" (ISMIR 2009)

- **Experimento:** 96 sujeitos, 18 músicas **pop** da RWC (não é EDM). O tempo foi mudado em passos de 0,05 a cada
  3 s (§4.1).
- **Médias de desconforto** (Tabela 1): aceleração 1,227 (SoundTouch) e 1,226 (SOLA); desaceleração 0,852 nos dois.
  "the subjects are more sensitive to effect of slowdown as opposed to speedup" (§4.2).
- **Picos do histograma de desconforto:** "the factors at the peaks of each algorithm are 1.10 (speedup) and 0.90
  (slowdown)" (§4.2).
- **Função proposta:** L_dc(f) = a(f−1) se f>1; b(1/f−1) se f<1, com a = 0,765 e b = 1,000 (Eq. 1).
- **Ajuste dividido entre as faixas:** "song A with a 5% speedup factor and song B with a 5% slowdown factor, instead
  of song A with a 10% speedup" (§5.3.1).

**Relação com a regra.** Dá base de percepção para limiares de tempo: ±10% como faixa estrita e cerca de −15%/+23%
como média de desconforto. Isso é compatível com os limiares 9%/16% do código (`trainer.py:56-61`), desde que se
leia a diferença como estiramento por faixa. Não é um estudo sobre a escolha entre echo_out e blend.

### 2.8 Kell & Tzanetakis — "Empirical Analysis of Track Selection and Ordering in Electronic Dance Music using Audio Feature Extraction" (ISMIR 2013)

- **Dados:** 114 sets do BBC Radio 1 Essential Mix.
- **Tempo:** "When a DJ takes control of the tempo, the median transition drops significantly." (§5.1, Tabela 2).
- **Tom:** "We also examined key using the Echo Nest’s analysis, but did not find any stastical significance in the
  differences observed. We can thus suggest that DJs do not use key as a primary concern when selecting and ordering
  their tracks" (§5.1).
- **Timbre é o fator que pesa:** "Timbre appears to be an important factor" (resumo).
- **Ressalva:** o tom veio de um estimador automático (Echo Nest), cujo erro pode esconder um efeito real.

**Relação com a regra.** É evidência **contra** dar muito peso a `camelot_score` (por exemplo, `camelot_score < 0.50`
levar a filter_sweep ou echo_out). É evidência moderada: são 114 sets e o tom foi estimado automaticamente.

### 2.9 Gebhardt, Davies, Seeber — "Psychoacoustic Approaches for Harmonic Music Mixing" (Applied Sciences 2016)

Li só o resumo, via OpenAlex; o site da MDPI recusou acesso automatizado.

- O artigo contrasta seu método com o que usam os softwares comerciais: "Unlike existing commercial DJ-mixing
  software, which determines compatible matches between songs via key estimation and harmonic relationships in the
  circle of fifths, our approach is built around the measurement of musical consonance".
- No teste de escuta, "sensory roughness computed from a small number of partials […] constitutes a reliable
  indicator to yield maximum perceptual consonance and pleasantness ratings by musically-trained listeners".

**Relação com a regra.** Sugere medir consonância ou aspereza do trecho sobreposto em vez de distância no círculo de
Camelot. Não diz qual técnica usar quando há dissonância.

### 2.10 Fabricantes e educadores (fontes de primeira mão, mas editoriais ou de produto)

- **Mixed In Key, "Harmonic Mixing Guide" (set. 2024):**
  - Movimentos compatíveis: mesma tonalidade ("5A to 5A"); ±1 no mesmo anel ("8A goes to 9A or 7A"); mesmo número
    com a letra trocada ("8A goes with 8B").
  - Saltos fora da roda "should be used with extreme caution".
  - **O guia não fala** de técnica (filtro, eco, corte de graves) para tons incompatíveis, nem de BPM ou vocais
    sobrepostos.
- **Native Instruments, manual online do Traktor Pro (Global Concepts → Harmonic Mixing):**
  - "tracks in the same key will tend to yield the best mixing results, for example, 11d to 11d".
  - Mesma escala com número adjacente também funciona.
  - Escala oposta: "It is possible to mix tracks of opposing key […] You will notice that there is a change in
    mood".
- **Native Instruments, blog "Harmonic mixing rules (and how to break them)" (16/07/2019):**
  - O círculo é "a guide rather than a rulebook".
  - Para DJ tools muito percussivos, "it's probably not worth stressing it".
  - Combinar tom é boa ideia quando "you're mixing a track with lots of vocals into another track with plenty of
    synths".
  - **Não fala** de EQ ou efeitos para tons incompatíveis.
- **Pioneer DJ blog, "We uncover the mixing techniques behind every major genre"** (texto de Ryan Keeling, sem data
  visível; editorial, não manual):
  - House: "swapping the bass EQ, FX peaks—timed to musical phrases of 8 or 16 bars".
  - Trance: "You'll hear clean bass swaps, gentle filtering, and some reverb".
  - Tech house: "echo-outs on vocals".
  - Drum and Bass: "decisive transitions of 8 or 16 bars" e "FX like echo-outs and filters at this tempo range tend
    to work best when used quickly and intentionally".
- **Pioneer DJ blog, "How DJs think about tempo (and genre)"** (entrevistas): CC:DISCO! diz "If a genre or tempo
  shift is really abrupt, I'll echo out." Outros DJs descrevem truques de meio-tempo (130↔65) e rampas graduais de
  tempo com loop. É evidência anedótica.
- **Não encontrei** manual de mixer ou player da Pioneer DJ/AlphaTheta que prescreva quando usar bass swap, filtro
  ou eco.

### 2.11 Confronto: cada ramo da regra contra a literatura

| Ramo de `infer_acoustic_style_target` (`trainer.py:45-75`) | O que a literatura diz | Força |
|---|---|---|
| BPM diff > 16% → backspin / vinyl_brake / echo_out | Ajustes > 10% são raros (Kim 2020); desconforto com pico em ±10% (Ishizaki 2009); echo out em saltos abruptos (entrevista Pioneer DJ). O limiar 16% não tem fonte. Ishizaki sugere dividir o ajuste entre as faixas; isso dobraria a faixa viável de blend **(inferência minha)** | Moderada para "não fazer blend longo"; fraca para a técnica específica |
| BPM diff > 9% ou camelot < 0,50 → echo_out (vocal) / filter_sweep | Nenhuma fonte liga tom incompatível a filtro. O peso do tom é contestado (Kell 2013; Gebhardt 2016; NI "guide rather than rulebook"). Vande Veire usa o tom para escolher a música | Sem fonte (lacuna) |
| vocal_overlap > 0,30 → loop_out_blend / stem_vocal_bridge | Literatura evita o choque vocal por cue/música (Vande Veire: ≥ 2 compassos); Chen 2022 condiciona a regra a V/NV, sem ganho sobre o linear | Fraca, mas coerente no espírito |
| salto de energia + percussivo → drop_swap / riser_drop_swap | Double drop em DnB (Vande Veire; Pioneer DJ), escolhido por estrutura e não por "energy_jump" | Fraca |
| perc_avg ≥ 0,42 → bass_swap | Bass swap é o padrão descrito para blends de EDM (Vande Veire §4.3; Kim 2022 §1; Pioneer house/trance). O limiar de percussividade não tem fonte | Moderada para bass swap como padrão; sem fonte para o limiar |
| camelot ≥ 0,85 → eq_blend; senão filter_sweep | Nenhuma fonte prefere blend sem swap em faixas harmônicas, nem filter_sweep como padrão residual | Sem fonte |

**Leitura das trocas do LLM à luz da tabela:**
- eq_blend→bass_swap (5×) e filter_sweep→bass_swap (4×) são **coerentes** com a literatura, que trata o bass swap como
  padrão. Mas são também o efeito direto do prompt sobre `BASS_CLASH_*`.
- filter_sweep→echo_out (3×) é coerente com o prompt para `BPM_JUMP_LARGE`/`HARMONIC_CLASH`. Na literatura, o apoio é
  só anedótico.

### 2.12 Recomendações para o código (tópico 2)

1. Registre, para cada transição revisada, **qual issue da auditoria** motivou a troca. Separe as trocas "forçadas
   por bandeira" das "livres" antes de usá-las como rótulo de treino.
2. Faça de `bass_swap` o padrão para blends beat-matched e trate `eq_blend` como variante, ou funda os dois, já que o
   otimizador já aplica swap em `eq_blend`.
3. Retire `camelot_score` da escolha entre `filter_sweep` e o resto. Use-o para pitch-shift (±1 st, como em Vande
   Veire e Kim 2020) ou para a ordem das músicas. Se quiser mantê-lo, trate-o como hipótese e teste por audição.
4. Troque o limiar fixo de BPM por um custo de estiramento por faixa (função de Ishizaki, com o ajuste dividido entre
   as duas faixas). Use echo_out ou corte quando o custo passar de um limite. O valor desse limite ainda precisa ser
   escolhido.
5. Para avaliar regra contra rede, faça testes A/B de escuta, como Chen 2022 e Vande Veire 2018. O acordo com o LLM
   não serve, porque o LLM segue o prompt.

---

## Tópico 3: classificador com classes desbalanceadas e poucos dados

### 3.1 PyTorch: `nn.CrossEntropyLoss` / `F.cross_entropy` (docs 2.15)

- **Parâmetro `weight`:** "If provided, the optional argument weight should be a 1D Tensor assigning weight to each
  of the classes. This is particularly useful when you have an unbalanced training set." e "weight (Tensor,
  optional) – a manual rescaling weight given to each class. If given, has to be a Tensor of size C."
- **Perda por exemplo** (alvo = índice de classe), com `reduction='none'`: l_n = − w_{y_n} · log( exp(x_{n,y_n}) / Σ_c
  exp(x_{n,c}) ) · 1{y_n ≠ ignore_index}.
- **Normalização com `reduction='mean'`:** ℓ = Σ_n l_n / Σ_n ( w_{y_n} · 1{y_n ≠ ignore_index} ). É uma média
  ponderada pelos pesos das classes, não por N.
- **`label_smoothing`:** "A float in [0.0, 1.0]. Specifies the amount of smoothing when computing the loss, where
  0.0 means no smoothing. The targets become a mixture of the original ground truth and a uniform distribution as
  described in Rethinking the Inception Architecture for Computer Vision. Default: 0.0." Não li o artigo citado;
  qualquer valor sugerido aqui seria escolha minha.
- `F.cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean',
  label_smoothing=0.0)` tem os mesmos parâmetros (docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html).

**Armadilha no automix.**
- `_forward_batch` chama `F.cross_entropy(style_logits, labels, reduction="none")` (`trainer.py:271`) e soma
  `mix_loss + _CLS_WEIGHT * cls_loss`.
- O laço faz `(per_loss * weights).sum() / weights.sum()` (`trainer.py:392`), com `weights` = pesos de **amostra**
  (1 para regra, 4 para revisados).
- Se você passar `weight=` com `reduction="none"`, cada termo de classificação fica multiplicado por w[y] e a
  normalização continua sendo a dos pesos de amostra. A escala efetiva do termo de classe muda: com pesos ~2,5 na
  classe rara, o `_CLS_WEIGHT` efetivo daquela classe vira ~0,9.
- Escolha uma: (a) renormalize o termo de classe por Σ w_{y_n}·s_n no lote; ou (b) mantenha os pesos de classe
  normalizados para média 1 sobre o conjunto de treino (como Cui et al. fazem, Σα_i = C).

### 3.2 scikit-learn: `compute_class_weight(class_weight='balanced')` (docs 1.9.1)

- "If “balanced”, class weights will be given by n_samples / (n_classes * np.bincount(y)) or their weighted equivalent
  if sample_weight is provided."
- "The “balanced” heuristic is inspired by Logistic Regression in Rare Events Data, King, Zen, 2001."
- `sample_weight`: "Only used when class_weight='balanced'". Isso permite incluir o `reviewed_weight` no cálculo.
- **(cálculo meu)** Só para os 15 revisados (bass_swap 9, echo_out 4, eq_blend 2): 15/(3·9) = 0,556; 15/(3·4) = 1,25;
  15/(3·2) = 2,50.
  - **Mas o conjunto de treino real é regra + revisados.** O platô de ~65% é a fração da classe majoritária nesse
    conjunto todo.
  - Os pesos têm de ser calculados sobre os rótulos que a perda vê, com `sample_weight` = 1 ou `reviewed_weight`.
- `TRANSITION_STYLES` tem mais classes que as observadas. O tensor do PyTorch precisa de C entradas, e classes
  ausentes precisam de peso explícito (ex.: 1,0). Não verifiquei como `compute_class_weight` se comporta quando
  `classes` inclui rótulos ausentes de `y`: passe apenas as presentes.

### 3.3 Cui, Jia, Lin, Song, Belongie — "Class-Balanced Loss Based on Effective Number of Samples" (CVPR 2019)

- **Número efetivo:** "Proposition 1 (Effective Number). E_n = (1−β^n)/(1−β), where β = (N−1)/N." (§3.2)
- **Peso:** fator "(1−β)/(1−β^{n_y})" na perda, com β ∈ [0,1). "Note that β = 0 corresponds to no re-weighting and
  β → 1 corresponds to re-weighing by inverse class frequency." Os pesos são normalizados para "∑ α_i = C" (§4).
- **Valores usados:** "β ∈ {0.9, 0.99, 0.999, 0.9999}" (§5.2). "The best β is 0.9999 on CIFAR-10 unanimously. But on
  CIFAR-100, datasets with different imbalance factors tend to have different and smaller optimal β." (§5.3)
- **(cálculo meu)** Para 9/4/2:

  | β | E_n (9 / 4 / 2) | peso normalizado (Σ = 3) |
  |---|---|---|
  | 0,9 | 6,13 / 3,44 / 1,90 | 0,50 / 0,89 / 1,61 |
  | 0,99 | 8,65 / 3,94 / 1,99 | 0,40 / 0,87 / 1,73 |
  | 0,999 | 8,96 / 3,99 / 2,00 | 0,39 / 0,87 / 1,74 (≈ inverso da frequência) |

  Com contagens de um dígito, só β ≤ 0,9 suaviza de forma visível. Fora isso, o método equivale ao `'balanced'` do
  scikit-learn, a menos de escala.

### 3.4 Lin, Goyal, Girshick, He, Dollár — "Focal Loss for Dense Object Detection" (ICCV 2017)

- **Fórmula:** "FL(p_t) = −(1−p_t)^γ log(p_t)" e a variante "FL(p_t) = −α_t(1−p_t)^γ log(p_t)" (§3.2).
- **γ:** "we found γ = 2 to work best in our experiments". Com γ=2, "an example classified with p_t = 0.9 would have
  100× lower loss compared with CE" (§3.2).
- **α:** "In general α should be decreased slightly as γ is increased (for γ = 2, α = 0.25 works best)" (§4.1). O
  benefício vem sobretudo de γ: "the best α's ranged in just [.25,.75]" (§5.1).
- **Contexto:** a perda foi feita para quando "Easily classified negatives comprise the majority of the loss and
  dominate the gradient" (§3.2). A normalização é pelo número de âncoras positivas, entre ~100 mil âncoras por imagem
  (§4.1).

**Relação com o automix.** Com 15 exemplos revisados, o problema não são milhares de exemplos fáceis dominando o
gradiente. É ter quase nenhum exemplo das classes raras. Focal loss não ataca isso. Os valores γ=2/α=0,25 não se
transferem.

### 3.5 Early stopping

- **Prechelt, "Early Stopping — But When?"** (Neural Networks: Tricks of the Trade, LNCS 1524, 1998; li o preprint do
  autor):
  - **GL (perda de generalização, em %):** GL(t) = 100·(E_va(t)/E_opt(t) − 1), onde E_opt(t) é o menor erro de
    validação até a época t. O critério GL_α para quando GL(t) > α.
  - **PQ:** usa o progresso de treino numa faixa de k épocas, P_k(t) = 1000·( Σ E_tr / (k·min E_tr) − 1 ). O
    critério PQ_α para no fim de uma faixa quando GL(t)/P_k(t) > α.
  - **UP_s:** "stop when the generalization error increased in s successive strips". Ele usa faixas de k = 5 épocas.
  - Em todos os casos, "the result of the training is then the set of weights that exhibited the lowest validation
    error E_opt(t)".
  - **Regras práticas:** "Use fast stopping criteria unless small improvements of network performance (e.g. 4%) are
    worth large increases of training time (e.g. factor 4)." / "To maximize the probability of finding a “good”
    solution […], use a GL criterion." / "To maximize the average quality of solutions, use a PQ criterion if the
    network overfits only very little or an UP criterion otherwise." (§2.2)
- **Goodfellow, Bengio, Courville, *Deep Learning* §7.8:**
  - "Every time the error on the validation set improves, we store a copy of the model parameters. When the training
    algorithm terminates, we return these parameters, rather than the latest parameters."
  - A **Algorithm 7.1** formaliza isso com paciência p ("the number of times to observe worsening validation set error
    before giving up") e devolve θ* e i*.
  - Sobre poucos dados: "Early stopping requires a validation set, which means some training data is not fed to the
    model. To best exploit this extra data, one can perform extra training after the initial training with early
    stopping has completed." A **Algorithm 7.2** reinicia e treina em todos os dados pelo número de passos escolhido.
    O livro observa que "there is not a good way of knowing whether to retrain for the same number of parameter
    updates or the same number of passes through the dataset".
- **Keras `EarlyStopping`** (keras.io/api/callbacks/early_stopping/):
  - Assinatura: `monitor="val_loss", min_delta=0, patience=0, …, baseline=None, restore_best_weights=False,
    start_from_epoch=0`.
  - "restore_best_weights: Whether to restore model weights from the epoch with the best value of the monitored
    quantity. If False, the model weights obtained at the last step of training are used."
  - "min_delta: Minimum change in the monitored quantity to qualify as an improvement".
  - "patience: Number of epochs with no improvement after which training will be stopped."
  - "start_from_epoch: Number of epochs to wait before starting to monitor improvement."

**Aplicação.**
- Hoje o treino roda todas as épocas com `CosineAnnealingLR` e guarda o estado final.
- A única validação disponível hoje é `rule_val`, com rótulos da regra (§3.6). Parar por ela selecionaria a rede que
  melhor imita a regra, não a que melhor reproduz as revisões.
- Guarde o melhor estado por **perda** de validação, calculada nas dobras de revisados do §3.6. Em dobras de poucos
  exemplos a acurácia anda em degraus grandes, e a perda é contínua.
- Restaure esse estado no fim.
- Nenhuma fonte dá um valor de paciência para este caso: o default do Keras é 0, e Prechelt usa faixas de 5 épocas.
  É um hiperparâmetro a escolher pela validação cruzada do §3.6.

### 3.6 Validação com poucos grupos: `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut` (scikit-learn 1.9.1, guia §3.1.2.4)

- **Quando usar:** "The i.i.d. assumption is broken if the underlying generative process yields groups of dependent
  samples." / "we need to ensure that all the samples in the validation fold come from groups that are not
  represented at all in the paired training fold."
- **GroupKFold:** "ensures that the same group is not represented in both testing and training sets […] GroupKFold
  makes it possible to detect this kind of overfitting situations."
- **StratifiedGroupKFold:** "The idea is to try to preserve the distribution of classes in each split while keeping
  each group within a single split. That might be useful when you have an unbalanced dataset so that using just
  GroupKFold might produce skewed splits." Ressalvas da mesma página:
  - "This split is suboptimal in a sense that it might produce imbalanced splits even if perfect stratification is
    possible. If you have relatively close distribution of classes in each group, using GroupKFold is better."
  - A estratificação foi criada "to workaround the aforementioned engineering problems rather than solve a
    statistical one" e "can artificially shrink the spread of the metric measured across cross-validation
    iterations".
- **LeaveOneGroupOut:** "each split holds out samples belonging to one specific group". É o mesmo que GroupKFold com
  `n_splits` = número de grupos.
- **Por que k-fold quando há poucos dados:** k-fold "does not waste too much data (as is the case when fixing an
  arbitrary validation set), which is a major advantage in problems such as inverse inference where the number of
  samples is very small." (guia §3.1)

**Aplicação.**
- Com 15 revisados em poucos pares, `LeaveOneGroupOut` sobre `pair_key` é o esquema natural: cada par sai uma vez.
- `StratifiedGroupKFold` só ajuda se houver pares suficientes para estratificar. Com eq_blend = 2 exemplos, alguma
  dobra ficará sem a classe.
- **O que o código faz hoje (verificado, `trainer.py:360-432`):**
  - `MIN_REVIEWED_FOR_VALIDATION = 25` e `MIN_REVIEWED_PAIRS_FOR_VALIDATION = 5` (`trainer.py:41-42`). Com 15
    revisados, `_split_by_pair` devolve todos para o treino e `rev_val` fica vazio.
  - `report.val_style_accuracy` vem de `_evaluate(..., rule_val, ...)`, só com rótulos da regra. Os campos
    `reviewed_val_net_agreement` / `reviewed_val_rule_agreement` só são preenchidos `if rev_val:`; com 15 revisados,
    o relatório ganha só uma nota.
  - `rule_val` sai de `_split` (`trainer.py:200-212`), que embaralha amostras individuais. As amostras de regra são
    pares `(a, b)` sorteados com reposição (`trainer.py:145-147`), então o mesmo par pode estar dos dois lados.
  - **Portanto o 58,6% é "imitar a regra" num split não agrupado.** O agrupamento por par que existe vale só para os
    revisados, e só a partir de 25.
- **Correção sugerida:** abaixo do mínimo, em vez de pular a validação dos revisados, rode `LeaveOneGroupOut` por
  `pair_key`, treinando um modelo por dobra. É caro, mas com 5–10 pares é viável. Separe também `rule_samples` por
  par `(a, b)` (ex.: `GroupKFold` com o par como grupo).

### 3.7 O que fazer com MUITO poucos exemplos

- **Varoquaux, "Cross-validation failure: small sample sizes lead to large error bars"** (NeuroImage 2018; li o
  preprint arXiv 1706.07581):
  - "sample sizes of many neuroimaging studies inherently lead to large error bars, eg ±10% for 100 samples. The
    standard error across folds strongly underestimates them." (resumo)
  - Tabela 1: limites de confiança de **±15% com 30 amostras**, ±10% com 100, ±6% com 300, ±3% com 1000. "Actual
    confidence bounds may be significantly larger in adverse situations such as with correlated observations or very
    unstable classifiers."
  - Sobre o esquema de validação: "Performing 50 repeated splits of 20% of the data yields slightly smaller error
    bars than leave one out […]. This cross-validation strategy should be preferred, but will not fix the problem of
    large error bars." (nota 2)
- **(cálculo meu, IC 95% exato de Clopper-Pearson)** para acurácia binomial:

  | acertos / n | IC 95% |
  |---|---|
  | 3/5 | 14,7% – 94,7% |
  | 2/4 | 6,8% – 93,2% |
  | 9/15 | 32,3% – 83,7% |
  | 17/29 | 38,9% – 76,5% |

  Esses são casos ideais (i.i.d.). Com janelas correlacionadas do mesmo par, o intervalo real é maior (Varoquaux).

**Aplicação.**
- Com ~15 exemplos, nenhum número único de validação distingue "rede melhor que a regra" de ruído.
- Reporte acordo rede-vs-revisão e regra-vs-revisão **pareados nas mesmas dobras** de LeaveOneGroupOut, com intervalo.
- Não use esse número para decidir sozinho se o checkpoint substitui a regra enquanto houver menos de algumas dezenas
  de revisões.
- A memória do projeto já registra que "style head locks onto majority class on small libraries". Os números acima
  explicam por que isso não aparece de forma confiável numa única divisão.

---

## Lacunas (o que não teve fonte primária, ou que não consegui ler)

- **Não encontrei estatística, em mixes reais, de quantas transições usam bass swap**, filtro, eco ou blend de EQ
  sem troca. Kim et al. 2020 deixa a análise de EQ como trabalho futuro. O DAFx 2022 e o NIME 2021 são de método.
- **Não encontrei limiar numérico** (diferença de BPM, compatibilidade de tom, sobreposição vocal, razão percussiva,
  salto de energia) para escolher a técnica de transição. Os números do código (9%, 16%, 0,50, 0,85, 0,30, 0,42,
  0,20/0,28) não têm fonte primária. Os de tempo são só compatíveis com Kim 2020 e Ishizaki 2009.
- **Não encontrei fonte para "tonalidade incompatível → filter_sweep"** nem para "→ echo_out". O guia do Mixed In Key
  e o blog da Native Instruments não falam de técnica para tons em choque.
- **Echo out para BPM ou gênero abrupto e para vocais:** só entrevistas e texto editorial do blog da Pioneer DJ.
- **Não encontrei manual oficial da Pioneer DJ/AlphaTheta ou do Traktor** que prescreva quando usar bass swap, filtro
  ou eco. O manual do Traktor cobre só a compatibilidade de tom.
- **Textos que não consegui ler por inteiro:**
  - Schwarz & Fourer, CMMR 2019/LNCS 2021: o HAL bloqueou acesso automatizado; li o resumo do UnmixDB e o artigo
    seguinte de 2024.
  - Kim, Yang, Nam, NIME 2021: só o resumo, pela OpenAlex.
  - Gebhardt et al. 2016: só o resumo; a MDPI bloqueou.
  - Zehren et al., Computer Music Journal 2023: não li, só o preprint de 2020.
  - Fowler/Rice, PoEAA cap. 16: li só a página do catálogo, que não descreve o número de versão.
  - Szegedy et al. (label smoothing): citado pela doc do PyTorch, não lido.
- **FastAPI/Starlette:** a documentação não menciona cancelamento nem progresso de background tasks. Ausência na
  doc, não proibição.
- **Comportamento de `compute_class_weight` com classes ausentes em `y`:** não verifiquei.
- **Interrupção de chamada HTTP bloqueante ao LLM:** não pesquisei a doc do cliente HTTP usado.

---

## Referências

### Tópico 1
- IETF. **RFC 9110 — HTTP Semantics.** R. Fielding, M. Nottingham, J. Reschke (eds.), jun. 2022. §8.8.1, §8.8.3,
  §8.8.3.1, §13.1.1, §15.5.10, §15.5.13. https://www.rfc-editor.org/rfc/rfc9110 (texto em
  https://www.rfc-editor.org/rfc/rfc9110.txt)
- IETF. **RFC 6585 — Additional HTTP Status Codes.** M. Nottingham, R. Fielding, abr. 2012. §3.
  https://www.rfc-editor.org/rfc/rfc6585
- Fowler, M. (padrão de D. Rice). **Optimistic Offline Lock**, catálogo de *Patterns of Enterprise Application
  Architecture* (2002/2003), cap. 16. https://martinfowler.com/eaaCatalog/optimisticOfflineLock.html
- SQLAlchemy 2.0 Documentation. **Configuring a Version Counter.** https://docs.sqlalchemy.org/en/20/orm/versioning.html
- Python 3.15.2 Documentation. **threading — Thread-based parallelism** (Thread objects; Event objects).
  https://docs.python.org/3/library/threading.html
- Python 3.15.2 Documentation. **concurrent.futures — Launching parallel tasks** (Executor.shutdown; Future.cancel).
  https://docs.python.org/3/library/concurrent.futures.html
- Python 3.15.2 Documentation. **Library and Extension FAQ — What kinds of global value mutation are thread-safe?**
  https://docs.python.org/3/faq/library.html
- FastAPI. **Background Tasks** (seção Caveat). https://fastapi.tiangolo.com/tutorial/background-tasks/
- Starlette. **Background Tasks.** https://starlette.dev/background/

### Tópico 2
- Kim, T.; Choi, M.; Sacks, E.; Yang, Y.-H.; Nam, J. **A Computational Analysis of Real-World DJ Mixes using
  Mix-To-Track Subsequence Alignment.** ISMIR 2020, pp. 764–770. https://arxiv.org/abs/2008.10267
- Kim, T.; Yang, Y.-H.; Nam, J. **Reverse-Engineering The Transition Regions of Real-World DJ Mixes using Sub-band
  Analysis with Convex Optimization.** NIME 2021. https://doi.org/10.21428/92fbeb44.4b2fc7b9 (só o resumo)
- Kim, T.; Yang, Y.-H.; Nam, J. **Joint Estimation of Fader and Equalizer Gains of DJ Mixers Using Convex
  Optimization.** DAFx 2022 (DAFx20in22), pp. 312–319. https://mac.kaist.ac.kr/pubs/KimYangNam-dafx2022.pdf
- Schwarz, D.; Fourer, D. **Methods and Datasets for DJ-Mix Reverse Engineering.** CMMR 2019 / LNCS 2021.
  https://doi.org/10.1007/978-3-030-70210-6_2 ; HAL https://hal.science/hal-02172427 (texto completo não lido)
- Schwarz, D.; Fourer, D. **UnmixDB: A Dataset for DJ-Mix Information Retrieval.** Dataset, Zenodo, 2018 (evento
  não verificado).
  https://doi.org/10.5281/zenodo.1422384
- André, É. P.; Fourer, D.; Schwarz, D. **DJ Mix Transcription with Multi-Pass Non-Negative Matrix Factorization.**
  arXiv 2410.04198, 2024. https://arxiv.org/abs/2410.04198
- Zehren, M.; Alunno, M.; Bientinesi, P. **Automatic Detection of Cue Points for DJ Mixing.** arXiv 2007.08411,
  2020. https://arxiv.org/abs/2007.08411
- Chen, B.-Y.; Hsu, W.-H.; Liao, W.-H.; Martínez Ramírez, M. A.; Mitsufuji, Y.; Yang, Y.-H. **Automatic DJ
  Transitions with Differentiable Audio Effects and Generative Adversarial Networks.** ICASSP 2022.
  https://arxiv.org/abs/2110.06525
- Vande Veire, L.; De Bie, T. **From raw audio to a seamless mix: creating an automated DJ system for Drum and
  Bass.** EURASIP Journal on Audio, Speech, and Music Processing 2018:13. https://doi.org/10.1186/s13636-018-0134-8
  (PDF: https://biblio.ugent.be/publication/8577611/file/8577612.pdf)
- Ishizaki, H.; Hoashi, K.; Takishima, Y. **Full-Automatic DJ Mixing System with Optimal Tempo Adjustment based on
  Measurement Function of User Discomfort.** ISMIR 2009, pp. 135–140. https://doi.org/10.5281/zenodo.1418231
- Kell, T.; Tzanetakis, G. **Empirical Analysis of Track Selection and Ordering in Electronic Dance Music using
  Audio Feature Extraction.** ISMIR 2013, pp. 505–510. https://archives.ismir.net/ismir2013/paper/000210.pdf
- Gebhardt, R. B.; Davies, M. E. P.; Seeber, B. U. **Psychoacoustic Approaches for Harmonic Music Mixing.** Applied
  Sciences 6(5):123, 2016. https://doi.org/10.3390/app6050123 (só o resumo)
- Mixed In Key LLC. **Harmonic Mixing Guide** (set. 2024). https://mixedinkey.com/harmonic-mixing-guide/
- Native Instruments. **Traktor Pro Manual — Global Concepts (Harmonic Mixing).**
  https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/global-concepts
- Native Instruments. **Harmonic mixing rules (and how to break them)** (16/07/2019).
  https://www.native-instruments.com/blogs/blog/harmonic-mixing-rules-and-how-to-break-them
- Pioneer DJ (R. Keeling). **We uncover the mixing techniques behind every major genre.**
  https://blog.pioneerdj.com/djtips/we-uncover-the-mixing-techniques-behind-every-major-genre/
- Pioneer DJ (R. Keeling). **How DJs think about tempo (and genre).**
  https://blog.pioneerdj.com/djtips/how-djs-think-about-tempo-and-genre/

### Tópico 3
- PyTorch 2.15. **torch.nn.CrossEntropyLoss.** https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html
- PyTorch 2.15. **torch.nn.functional.cross_entropy.**
  https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html
- scikit-learn 1.9.1. **sklearn.utils.class_weight.compute_class_weight.**
  https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html
- scikit-learn 1.9.1. **User Guide §3.1 Cross-validation** (§3.1.2.4 grouped data; GroupKFold;
  StratifiedGroupKFold; LeaveOneGroupOut). https://scikit-learn.org/stable/modules/cross_validation.html
- Cui, Y.; Jia, M.; Lin, T.-Y.; Song, Y.; Belongie, S. **Class-Balanced Loss Based on Effective Number of
  Samples.** CVPR 2019. https://arxiv.org/abs/1901.05555
- Lin, T.-Y.; Goyal, P.; Girshick, R.; He, K.; Dollár, P. **Focal Loss for Dense Object Detection.** ICCV 2017.
  https://arxiv.org/abs/1708.02002
- Prechelt, L. **Early Stopping — But When?** In: *Neural Networks: Tricks of the Trade*, LNCS 1524, Springer, 1998.
  Preprint: https://page.mi.fu-berlin.de/prechelt/Biblio/stop_tricks1997.pdf
- Goodfellow, I.; Bengio, Y.; Courville, A. **Deep Learning**, MIT Press, 2016. Cap. 7, §7.8 Early Stopping,
  Algorithms 7.1–7.2. https://www.deeplearningbook.org/contents/regularization.html
- Keras. **EarlyStopping.** https://keras.io/api/callbacks/early_stopping/
- Varoquaux, G. **Cross-validation failure: small sample sizes lead to large error bars.** NeuroImage 180, 2018.
  Preprint: https://arxiv.org/abs/1706.07581

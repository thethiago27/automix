# Pesquisa: mashups entre músicas durante a transição

**Data:** 2026-11-23.

**Escopo.** Base verificável para criar mashups dentro de uma transição do `automix`. Exemplo: a voz de A sobre o
instrumental de B por algumas frases. O documento cobre seis perguntas:
- que tipos de mashup existem;
- como escolher o trecho;
- quanto dá para mudar o tom e o andamento;
- se a separação de voz aguenta;
- em que volume a voz entra;
- o que os produtos de DJ fazem.

**Método.**
- **Leitura direta.** Li as fontes primárias (PDFs, páginas oficiais, código-fonte) a partir de cópias baixadas nesta
  sessão. Equações e tabelas que o texto extraído perdeu foram lidas em imagens renderizadas das páginas.
- **Notação.**
  - Citações entre aspas são literais, no idioma original.
  - **(cálculo meu)** marca contas minhas sobre números das fontes.
  - **(inferência minha)** marca conclusões que nenhuma fonte afirma diretamente.
  - Quando li só o resumo, digo isso.
- **Fora do texto.** O que não consegui ler está em "O que não encontrei", não no corpo.
- **Referências ao código.** Todas as referências `arquivo:linha` valem para o commit `35de673` (HEAD nesta data). O
  código não foi alterado.

**Nível de evidência** (marcado em cada afirmação):
- `[E1]`: estudo com teste de audição.
- `[E2]`: estudo sem avaliação perceptual (só métrica objetiva ou análise).
- `[M]`: manual, página oficial ou código de fornecedor. Diz o que o produto faz, não prova qualidade.
- `[MUS]`: musicologia, usada só para definições.

**Cuidado ao comparar números.** Os testes usam escalas diferentes: 0–10, 1–5, 1–7, 0–4 e 0–100. Não compare notas
de um estudo com as de outro.

---

## Resumo: o que fazer no código

Em ordem de força da evidência.

### 1. Forma do mashup: a voz de uma faixa sobre o instrumental da outra, nunca duas vozes juntas por muito tempo

**Evidência.**
- **Lee et al. 2015** `[E1]`, N=27 **(cálculo meu: 21+6)**, escala de 7 pontos.
  - Teste: manter a voz principal de uma mesma música enquanto a base troca (Caso 2) contra trocar a voz e manter a
    base correlacionada (Caso 3).
  - Resultado: o Caso 2 foi preferido, com p=0,000 no total do teste de Wilcoxon pareado (Fig. 6). Com Bonferroni, o
    limite é p<0,005.
  - Limite: foram usadas multipistas originais de 104 músicas, sem separação de fontes.
- **AutoMashUpper** `[E1]`, N=15. A correlação entre mashability e prazer do ouvinte cai de r=0,66 sem sobreposição
  de vozes para r=0,35 com sobreposição (Fig. 10). Alguns participantes "did not enjoy overlapping vocal parts".
  - Os autores **não** recomendam proibir a sobreposição: "attempting to remove all vocal overlap could eliminate
    potentially enjoyable mashups".
- **Mosaikbox** `[E1]`, N=30, escala 1–5.
  - Regras de stems: atenuar a voz da faixa que já tocava quando as vozes se cruzam por mais de 2 s; mexer no stem de
    bateria quando o ritmo é pouco compatível.
  - Resultado: a nota média de transição subiu de 3,076 (MBbase) para 3,457 (MBstem), p<0,0001 (Tabelas 2–3).
  - Limite: só drum and bass.
- **Boone 2013** `[MUS]`: "two vocal lines do not sound simultaneously for any length of time—at least in all the
  examples known to this author".

**No código.**
- O modo `vocal_bridge_a` (`src/automix/render/engine.py:739-755`) já mantém a voz de A enquanto os instrumentos
  trocam, segurando a voz de B quando há choque.
- `_detect_active_vocal_mask` (`engine.py:630`) já usa os parâmetros do Mosaikbox: −40 dBFS e 400 ms.

**O que fazer.** Um modo "mashup" é a extensão natural de `vocal_bridge_a`: por N batidas, a voz de A soa sobre
bateria, baixo e "other" de B, com a voz de B mutada **(inferência minha)**.

### 2. Escolher o trecho por compatibilidade medida batida a batida, não só pela tonalidade global

**Evidência.**
- **AutoMashUpper** `[E1]`.
  - Fórmula: mashability = similaridade harmônica (cosseno de croma, com transposições) + 0,2 × ritmo + 0,2 ×
    equilíbrio espectral + bônus α=0,2 quando o andamento está dentro de η=0,3.
  - Resultado: o candidato mais bem ranqueado teve nota 6,7, o do meio 4,7 (p<.005) e o pior 4,3. Entre o do meio e o
    pior não houve diferença (p=.65). Ou seja, o ranking acerta o topo, não o meio.
- **Gebhardt et al. 2016** `[E1]`, N=34: o tom detectado pelo Traktor bateu com o de um especialista em só 6 de 20
  trechos.
- **Pérez 2020** `[E1, dissertação]`: TIV batida a batida ficou em 1º num ranking de preferência (worth 2,194). O erro
  padrão é de ~0,31, então posições vizinhas não se separam com folga.
- **Neural Loop Combiner** `[E1]`, N=116: "perceptually compatible loops are not necessarily similar in content".

**No código.**
- `harmonic_compatibility` (`src/automix/domain/harmony.py:155`) decide pelo tom global e por notas fixas da roda de
  Camelot.
- As notas de `_raw_compatibility` (`harmony.py:128-152`: 0,94, 0,92, 0,80…) **não têm fonte** em nada que li.
- `tiv_beatwise_similarity` (`harmony.py:231`) já existe.

**O que fazer.** Para o mashup, medir a compatibilidade batida a batida na janela candidata. Usar TIV e/ou croma com
as transposições candidatas, como nas Eqs. 2–4 do AutoMashUpper.

### 3. Tom e andamento: limites por precedente, não por limiar perceptual

**Nenhuma fonte lida dá um limiar perceptual, em semitons, para mudar o tom de voz cantada.** O que existe são
escolhas de projeto em artigos revisados:

| Fonte | Limite usado | Motivo declarado |
|---|---|---|
| AutoMashUpper (TASLP 2014, §III-A) | exemplo de faixa de busca: "e.g. q ∈ −6,...,+6 semitones" | nenhum motivo de qualidade; o resumo diz que o sistema "allows users to define ranges for key shifts and tempo" |
| Gebhardt et al. 2016 | ±6 st em passos de 1/8 st (97 deslocamentos) | trechos curtos de house, harmonicamente simples, **sem voz**; os autores dizem que voz ficou para trabalho futuro |
| Huang et al. 2021 | ±3 st de tom; razão de andamento em [0,8, 1,2] | "to avoid artefacts that can be caused by large amounts of pitch-shifting and time-stretching" |
| Hybrid Demucs (Défossez 2021, aumento de dados) | <3 st e <15% de andamento | "In order to limit artifacts" |
| Mosaikbox (§4.3, conjunto de dados) | andamento até ±8% | "Due to the tempo 'lock-in', only songs with a tempo tolerance of maximum ±8% are considered" |
| AutoMashup (Delabaere et al. 2025) | filtro do conjunto de dados: até 2 st de dó | "to minimize the potential artifacts introduced by repitching in mashups" |

**No código hoje.**
- `harmonic_compatibility` só testa ±1 semitom (`harmony.py:166-170`), mais restrito que todos os precedentes.
- O Rubber Band já roda no motor Finer (`OptionEngineFiner`) com preservação de formantes (`src/automix/dsp/stretch.py:49-62`):
  - O código do pedalboard liga `high_quality` a `OptionEngineFiner` e `preserve_formants` a
    `OptionFormantPreserved`.
  - É o que a documentação do Rubber Band recomenda para voz.
- O alinhamento de andamento já é ancorado nas batidas: `warp_to_tempo_ramp` (`stretch.py:137`, usado em
  `engine.py:1178-1179`) faz cada batida da origem cair na grade de destino. Isso evita o problema que Huang et al.
  relatam com stretch global ("beat phase mismatches in the later measures").

**Andamento** (Roberts & Paliwal 2020, `[E1]`, 263 participantes):
- "All methods show improvement in quality as β approaches 1".
- Desacelerar soa pior do que acelerar na mesma proporção.
- Limite: o Rubber Band não está entre os métodos testados.

### 4. Separação: só Demucs; não fazer mashup com o fallback DSP

**Evidência.**
- **SDR do modelo usado.** O repo usa `htdemucs` (`src/automix/analysis/stems.py:122` e `:132`). Na Tabela 1 do
  artigo do HT Demucs, a voz tem 8,93 dB; a versão `htdemucs_ft` tem 9,20 dB. Pelo README, a versão `_ft` leva "4
  times more time".
- **Notas de ouvintes, só para o Hybrid Demucs v3.** Não há notas de ouvintes para o `htdemucs`. No v3 `[E1]`:
  - qualidade da voz separada: 2,55/5, contra 4,18 da voz original;
  - ausência de vazamento: 2,88, contra 4,43 (Tabelas 4–5).
- **Wierstorf et al. 2017** `[E1]`. "some source separation algorithms are able to increase the level of the vocals by
  up to 6 dB at the cost of introducing a small but perceptible degradation in sound quality", e "In nearly all cases, increasing the vocal level by 12 dB
  degraded sound quality".

**O que fazer** (inferência minha):
- **Separador.** No mashup, o instrumental de A sai por inteiro e a voz separada fica exposta sobre outra música. Isso
  passa do que foi testado (+12 dB). Por isso o mashup deve usar o separador neural e limitar duração e volume da voz.
- **Fallback DSP.** O fallback (`stems.py:67-113`) é só um filtro de banda no canal central. Nenhuma fonte o avalia.
  Com ele ativo, o modo mashup deve ficar desligado.

### 5. Volume e espectro da camada de voz

**Evidência.**
- **AutoMashUpper e Lee 2015.** Os dois igualam o volume da camada nova ao da base com Replay Gain antes de mixar
  `[E1, como parte do sistema]`.
- **De Man et al. 2014** `[E2]`, 8 músicas × 8 engenheiros estudantes. A voz principal fica em "−2.7 ± 1.6 LU" em
  relação ao loudness **da mixagem inteira** ("target loudness of about −3 LU"). Não é a relação voz/acompanhamento.
- **Mosaikbox** `[E1, como parte do sistema]`. Usa bass swap estendido aos agudos e corta os médios da faixa que já
  tocava quando os timbres diferem.

**No código.** `_apply_stem_transition_shaping` (`engine.py:702`) usa curvas de ganho fixas e não mede o loudness da
voz.

**O que fazer.** Medir o loudness da voz de A e do instrumental de B e ajustar o ganho da voz. Os −3 LU de De Man
servem de alvo inicial, não de regra **(inferência minha)**.

### 6. Duração e alinhamento

**Evidência.**
- **AutoMashUpper.** As seções começam no downbeat e duram um número inteiro de compassos, "typically, 2, 4, or 8". A
  segmentação favorece 2, 4, 8 e 16 downbeats, e o teste de audição usou 32 batidas.
- **Boone.** O mashup básico usa trechos longos, "typically at least an entire verse or chorus".

**No código.** `snap_to_phrase` (`src/automix/domain/beatgrid.py:241`) já é usado em `planner/cue_selector.py:192-226`.

**O que fazer.** O mashup deve começar e terminar em fronteira de frase de 4 ou 8 compassos **(inferência minha,
apoiada pelas segmentações acima)**.

### 7. Citações erradas no código (só registro; o código não foi alterado)

**"Yeh et al. 2026".**
- `engine.py:709` e `engine.py:757` citam o artigo para a "entrada escalonada canônica (drums -> bass -> other ->
  vocals)".
- O artigo ("Rethinking Automatic Music Mixing as Sequential Stem Blending", ISMIR 2026) é sobre **mixagem de
  produção**. Os testes usam Rock, Pop e Jazz.
- A ordem "drums → bass → guitar → keys → strings → vocals → other" é a **ordem em que o modelo processa os stems**,
  não a ordem de entrada dos stems numa transição de DJ.
- Não encontrei fonte para a ordem de entrada em transição.

**Pesos TIV.** `harmony.py:214-215` atribui os pesos a "Bernardes et al. 2016". Os valores {3, 8, 11.5, 15, 14.5,
7.5} são os `wa(k)` do TIV.lib (Ramires et al. 2020, Eq. 1).

**Rugosidade.**
- `_gebhardt_g` (`harmony.py:252`) bate com a Eq. 1 de Gebhardt et al.
- `_erb_hz` (`harmony.py:247`) usa outra fórmula de ERB, a de Glasberg & Moore. Gebhardt usa a Eq. 4: "ERB( ¯f ) =
  6.23(10−3 ¯f )2 + 93.39(10−3 ¯f ) + 28.52".
- `erb_roughness_proxy` (`harmony.py:282`) aplica a curva sobre o cromagrama, e não sobre parciais senoidais como no
  artigo. Então é um proxy não validado.

---

## 1. O que é um mashup

- **Boone 2013** (*Music Theory Online* 19.3) `[MUS]`.
  - Classifica os mashups em quatro tipos: "the basic mashup, the cover mashup, the paint palette mashup, and the
    megamix mashup".
  - **Mashup básico:** "combines two or three songs, all recognizable, in a primarily vertical fashion, and uses no
    new material". É "by far the most common type". Com duas músicas, "it is often referred to in the community as an
    'A vs. B' or 'A + B' mashup".
  - **Exemplo de transposição real:** a voz de Christina Aguilera (fá menor) foi "transposed … down a half step to E
    minor" para caber no instrumental dos Strokes (sol maior).
  - **DJ ao vivo:** sets como os de Girl Talk "can be described as improvised mashups".
- **Brøvig-Hanssen & Harkins 2012** (*Popular Music* 31(1), 87–104) `[MUS]`, só o resumo lido.
  - Dois princípios: "contextual incongruity of recognisable samples and musical congruity between the mashed tracks".
  - Efeito buscado: "these two songs should definitely not work together … but they do!".

**Consequência para o produto** (inferência minha): o mashup precisa de duas coisas ao mesmo tempo. Uma é congruência
musical (tom, ritmo, frase). A outra é reconhecibilidade, por isso o trecho emprestado deve ser marcante (refrão,
gancho vocal), não qualquer trecho.

## 2. Como escolher o trecho

### 2.1 AutoMashUpper (Davies, Hamel, Yoshii & Goto; ISMIR 2013 e *IEEE/ACM TASLP* 22(12), 2014) `[E1]`

**Segmentação.**
- As seções "begin on downbeats and whose duration is a complete number of bars (typically, 2, 4, or 8)".
- A segmentação "rewards durations of 2, 4, 8 and 16 downbeats".
- Assume andamento aproximadamente constante e compasso 4/4.

**Componente harmônico** (Eqs. 2–4).
- Cosseno entre cromas sincronizados às batidas, testando transposições "q ∈ −6,...,+6 semitones".
- M_H,n(k) = max_q H_n(q,k); Q_n(k) = −argmax_q H_n(q,k).

**Componente rítmico** (Eq. 5). Funções de onset de bumbo e caixa amostradas em "12 equal positions" por batida, o
que dá um vetor de 24 dimensões por batida.

**Equilíbrio espectral** (Eqs. 6–7).
- Loudness por batida em três bandas: "up to 220 Hz", "220-1760 Hz", "above 1760 Hz".
- β_k = (1/K_p) Σ L_i,p + L_n,k, normalizado para somar 1; M_L,n(k) = 1 − std(β_k).

**Combinação** (Eqs. 8–9).
- M_n(k) = w_H M_H + w_R M_R + w_L M_L, com "w_H = 1, w_R = 0.2 and w_L = 0.2". Os autores escolheram esses pesos "in
  our informal testing".
- Bônus "α = 0.2" se |1 − |T_i/T_n|| ≤ η, com η "(default value 0.3)".

**Andamento.**
- Prefere o fator de stretch menor, usando a relação de oitava de andamento (70 ↔ 140 BPM): "this will represent the
  smaller time-scaling factor (and would hence minimize any artefacts introduced from time-stretching)".
- O stretch é dinâmico, ancorado nas batidas: "Rubberband calculates a dynamic time-stretching factor".

**Tom.**
- O pitch-shift é feito com Rubberband e inclui correção de afinação.
- A etapa é pulada se "the ratio of the tunings is small (i.e., within 0.5% of one another)".

**Volume.** "we estimate the perceptual loudness of both sections using Replay Gain … and scale the amplitude of the
best matching section so the two are equal".

**Teste de audição** (§V).
- Desenho: 15 participantes; 12 trechos de 32 batidas de uma coleção de 90 músicas, cada um com 3 versões (melhor,
  média e pior mashability), num total de 36 estímulos; escala 0–10.
- Notas: "6.7, 4.7 and 4.3"; topo contra meio "(p < .005)"; meio contra pior "(p = .65)".
- Correlação: r=0,49 (p<.005) no geral, r=0,66 sem sobreposição vocal e r=0,35 com sobreposição (Fig. 10).
- Um mashup bem ranqueado levou nota 3,6 por "prominent overlapping vocals" e por acordes que mudavam fora do downbeat.

### 2.2 Lee, Lin, Yao, Lee & Wu (ISMIR 2015) `[E1]`

**Mashability vertical** (Eqs. 1–3).
- Equilíbrio de taxa de mudança harmônica: w_t = 1 − |ξ_p − (1 − ξ_q)|. Exemplo dos autores: "If harmonic change
  rate of a background unit is 0.7, we tend to find a lead unit whose harmonic change rate is closer to 0.3".
- Peso de volume: w_v = 1 se a ≥ η/2; senão, ½ + a/η. Aqui a = batidas audíveis acima de −40 dB e η = total de
  batidas.
- Combinação: S_v = S_c · w_t · w_v + w_τ, em que w_τ é um bônus de andamento parecido com o α do AutoMashUpper.

**Limiares.**
- "We take 0.8478 as the threshold δ".
- No estágio horizontal, α e β "are set to 0.6422 and 0.5740, respectively". α corta a lista horizontal R_h e β, a
  vertical R_v.

**Geração.**
- Pitch-shift das unidades de voz para o tom-alvo com Rubberband.
- Volume das unidades de voz ajustado ao da base com Replay Gain.
- Stretch com phase vocoder.
- Crossfade de uma batida entre unidades.

**Testes de audição.**
- Teste 1: N=27 **(cálculo meu: "21 males and 6 females")**, escala de 7 pontos.
  - p-valores do total, na ordem da legenda da Fig. 6: Caso 0 (sem transição) × 1: p=0,001; 1 × 2: p=0,000;
    2 × 3: p=0,000; 3 × 4: p=0,004.
  - Conclusão: "bridging two GBUs with no relation via one lead track is more acceptable than concatenating two GBUs
    with high correlation but with the lead units do not stay in the same track".
- Teste 2: N=24 **(cálculo meu: 18+6)**, sistema dos autores contra AutoMashUpper: p=0,000 no total.
  - Ressalva: o AutoMashUpper foi reimplementado pelos autores só com a parte harmônica e recebeu o peso de volume deles.

### 2.3 Sistemas aprendidos (comparação com o AutoMashUpper)

- **Neural Loop Combiner** (Chen, Smith & Yang, ISMIR 2020) `[E1]`.
  - Teste: 116 participantes, escala Likert de 5 pontos.
  - A nota de "Matchness" foi 4,0 para "CNN + reverse", contra 3,15 das combinações originais. A diferença contra as
    originais teve "p-value < 0.001" em várias métricas.
  - O AutoMashUpper "performs least well in almost all the evaluation metrics".
- **Huang et al.** (AAAI 2021, `arXiv:2103.14208`) `[E1]`.
  - Teste: 40 sujeitos, escala 1–5.
  - O PreMixNet+LSRO foi o melhor. Os modelos superam o AutoMashUpper "by a large margin on 'overall' and on harmony".
  - Usa rótulo virtual "(0.5, 0.5)" para dados não rotulados (LSRO).
  - Ponto prático: "time-stretching by Rubberband is performed globally, leading to beat phase mismatches in the later
    measures".
- **Stem-JEPA** (Riou et al., ISMIR 2024, `arXiv:2408.02514`).
  - Recuperação de stems `[E2]` (Tabela 1): R@1 de 33,0%, contra 1,0% do AutoMashUpper. A mediana do rank normalizado
    é 0,5%.
  - Diferença entre stems: "drums" (R@1 ≃ 25%) contra "other" (R@1 ≃ 45%). Os autores oferecem só uma "plausible
    explanation": haveria mais padrões de bateria que servem a uma mesma mix.
  - Teste com 23 participantes `[E1]`, notas 0–100: os stems recuperados ficaram com "approximately double" da nota dos
    aleatórios.
- **COCOLA** (Ciranni et al., ICASSP 2025, `arXiv:2404.16969`).
  - Classificação de pares coerentes `[E2]`: acurácia de 93,87% no MUSDB18-HQ, com K=2 (escolher o par certo entre 2;
    o acaso dá 50%) **(cálculo meu)**.
  - Teste com 41 participantes `[E1]`, notas 0–4: correlação com as notas "r = 0.54 (p < 0.01)".
- **AutoMashup** (Delabaere et al., GRETSI'25, `arXiv:2508.06516`) `[E2]`.
  - Pipeline: Demucs, Allin1 (estrutura, batidas, tom) e Pyrubberband. Alinha seções equivalentes ("verse with verse,
    chorus with chorus").
  - Assimetria: as similaridades de embeddings **CLAP/MERT** entre "voz de A × instrumental de B" e o inverso são
    assimétricas. Os próprios autores dizem que esses embeddings "fail to capture the musical coherence required".
  - Não há teste perceptual: o uso do COCOLA foi checado só contra "our own qualitative assessments".
- **MixMash** (Maçãs, Rodrigues, Bernardes & Machado, 2019) `[E2]`. Ferramenta de visualização; o artigo relata só
  "an initial informal evaluation".

## 3. Harmonia e tom

- **Gebhardt, Davies & Seeber 2016** (*Applied Sciences* 6(5):123) `[E1]`.
  - Método: varre "±6 semitones (in 1/8th semitone steps)" e escolhe o deslocamento de menor rugosidade e/ou maior
    consonância.
  - Teste: "34 normal hearing listeners".
  - Conclusão: "mixes based on a minimum degree of roughness were perceived as significantly more pleasant than those
    aligned according to musical key".
  - Mudam o tom de **um** só trecho, para que só ele tenha artefatos.
  - Limitações declaradas: "very short and harmonically-simple musical excerpts"; "We have also yet to consider the
    role of music with vocals and how to examine the potentially unnatural results that arise from pitch shift
    singing".
  - Detecção de tom: o Traktor bateu com o especialista em 6 de 20 trechos, e o tom do trecho bateu com o da faixa
    inteira em 8 de 20.
  - Curva de rugosidade (Eq. 1): g(y) = (e · (y/0.25) · exp(−y/0.25))² para y < 1,2. Aqui y = |f_j − f_i| / ERB(f̄),
    com ERB pela Eq. 4.
- **TIV.lib** (Ramires, Bernardes, Davies & Serra 2020) `[E2]`.
  - T(k) = w_a(k) · DFT do croma normalizado, k=1..6, com "wa(k) = {3, 8, 11.5, 15, 14.5, 7.5}".
  - Esses pesos "comply with empirical ratings of dyad consonance" e refletem "an average spectrum of orchestral
    instruments".
- **Pérez Fernández 2020** (dissertação UPF) `[E1, não é artigo revisado]`.
  - Dados: 682 loops, 551 comparações pareadas, modelo Plackett-Luce.
  - Worths: tiv_beatwise 2,194; tiv_whole 1,739; inharmonicity 1,656; tiv_framewise 1,040; mashability 0,996;
    hutchinson 0,799; roman_diss (Gebhardt) 0,505; mashability_onlyh 0,467; p_harmon 0,263; e_dissonance 0 (referência).
  - O erro padrão fica entre 0,31 e 0,34 em todos, então só diferenças grandes são confiáveis **(inferência minha)**.
- **Mixed In Key, guia de harmonic mixing** `[M]`. Mesmo tom; "one number up/down on the wheel"; "keep the same number,
  but change the letter". "Energy boost" aparece só como título de link, sem regra no texto lido.

## 4. Mudar o tom de uma voz isolada

- **Rubber Band, notas de integração** `[M]`: "If you are pitch-shifting vocals, or mixes including vocals, and wish to
  avoid the chipmunk effect, also add OptionFormantPreserved". Um dos exemplos oficiais combina `OptionEngineFiner` com
  `OptionFormantPreserved` para voz.
- **pedalboard, código-fonte (`TimeStretch.h`)** `[M]`.
  - `high_quality` → `OptionEngineFiner`; senão `OptionEngineFaster`. `preserve_formants` → `OptionFormantPreserved`.
    `OptionPitchHighQuality` está sempre ligado.
  - Docstring: "preserve_formants allows shifting the pitch of notes without substantially affecting the pitch profile
    (formants) of a voice or instrument".
  - Na versão instalada (0.9.26), `preserve_formants` vem `True` por padrão.
  - Limite: mudanças de stretch ou tom "more frequent than once every 1,024 samples … will not have any effect".
- **Santacruz et al. 2016** (*Applied Sciences* 6(11):368) `[E1]`, 23 participantes.
  - Achado: "If the pitch shifting is performed without changing the first formant, the vowel seems to loose thickness
    and becomes breathy, especially in higher notes, according to our observations".
  - Ou seja, preservar todos os formantes não é natural para deslocamentos grandes. A avaliação objetiva usou
    deslocamentos de uma oitava.
  - Consequência **(inferência minha)**: deslocamentos pequenos são mais seguros, mesmo com preservação de formantes.
- **Limiar em semitons:** não encontrado (ver tabela no Resumo §3).

## 5. Mudar o andamento

- **Roberts & Paliwal 2020** (*JASA* 148(1):201–210) `[E1]`.
  - Dados: "42,529 file ratings were collected from 263 participants".
  - "All methods show improvement in quality as β approaches 1".
  - "the slower of the pair is lower in quality, suggesting that slowing a file down is perceptually more difficult than
    increasing its speed".
  - O Rubber Band não aparece no artigo (zero ocorrências de "rubber").
- **Driedger & Müller 2016** (*Applied Sciences* 6(2):57) `[E2]`, revisão.
  - WSOLA e phase vocoder preservam bem sinais harmônicos, mas "introduce noticeable artifacts when modifying
    percussive signals".
  - Combinar métodos após separar componentes harmônicos e percussivos pode "substantially reduce artifacts".
- **Repo.** `warp_to_tempo_ramp` (`stretch.py:137-190`) ancora as batidas e limita a velocidade instantânea a
  [0,5, 2,0] (`stretch.py:179`).

## 6. Qualidade da separação de voz

**HT Demucs** (Rouard, Massa & Défossez, `arXiv:2211.08553`, Tabela 1, MUSDB HQ, SDR da voz) `[E2]`:

| Modelo | Voz |
|---|---|
| HT Demucs (800 músicas extras) | 8,93 dB |
| HT Demucs ajustado | 9,20 dB |
| Sparse HT Demucs ajustado | 9,37 dB |
| Band-Split RNN | 10,47 dB |
| máscara ideal (IRM oracle) | 9,43 dB |

O README oficial diz: "htdemucs: … Trained on MusDB + 800 songs. Default model."

**Hybrid Demucs v3** (Défossez, workshop MDX/ISMIR 2021) `[E1]`.

| Nota de ouvintes (1–5) | Voz original | Hybrid Demucs | KUIELAB-MDX-Net |
|---|---|---|---|
| Qualidade, sem artefatos (Tabela 4) | 4,18 | 2,55 | 3,05 |
| Ausência de vazamento (Tabela 5) | 4,43 | 2,88 | 2,66 |

- Essas notas são de **outro modelo**: não há notas de ouvintes para o `htdemucs`.
- Regra de aumento de dados: "we only allow two stems to blend if they require less than 3 semi-tones of shift and 15%
  of tempo change".

**Wierstorf et al. 2017** (143ª Convenção AES, paper 9880) `[E1]`.
- Desenho: 5 separadores da SiSEC, com SDR de 5,3 dB a −4,3 dB, e 6 músicas. A voz foi subida em 0, 6 e 12 dB.
- Conclusão: "In nearly all cases, increasing the vocal level by 12 dB degraded sound quality, indicating that the
  amount of remixing should be constrained".

**demucs-mlx 1.6.1** (PyPI) `[M]`. O modelo padrão é `htdemucs`. "Matches upstream Demucs for every registry model:
72–83 dB SNR per stem against PyTorch".

## 7. Volume e espectro

- **Replay Gain para igualar a camada nova à base.** AutoMashUpper (§III-E) e Lee (§6).
- **De Man, Leonard, King & Reiss** (ISMIR 2014) `[E2]`.
  - Desenho: "eight songs are each mixed by eight different engineers" (estudantes).
  - Resultado: "the vocal is significantly louder than the other elements considered here", com "−2.7 ± 1.6 LU" em
    relação ao loudness da mixagem.
- **Mosaikbox** (§3.4) `[E1, como sistema]`.
  - Bass swap estendido aos agudos.
  - Médios da faixa que já tocava cortados quando "tcue(c) < 0.95".
  - Atenuação de graves menor quando o ritmo é muito parecido.

## 8. O que os produtos de DJ fazem `[M]`

- **rekordbox (STEMS).**
  - "outputting the sound of a track separately in VOCAL Stem, DRUMS Stem, BASS Stem, and INST Stem".
  - Modos de 3 ou 4 stems; ACTIVE STEM (MUTE/SOLO), STEM ISO e STEM FX.
- **Serato DJ Pro.** "Pull an acapella, flip an instrumental, drop a live remix on the fly". Na versão 3.1.0, os stems
  também são controláveis de CDJs.
- **VirtualDJ (Stems 2.0).** "instantly use Acapellas and Instrumentals"; Stems FX.
- **Algoriddim djay (Neural Mix).**
  - "Blend the Neural Mix™ stems between both decks. Great for teasing and combining individual track elements."
  - Mute FX: "adds a smooth echo tail".
  - Crossfaders por stem: "blend or swap individual stems—like vocals, drums, or bass—between tracks".
- **Native Instruments, blog do Traktor Pro 4.**
  - "Mix the Stem vocal together with another Stem, where only the drums, bass and instrumentals are playing".
  - Sugere delay ou reverb na voz.
- **Mixed In Key Pro.** "audition suggested mashups on two decks"; "shape the blend with stems, key and tempo
  controls".

## 9. Decisões em aberto (suas)

1. **Direção.** Voz de A sobre o instrumental de B, ou voz de B sobre o de A?
   - Não achei evidência perceptual para nenhum dos lados.
   - O caso testado mais próximo é o Caso 2 de Lee: a voz **que já vinha tocando** continua e a base troca. Isso
     favorece voz de A sobre o instrumental de B **(inferência minha)**.
2. **Qual camada muda de tom.**
   - Lee muda a voz para o tom da base.
   - Huang muda o stem harmônico para o tom da voz.
   - Gebhardt muda só um trecho para concentrar os artefatos.
   - Hoje o motor muda o deck que entra inteiro (`engine.py:197-208`).
3. **Deslocamento máximo de tom.** Precedentes: ±1 (repo hoje), ±2, ±3 e ±6 (só busca). Não há limiar perceptual.
4. **Variação máxima de andamento.** Precedentes: ±8% (Mosaikbox), <15% (Hybrid Demucs), 0,8–1,2 (Huang) e η=0,3
   (AutoMashUpper).
5. **Duração do mashup.** O teste do AutoMashUpper usou 32 batidas. Boone fala em "an entire verse or chorus".
6. **Sem Demucs** (só o fallback DSP): desligar o mashup ou só avisar?
7. **`htdemucs` ou `htdemucs_ft`.** A voz sobe de 8,93 para 9,20 dB de SDR, com separação cerca de 4× mais lenta.

---

## Confirmações e correções do documento anterior

Referente a `2026-11-23-transicoes-criativas-ciencia-manuais.md`, §4.3 e §8.4.

| Afirmação anterior | Situação | O que a fonte diz |
|---|---|---|
| AutoMashUpper: pesos 1/0,2/0,2, η=0,3, α=0,2, q∈[−6,+6], bandas 220/1760 Hz, N=15, 36 mashups, 6,7/4,7/4,3, r=0,66/0,35/0,49 | **confirmado** | TASLP 2014, §III, Eqs. 2–9, §V e Fig. 10. Os pesos vieram de "informal testing" |
| AutoMashUpper: bumbo "<110 Hz" | **não verificável** | Não aparece no texto do TASLP 2014 |
| AutoMashUpper: fator de pitch f = (t_n/t_i)·2^(q/12) | **parcial** | O texto fala em "pitch correction factor" que combina semitons e afinação; os símbolos se perderam na extração |
| Lee 2015: δ=0,8478, β=0,5740, α=0,6422 | **confirmado** | §7.1 |
| Lee 2015: Caso 2 > Caso 3 (p=0,000); N=27 e N=24 | **confirmado** | Fig. 6 e §7.2–7.3 |
| Lee 2015: o mesmo resultado "supera o AutoMashUpper (p=0,000)" | **corrigido** | É outro teste (vertical), com o AutoMashUpper reimplementado só com a parte harmônica |
| Stem-JEPA: `arXiv:2407.05810`; autores com "Richard, G." | **corrigido** | `arXiv:2408.02514`; autores Riou, Lattner, Hadjeres, Anslow, Peeters |
| Stem-JEPA: R@1 33,0% contra 1,0%; N=23 | **confirmado** | Tabela 1 e §4.2 |
| Stem-JEPA: "prova quantitativamente" que bateria é o stem mais intercambiável | **corrigido** | Os autores oferecem uma "plausible explanation". Os valores de baixo e voz (Fig. 2) não foram lidos |
| Stem-JEPA: pico de sincronia na "Fig. 3" | **corrigido** | A análise de deslocamento temporal é a Fig. 4; o conteúdo não foi conferido |
| COCOLA: `arXiv:2409.10469`, título com "for Automatic Layering" | **corrigido** | `arXiv:2404.16969`, "COCOLA: Coherence-Oriented Contrastive Learning of Musical Audio Representations" |
| COCOLA: 93,87%, r=0,54 (p<0,01), N=41 | **confirmado** | §V |
| AutoMashup: autores "Delabaere, Iturrioz, Peeters, Richard" | **corrigido** | 11 autores (Delabaere … Marmoret), GRETSI'25 |
| AutoMashup: "provam" que a compatibilidade é assimétrica | **corrigido** | Assimetria em embeddings CLAP/MERT, sem teste perceptual |
| Sequential Stem Blending: autor "Yeh, T.-C.", título "…for Automatic Music Mixing" | **corrigido** | "Rethinking Automatic Music Mixing as Sequential Stem Blending", Yen-Tung Yeh et al.; ISMIR 2026 confirmado pelo rodapé do artigo |
| Sequential Stem Blending: vence "5 de 6 categorias MUSHRA" | **corrigido** | "highest median score in five of six examples and overall" (N=18). A ordem é a de processamento do modelo de mixagem |
| Mosaikbox: 3,076 → 3,457, N=30, p<0,0001; −40 dBFS, 400 ms, 2 s | **confirmado** | Tabelas 2–3 e §3.4.1; escala 1–5 |
| Mosaikbox: suprimir a bateria que entra "nos primeiros 4 compassos" | **confirmado pela Fig. 2** | Leitura do gráfico: o volume da bateria da candidata fica em 0 até o downbeat 4 e chega a 1,0 perto do downbeat 8 (ponto de transição); a voz da faixa que já tocava cai de 1,0 a 0 entre os downbeats 0 e 4 |
| Neural Loop Combiner: nota 4,0, N=116 | **confirmado** | §5.2.1 |
| Neural Loop Combiner: "p < 0,001 sobre SNN e AutoMashUpper" | **corrigido** | O p<0,001 é CNN+reverse contra **Original** |
| Huang 2021: N=40, LSRO (0,5, 0,5) | **confirmado** | Os níveis de significância estão nas Tabelas 3–4 |
| Huang 2021: "antes da CQT" | **não verificado** | — |
| Pérez 2020: worths e 682/551 | **confirmado** | Tabela 3; SE ≈ 0,31 |
| Pérez 2020: "viés de esparsidade (§4.2)" | **não verificado** | — |
| Fink, Holters & Zölzer, DAFx-16 | **não verificável** | Não acessado |
| MusicMixer (Hirai et al., JIP 2018) | **não verificável** | Não baixado |
| Bernardes et al., JNMR 2016: autores | **corrigido** | Bernardes, Cocharro, Caetano, Guedes, Davies |

## O que não encontrei

- **Limiar perceptual, em semitons, para mudar o tom de voz cantada.** Há só precedentes de projeto.
- **Teste perceptual de voz separada exposta sobre outra música.** O mais próximo é Wierstorf 2017, com até +12 dB na
  mesma música.
- **Evidência sobre a direção do mashup** (voz de A sobre B ou o inverso), além das similaridades de embeddings do
  AutoMashup.
- **Notas de ouvintes para o `htdemucs`.** Há só SDR; as notas são do Hybrid Demucs v3.
- **Fonte para a ordem de entrada de stems numa transição de DJ.**
- **Regra de "energy boost" (+2 na roda).** O texto do Mixed In Key que li não a define, e as notas de
  `_raw_compatibility` não têm fonte.
- **Não acessado ou não lido nesta sessão:**
  - Butler, *Unlocking the Groove* (estrutura de frase em EDM).
  - Hafezi & Reiss, JAES 63(5) 2015 (doi 10.17743/jaes.2015.0021; só metadados).
  - Fink, Holters & Zölzer, DAFx-16.
  - Pestana & Reiss 2014 (o download falhou).
  - MusicMixer.
  - Números do MDX 2021 e do SDX 2023 (baixados, não lidos).
  - Manual do Traktor (404).
  - Página de stems do Serato (bloqueada).
  - Ronan et al. 2018: só o resumo; o arXiv avisa "Need to resolve ownership of intellectual property".
  - Liu & Akama 2026 (`arXiv:2601.10345`, preprint): só o cabeçalho, não usado.

## Referências (e o que foi lido)

**Mashup, mashability e stems**
- Davies, M. E. P.; Hamel, P.; Yoshii, K.; Goto, M. "AutoMashUpper: Automatic Creation of Multi-Song Music Mashups."
  *IEEE/ACM TASLP* 22(12):1726–1737, 2014. doi:10.1109/TASLP.2014.2347135. Texto integral e páginas renderizadas.
- Davies, M. E. P.; Hamel, P.; Yoshii, K.; Goto, M. "AutoMashUpper: An Automatic Multi-Song Mashup System." Proc.
  ISMIR 2013. Só o cabeçalho.
- Lee, C.-L.; Lin, Y.-T.; Yao, Z.-R.; Lee, F.-Y.; Wu, J.-L. "Automatic Mashup Creation by Considering both Vertical
  and Horizontal Mashabilities." Proc. 16th ISMIR, Málaga, 2015. doi:10.5281/zenodo.1416712. Texto integral e páginas
  renderizadas.
- Chen, B.-Y.; Smith, J. B. L.; Yang, Y.-H. "Neural Loop Combiner…" ISMIR 2020. arXiv:2008.02011. Texto integral
  (§5.2).
- Huang, J.; Wang, J.-C.; Smith, J. B. L.; Song, X.; Wang, Y. "Modeling the Compatibility of Stem Tracks to Generate
  Music Mashups." AAAI-21. arXiv:2103.14208. Texto integral (pipeline e avaliação).
- Riou, A.; Lattner, S.; Hadjeres, G.; Anslow, M.; Peeters, G. "Stem-JEPA…" ISMIR 2024. arXiv:2408.02514. Texto
  integral (§4).
- Ciranni, R. et al. "COCOLA: Coherence-Oriented Contrastive Learning of Musical Audio Representations." ICASSP 2025.
  arXiv:2404.16969. Texto integral (§IV–V).
- Delabaere, M. et al. "AutoMashup: Automatic Music Mashups Creation." GRETSI'25. arXiv:2508.06516. Texto integral.
- Sowula, R.; Knees, P. "Mosaikbox: Improving Fully Automatic DJ Mixing Through Rule-Based Stem Modification and
  Precise Beat-Grid Estimation." ISMIR 2024. doi:10.5281/zenodo.14877463. Texto integral (versão TU Wien).
- Yeh, Y.-T.; Chan, C.-J.; Hung, Y.-N.; Yang, Y.-H. "Rethinking Automatic Music Mixing as Sequential Stem Blending."
  Proc. 27th ISMIR, Abu Dhabi, 2026. arXiv:2608.05506. Texto integral (§3.5, §4–6).
- Maçãs, C.; Rodrigues, A.; Bernardes, G.; Machado, P. "MixMash: An Assistive Tool for Music Mashup Creation from
  Large Music Collections." *IJACDT* 8(2), 2019. Só a busca por avaliação.

**Harmonia**
- Gebhardt, R. B.; Davies, M. E. P.; Seeber, B. U. "Psychoacoustic Approaches for Harmonic Music Mixing." *Applied
  Sciences* 6(5):123, 2016. doi:10.3390/app6050123. Texto integral (§2, §4, §5).
- Ramires, A.; Bernardes, G.; Davies, M. E. P.; Serra, X. "TIV.lib: an open-source library for the tonal description
  of musical audio." arXiv:2008.11529. Seção 2.
- Bernardes, G.; Cocharro, D.; Caetano, M.; Guedes, C.; Davies, M. E. P. "A multi-level tonal interval space…" *JNMR*
  45(4):281–294, 2016. doi:10.1080/09298215.2016.1182192. Só a seção de pesos.
- Pérez Fernández, M. "Harmonic compatibility for loops in electronic music." Dissertação de mestrado, UPF, 2020.
  doi:10.5281/zenodo.4091438. Capítulos 4–5.

**Tom e andamento**
- Rubber Band Library, "Integration notes" e "Technical notes" (breakfastquay.com). Páginas oficiais.
- Spotify pedalboard, `TimeStretch.h` (GitHub), e a docstring de `pedalboard.time_stretch` na versão 0.9.26
  instalada. Código.
- Santacruz, J. L.; Tardón, L. J.; Barbancho, I.; Barbancho, A. M. "Spectral Envelope Transformation in Singing Voice
  for Advanced Pitch Shifting." *Applied Sciences* 6(11):368, 2016. doi:10.3390/app6110368. §3 e §6.
- Roberts, T.; Paliwal, K. K. "A time-scale modification dataset with subjective quality labels." *JASA*
  148(1):201–210, 2020. doi:10.1121/10.0001567. Resultados.
- Driedger, J.; Müller, M. "A Review of Time-Scale Modification of Music Signals." *Applied Sciences* 6(2):57, 2016.
  doi:10.3390/app6020057. Introdução e §3–4.

**Separação**
- Rouard, S.; Massa, F.; Défossez, A. "Hybrid Transformers for Music Source Separation." arXiv:2211.08553. Tabela 1.
- Défossez, A. "Hybrid Spectrogram and Waveform Source Separation." ISMIR 2021 MDX Workshop. arXiv:2111.03600.
  Tabelas 3–5 e aumento de dados.
- Demucs, README oficial (GitHub) e demucs-mlx 1.6.1 (PyPI).
- Wierstorf, H. et al. "Perceptual Evaluation of Source Separation for Remixing Music." 143ª Convenção AES, paper
  9880, 2017. Texto integral.

**Mixagem**
- De Man, B.; Leonard, B.; King, R.; Reiss, J. D. "An analysis and evaluation of audio features for multitrack music
  mixtures." Proc. 15th ISMIR, 2014. §4.2.

**Musicologia**
- Boone, C. "Mashing: Toward a Typology of Recycled Music." *Music Theory Online* 19(3), 2013.
  mtosmt.org/issues/mto.13.19.3/. Texto integral.
- Brøvig-Hanssen, R.; Harkins, P. "Contextual incongruity and musical congruity: the aesthetics and humour of
  mash-ups." *Popular Music* 31(1):87–104, 2012. doi:10.1017/S026114301100047X. Só o resumo.

**Fornecedores `[M]`**
- AlphaTheta rekordbox, FAQ "STEMS" e "TRACK SEPARATION".
- Serato DJ Pro: página do produto e notas da 3.1.0.
- VirtualDJ, manual "Stems 2.0".
- Algoriddim, "Neural Mix™ overview" e "Neural Mix™ crossfaders".
- Native Instruments, "How to mix with stems in Traktor Pro 4".
- Mixed In Key: "Harmonic Mixing Guide" e página do Mixed In Key Pro.

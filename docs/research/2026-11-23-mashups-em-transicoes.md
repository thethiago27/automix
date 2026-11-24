# Pesquisa: mashups entre músicas durante a transição (EM ANDAMENTO)

Data: 2026-11-23. Escopo: base verificável para criar mashups durante uma transição. Exemplo: a voz de A sobre o
instrumental de B, ou outras combinações de stems.

**Estado: incompleto.** O limite de uso foi atingido no meio da pesquisa. Este arquivo registra só o que foi
conferido nesta sessão:
- se cada referência existe, com título, autores e identificador;
- quais erros de citação existem no documento anterior.

Ainda não há recomendação de implementação. Nenhum número dos artigos (pesos, limiares, resultados de teste de
audição) foi conferido ainda, então nenhum aparece aqui.

Método: as referências foram conferidas nas páginas de resumo do arXiv (metatags `citation_*`, campos
Comments/Journal-ref), nos registros do Zenodo e no cabeçalho do texto extraído de cada PDF. Os arquivos baixados
estão em
`/private/tmp/claude-501/-Users-thiagosouza-automix/e08b68f9-1a59-4cd9-9813-50ffcd7ad943/scratchpad/downloads/`.
Essa pasta é temporária e pode sumir num reboot. O código do repositório não foi alterado.

---

## 1. Correções ao documento anterior (`2026-11-23-transicoes-criativas-ciencia-manuais.md`, §8.4)

| Referência no doc anterior | O que a fonte diz | Situação |
|---|---|---|
| Stem-JEPA, `arXiv:2407.05810`; autores "Riou, Lattner, Hadjeres, Peeters, Richard" | `arXiv:2408.02514`; autores Riou, Lattner, Hadjeres, **Anslow**, Peeters. Comments: "Proceedings of the 25th International Society for Music Information Retrieval Conference, ISMIR 2024" | **corrigido** (ID e autores) |
| COCOLA, `arXiv:2409.10469`, título "...for Automatic Layering" | `arXiv:2404.16969`, título "COCOLA: Coherence-Oriented Contrastive Learning of Musical Audio Representations". Comments: "Accepted at ICASSP-25" | **corrigido** (ID e título) |
| AutoMashup: "Delabaere, L.; Iturrioz, H.; Peeters, G.; Richard, G.", "Automatic Creation of Music Mashups by Stem Separation" | `arXiv:2508.06516`, título "AutoMashup: Automatic Music Mashups Creation". Autores: Delabaere, Miqueu, Moreno, Bigois, Duong, Fernandez, Manent, Salgado-Herrera, Pasdeloup, Farrugia, Marmoret. Journal-ref: "GRETSI'25 - XXXe Colloque Francophone de Traitement du Signal et des Images, Aug 2025, Strasbourg, France" | **corrigido** (autores, título, venue) |
| "Yeh, T.-C. ... Sequential Stem Blending for Automatic Music Mixing, Proc. ISMIR 2026", `arXiv:2608.05506` (é o que o código cita em `src/automix/render/engine.py:754`) | `arXiv:2608.05506` (06/08/2026), título "Rethinking Automatic Music Mixing as Sequential Stem Blending". Autores: Yen-Tung Yeh, Chung-Jui Chan, Yun-Ning (Amy) Hung, Yi-Hsuan Yang (NTU / Moises). A página do arXiv não traz Comments nem Journal-ref | **corrigido** (título e autor). **ISMIR 2026 não verificado** |
| Bernardes, G.; Davies, M. E. P.; Guedes, C., JNMR 45(4) 2016 | O cabeçalho do PDF lista Bernardes, **Cocharro, Caetano**, Guedes, Davies. "Vol. 45, No. 4, 281–294", doi 10.1080/09298215.2016.1182192 | **corrigido** (faltavam autores) |
| Lee et al., ISMIR 2015, `10.5281/zenodo.1416711` | O registro do Zenodo baixado traz `10.5281/zenodo.1416712`, "Proceedings of the 16th International Society for Music Information Retrieval Conference", Málaga | **pendente**: não conferi se `...711` é o DOI-conceito |
| Fink, Holters & Zölzer, DAFx-16 | Não acessado: a busca foi recusada nesta sessão | **não verificável** por enquanto |
| Todos os números de §4.3 (pesos do AutoMashUpper, limiares de Lee, R@1, MOS etc.) | Não conferidos ainda | **pendente** |

## 2. Referências cuja existência foi confirmada (título, autores e identificador batem)

- **Davies, Hamel, Yoshii & Goto.** "AutoMashUpper: An Automatic Multi-Song Mashup System", ISMIR 2013 (AIST). PDF lido só no cabeçalho.
- **Davies, Hamel, Yoshii & Goto.** "AutoMashUpper: Automatic Creation of Multi-Song Music Mashups", *IEEE/ACM TASLP* 22(12), dez. 2014, p. 1726.
  - Resumo: "We deﬁne mashability in terms of harmonic and rhythmic similarity and a measure of spectral balance."
  - Resumo: "how elements of songs can be made ﬁt together using key transposition and tempo modiﬁcation".
- **Lee, Lin, Yao, Lee & Wu.** "Automatic Mashup Creation by Considering both Vertical and Horizontal Mashabilities", ISMIR 2015.
  - Resumo: o sistema "creates mashups with multiple background (e.g. instrumental) and lead (e.g. vocal) track segments".
- **Chen, Smith & Yang.** "Neural Loop Combiner…", `arXiv:2008.02011`, ISMIR 2020.
- **Huang, Wang, Smith, Song & Wang.** "Modeling the Compatibility of Stem Tracks to Generate Music Mashups", `arXiv:2103.14208`, AAAI-21.
- **Sowula & Knees.** "Mosaikbox: Improving Fully Automatic DJ Mixing Through Rule-Based Stem Modification and Precise Beat-Grid Estimation", ISMIR 2024, `10.5281/zenodo.14877463`.
- **Rouard, Massa & Défossez.** "Hybrid Transformers for Music Source Separation", `arXiv:2211.08553`. A venue não aparece na página.
- **Défossez.** "Hybrid Spectrogram and Waveform Source Separation", `arXiv:2111.03600`, ISMIR 2021 MDX Workshop.
- **Mitsufuji et al.** "Music Demixing Challenge 2021", `arXiv:2108.13559`, *Frontiers in Signal Processing*, doi 10.3389/frsip.2021.808395.
- **Fabbro et al.** "The Sound Demixing Challenge 2023 – Music Demixing Track", `arXiv:2308.06979`, *TISMIR* 7(1), 63–84, 2024, doi 10.5334/tismir.171.
- **Roberts & Paliwal.** "A time-scale modification dataset with subjective quality labels", `arXiv:2006.00848`, *JASA* 148(1), 201–210, 2020, doi 10.1121/10.0001567.
- **Driedger & Müller.** "A Review of Time-Scale Modification of Music Signals", *Applied Sciences*, publicado em 18/02/2016.
- **Gebhardt, Davies & Seeber.** "Psychoacoustic Approaches for Harmonic Music Mixing", *Applied Sciences* 2016. É a versão estendida de "Harmonic Mixing Based on Roughness and Pitch Commonality", DAFx-15, Trondheim.
- **Ramires, Bernardes, Davies & Serra.** "TIV.lib: an open-source library for the tonal description of musical audio", `arXiv:2008.11529`.
- **Maçãs, Rodrigues, Bernardes & Machado.** "MixMash: An Assistive Tool for Music Mashup Creation from Large Music Collections", *Int. J. of Art, Culture and Design Technologies* 8(2), 2019.
- **Pérez Fernández.** "Harmonic compatibility for loops in electronic music", dissertação de mestrado, UPF, ago. 2020, `10.5281/zenodo.4091438`.
- **Santacruz, Tardón, Barbancho & Barbancho.** "Spectral Envelope Transformation in Singing Voice for Advanced Pitch Shifting", publicado em 19/11/2016.
- **Liu & Akama.** "Self-supervised restoration of singing voice degraded by pitch shifting using shallow diffusion", `arXiv:2601.10345`, 2026.
- **Wierstorf, Ward, Mason, Grais, Hummersone & Plumbley.** "Perceptual Evaluation of Source Separation for Remixing Music", 143ª AES Convention, paper 9880.
- **De Man, Leonard, King & Reiss.** "An analysis and evaluation of audio features for multitrack music mixtures". A venue não foi conferida.
- **Boone.** "Mashing: Toward a Typology of Recycled Music", *Music Theory Online* 19.3.
- **Brøvig-Hanssen & Harkins.** "Contextual incongruity and musical congruity: the aesthetics and humour of mash-ups", *Popular Music* (Cambridge Core).
- **Ronan et al.** "Automatic Minimisation of Masking in Multitrack Audio using Subgroups", `arXiv:1803.09960`.
  - **Atenção:** o campo Comments diz "Need to resolve ownership of intellectual property". Não usar sem conferir.
- **Documentação oficial `[M]` (baixada, ainda não lida a fundo):**
  - Algoriddim, Neural Mix (visão geral e crossfaders).
  - Mixed In Key: guia de harmonic mixing e página do Mixed In Key Pro ("Find Mashup Ideas, Isolate Stems").
  - rekordbox, FAQ de STEMS e de TRACK SEPARATION.
  - Serato DJ Pro e notas da versão 3.1.0.
  - VirtualDJ, manual "Stems 2.0".
  - Native Instruments, blog "How to mix with stems in Traktor Pro 4".
  - Rubber Band (página inicial, notas de integração, notas técnicas). As notas técnicas avisam: "(These notes refer to the Rubber Band R2 engine; R3 has some technical differences.)".
- **demucs-mlx 1.6.1 (PyPI):** "Music source separation with MLX acceleration.", github.com/ssmall256/demucs-mlx.

## 3. Já conferido no código

- `src/automix/dsp/stretch.py:49-62` chama `pedalboard.time_stretch(..., preserve_formants=True, high_quality=..., transient_mode="crisp", transient_detector="compound", retain_phase_continuity=True)`.
- A versão instalada é pedalboard 0.9.26, em `.venv`.
- **Ainda não conferido** na documentação do pedalboard: o que `preserve_formants` faz e se vale para o motor R3.

## 4. Não acessado

- Fink/Holters/Zölzer, DAFx-16.
- Hafezi & Reiss, JAES 2015: só os metadados do Crossref; a página da AES veio vazia.
- Pestana & Reiss 2014: o download veio com 2,5 KB, não é o artigo.
- Manual do Traktor: as duas URLs da NI deram 404.
- Página de visão geral de stems do Serato: bloqueada por desafio anti-robô.

## 5. O que falta fazer

1. Ler nos textos baixados as equações, os parâmetros e os testes de audição de cada tópico:
   - como escolher trechos que combinam;
   - tom e pitch da voz;
   - limites de time-stretch;
   - qualidade da separação de voz (SDR, Wierstorf 2017);
   - volume e mascaramento da voz sobre outra base;
   - o que os produtos de DJ oferecem;
   - alinhamento de frase.
2. Conferir todos os números de §4.3 do documento anterior.
3. Escrever o "Resumo: o que fazer no código", ligando cada recomendação a `arquivo:linha`.
4. Conferir na fonte os 5–8 números de que a implementação vai depender.


veja os arquivos em: /private/tmp/claude-501/-Users-thiagosouza-automix/e08b68f9-1a59-4cd9-9813-50ffcd7ad943/scratchpad/downloads/

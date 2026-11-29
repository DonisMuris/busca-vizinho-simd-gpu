# Protocolo experimental

Decisões que definem o experimento. Quem estender o estudo deve mantê-las ou registrar o que mudou,
para que os dados novos continuem comparáveis aos deste.

## Consulta e dados

- **Consulta:** 1-NN exato dentro do raio $R$, a *max correspondence distance* do ICP. Devolve o ponto
  da referência de menor distância entre os que satisfazem $d^2 < R^2$; sem vizinho, `idx = -1` e
  `d2 = INF`.
- **Raio:** $R = 3\,s(N)$, recalculado para cada $N$. Na Lucy, $s(N) = \sqrt{A/N}$, com $A$ a área da
  malha; no Bunny (*scans* sem faces), $s$ é a mediana da distância ao 1-NN em `bun000`.
- **Conversão:** `tools/convert.py` (seed 20261109) grava `.bin` *float32* em SoA (`x[N], y[N], z[N]`)
  e registra tamanho e sha256 em `data/MANIFEST.txt`.
- **Lucy:** as referências são prefixos de uma permutação aleatória dos 14.027.872 vértices, com
  $N = 2^{14}, \ldots, 2^{23}$ (conjuntos aninhados). As $2^{20}$ consultas são vértices fora de todas
  as referências, com rotação (deslocamento de $0{,}5\,s$ no raio da caixa envolvente), translação de
  $0{,}5\,s$ e ruído gaussiano de $\sigma = 0{,}25\,s$ por eixo, em ordem aleatória; 99,98% têm
  vizinho em $R = 3s$.
- **Bunny** (validação): referência `bun000`; consultas `bun045` levado ao referencial do mundo pela
  pose do `bun.conf` ($p_{mundo} = R^\top p + t$, com $R$ montado do quatérnio `qi, qj, qk, qr`).

## Estruturas

Pontos em SoA *float32*, *padding* com a sentinela finita `1e18f`, sem *fast-math* (`/fp:precise`;
`nvcc` sem `--use_fast_math`). A construção é sempre na CPU, em uma *thread*, medida à parte
(`build_ms`); a GPU recebe a estrutura pronta.

- **BF:** varredura completa da referência.
- **GRID:** célula de lado $h = R\,(1 + 2^{-10})$, de modo que o vizinho está na célula da consulta ou
  numa das 26 vizinhas; pontos ordenados pelo código de Morton da célula (21 bits por eixo); tabela
  com endereçamento aberto e sondagem linear, capacidade igual à menor potência de 2 acima do dobro
  das células não vazias, *Fibonacci hashing* e *slot* de 16 B (chave, início, contagem). A busca
  visita primeiro a própria célula e descarta as vizinhas cuja caixa esteja tão longe quanto a melhor
  distância atual. A variante `grid27`, sem essa poda, serve só para medir o efeito dela.
- **KD-I:** árvore completa com $L$ folhas de 8 pontos (com *padding*), corte na mediana do eixo de
  maior extensão; os $L - 1$ nós internos (corte e eixo, 8 B) ficam num *heap* implícito (filhos
  $2i+1$ e $2i+2$). A busca desce até a folha da consulta e empilha o ramo oposto, visitado só se o
  plano de corte estiver mais perto que a melhor distância (de início, $R$).
- **KD-P:** a mesma árvore da KD-I, com $2L - 1$ nós de 24 B `{lo, hi, split, dim}` em pré-ordem DFS
  num único vetor; folha = nó com `dim = -1 - j`. Na GPU, os ponteiros são convertidos no *host*
  para endereços do *device* (tempo incluído em `upload_ms`). A varredura da folha é a mesma das duas
  árvores, de modo que só a representação dos nós muda.

## Degraus

A busca por consulta fica em `src/common.h`, com funções `HD static inline` compiladas para CPU e GPU.

| Degrau | Implementação |
|---|---|
| Escalar | sem autovetorização (`#pragma loop(no_vector)`, conferido com `/Qvec-report:2`) |
| AVX2 | *intrinsics* com `/arch:AVX2`; nas árvores, a folha é um vetor e a descida continua escalar |
| AVX2 + OpenMP | 12 *threads* (6 núcleos com SMT), `schedule(dynamic, 256)` |
| CUDA | uma *thread* por consulta, blocos de 128 |

## Medição e validação

- Métrica: ns por consulta, mediana e IQR das repetições. $Q = 2^{20}$ consultas (BF na CPU:
  $2^{14}$), reduzido pela metade até a repetição caber em 20 s; o $Q$ usado fica no CSV.
- 3 aquecimentos e 10 repetições na CPU (30 na GPU). Na GPU, só o tempo do *kernel* (`cudaEvent`),
  com as cópias em colunas próprias e as consultas em lotes de menos de 0,25 s (TDR de 2 s do Windows).
- Plano de energia Alto desempenho, *turbo* desligado (`PROCTHROTTLEMAX = 99`) e aplicativos em
  segundo plano fechados durante a coleta; o ambiente de cada sessão fica em `results/env_s*.txt`.
- Antes de medir, as 4096 primeiras consultas são comparadas com uma força bruta em `double`, por
  distância e com tolerância relativa de $10^{-5}$ (CPU e GPU podem escolher vizinhos diferentes em
  empates, pelo FMA do `nvcc`). Nenhuma configuração é medida sem passar na validação.
- Nsight Compute com `--set full`, só em $N = 2^{20}$, num *launch* completo de $2^{20}$ consultas; o
  tempo nunca é medido sob o *profiler*, que trava o *clock* e limpa as *caches*.
- O CSV é *append-only*, com uma linha por repetição; a coleta retoma pulando as repetições já
  gravadas. Correções viram sessões novas, nunca reescritas.

## Sessões do estudo

O artigo usa uma sessão completa (escalar, AVX2 e CUDA, com os contadores da GPU), repetida numa segunda
sessão para medir a reprodutibilidade, e duas sessões próprias da OpenMP. As sessões anteriores da OpenMP
usavam `schedule(static)`: com 12 *threads* em 12 CPUs lógicas, qualquer atividade de fundo atrasava a
região paralela inteira, e o tempo saltava até 2× dentro de um mesmo processo. Um diagnóstico isolado
mostrou repetições acima de 1,3× o mínimo em 45 a 101 de 520 por sessão com `static`, contra 1 a 7 com
`dynamic, 256`, adotado no código.

O efeito da poda da GRID foi medido numa sessão curta, com GRID e `grid27` alternadas (carga da CPU não
medida; IQR de 13% na GRID com OpenMP em $2^{20}$).

**Força bruta na GPU.** Para não passar do limite de tempo do Windows, o lote cai de $2^{20}$ consultas
em $2^{14}$ pontos para 2048 em $2^{23}$, e o custo por ponto sobe cerca de 6× entre $2^{19}$ e $2^{23}$.
Com o lote forçado a 8192, 4096 e 2048, $N = 2^{19}$ reproduz o custo por ponto de $2^{21}$, $2^{22}$ e
$2^{23}$; em $2^{17}$, o custo é até um terço menor.

## Contadores de CPU (trabalho futuro)

Não usados nos resultados. Na CPU do estudo (Zen 3), o AMD uProf 6.0 conta eventos brutos com
`AMDuProfPcm`:

```
AMDuProfPcm.exe -m 'core/cyc="(0x430076)",core/inst="(0x4300C0)"' -x <núcleo> -c core=<núcleo> -O <dir> <exe> <args>
```

Eventos: instruções `0x4300C0`, ciclos `0x430076`, *branches* `0x4300C2`, *branch misses* `0x4300C3`,
acessos L1D `0x430729`, *misses* L1D `0x435F43`, *misses* L2 vindos do L1D `0x430864`, *demand fills*
da DRAM `0x430843`. A contagem é por núcleo e inclui carga, construção e validação; para isolar a
busca, use a diferença entre execuções com $k$ e $2k$ repetições.

## Problemas conhecidos

| Sintoma | Causa e solução |
|---|---|
| `ERR_NVGPUCTRPERM` no Nsight Compute | liberar os contadores no NVIDIA Control Panel (Manage GPU Performance Counters › *Allow access to all users*) |
| CMake: `no NVIDIA GPU was detected` numa configuração nova | caminho longo demais para o MSBuild (`PathTooLongException` no `CMakeConfigureLog.yaml`): clonar numa pasta de caminho curto |
| *Kernel* abortado | TDR do Windows (2 s): dividir as consultas em lotes |
| Escalar rápido demais | autovetorização: conferir o relatório de `/Qvec-report:2` |
| Erro estranho entre arquivos com `/arch` diferentes | violação de ODR: funções do cabeçalho comum como `static inline` |
| Erro interno do MSVC 19.51 com `/openmp` | função chamada dentro de `omp parallel` recebendo *struct* por valor: passar por `const&` |
| CPU e GPU divergem no índice do vizinho | FMA do `nvcc`: validar por distância, não por índice |
| Primeira execução lenta | `cudaFree(0)` e aquecimentos |

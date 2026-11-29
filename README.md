# Grade com hash ou kd-tree? Busca do vizinho mais próximo em SIMD, OpenMP e GPU

Código e artigo de um estudo experimental sobre estruturas de dados espaciais para
a busca exata do vizinho mais próximo dentro de um raio $R$, a consulta de correspondência do ICP. O
estudo compara uma grade uniforme com tabela *hash* (GRID), uma *kd-tree* guardada como *heap*
implícito (KD-I) e a mesma árvore com ponteiros (KD-P), além da força bruta (BF), em quatro degraus
de paralelismo: escalar, AVX2, AVX2 + OpenMP e CUDA. A busca de cada estrutura é o mesmo código na
CPU e na GPU.

O artigo está em [`artigo.pdf`](artigo.pdf).

## Resultado

A hipótese testada era que a vantagem da estrutura plana sobre a hierárquica cresce da CPU para a
GPU. Ela não se confirma. Na estátua Lucy, com $2^{14}$ a $2^{23}$ pontos e $R = 3s$ ($s$ é o
espaçamento médio), a KD-I é mais rápida que a GRID em 38 das 40 configurações, e a diferença aumenta
com o paralelismo: em $N = 2^{20}$, a razão KD-I/GRID é 0,77 no escalar, 0,72 no AVX2, 0,62 com
OpenMP e 0,60 na GPU. O trabalho da grade é fixado por $R$, enquanto o da árvore acompanha a distância
real do vizinho, e o paralelismo esconde a latência da árvore, mas não o trabalho extra da grade. Com
ponteiros, a mesma árvore fica 2× mais lenta na GPU.

## Conteúdo

```
artigo.pdf       o artigo
src/             busca (common.h, compartilhado por CPU e GPU), construção das estruturas, degraus
                 escalar, AVX2/OpenMP e CUDA, oráculo de validação e o executável bench
tools/           convert.py (dados), sweep.py e coleta.cmd (coleta), plots.py e numeros.py (análise),
                 env.ps1 (registro do ambiente)
docs/            PROTOCOLO.md: decisões de projeto, protocolo de medição e problemas conhecidos
data/            MANIFEST.txt: origem, tamanho e sha256 dos dados de entrada
environment.yml  ambiente conda das ferramentas em Python
```

Os dados de entrada são baixados da fonte, e as medições, figuras e tabelas são geradas localmente em
`results/`; nada disso fica no repositório.

## Requisitos

| Para | Precisa de | Usado no estudo |
|---|---|---|
| Dados e análise | conda | Python 3.12.16, numpy 2.5.4, pandas 3.1.1, matplotlib 3.11.2 |
| Compilar, testar e medir | Windows, CPU x64 com AVX2, GPU NVIDIA, Visual Studio com C++, CMake ≥ 3.24, CUDA Toolkit | Windows 11, Ryzen 5 5600GT, RTX 3060 (driver 610.88), MSVC 19.51 (VS 2026), CMake 4.2, CUDA 13.3 |
| Contadores da GPU (opcional) | Nsight Compute com acesso aos contadores | 2026.2.1 |

São cerca de 1,5 GB de disco para os dados de entrada.

## Como reproduzir

Os comandos rodam no PowerShell, na raiz do repositório.

**1. Clone.** Use uma pasta de caminho curto (por exemplo, `C:\bv`): num caminho muito longo, o MSBuild
passa do limite do Windows e o CMake responde que não encontrou a GPU.

```powershell
git clone https://github.com/DonisMuris/busca-vizinho-simd-gpu C:\bv
cd C:\bv
```

**2. Ambiente Python e dados.** Os modelos vêm do
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). A conversão é
determinística: se os arquivos saírem iguais aos do estudo, o `data/MANIFEST.txt` (tamanho e sha256 de
cada um) não muda.

```powershell
conda env create -f environment.yml
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -L -o data/raw/bunny.tar.gz http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz
curl.exe -L -o data/raw/lucy.tar.gz https://graphics.stanford.edu/data/3Dscanrep/lucy.tar.gz
tar -xzf data/raw/bunny.tar.gz -C data/raw
tar -xzf data/raw/lucy.tar.gz -C data/raw
conda run -n busca-vizinho python -I tools/convert.py
git status --short data
```

**3. Compilação e testes.** O `cmake` e o `ctest` precisam estar no PATH; o *Developer PowerShell* do
Visual Studio os inclui quando o componente *C++ CMake tools* está instalado. O build é sempre Release.
Os 20 testes validam cada estrutura em cada degrau contra uma força bruta em `double`, no coelho de
Stanford.

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release
```

O build é para a GPU da máquina; para fixar a arquitetura, acrescente, por exemplo,
`-DCMAKE_CUDA_ARCHITECTURES=86` (RTX 3060) ao primeiro comando.

**4. Uma configuração.** O `bench` valida as 4096 primeiras consultas contra o oráculo e só então mede,
gravando uma linha por repetição no CSV.

```powershell
build/Release/bench.exe --help
build/Release/bench.exe --struct kdi --rung cuda --dataset lucy --K 20 --csv runs/teste.csv
```

**5. Coleta completa.** Cada sessão leva cerca de 80 min na máquina do estudo. O `coleta.cmd` desliga o
*turbo* durante a medição, religa-o no fim e retoma de onde parou se for interrompido. A sessão 2 mede a
reprodutibilidade e é opcional. Os CSVs e o `results/env_s<sessão>.txt` gravam o nome da máquina; para
não registrá-lo, redefina `$env:COMPUTERNAME` antes.

```powershell
tools\coleta.cmd 1                              # matriz, ablação do raio e contadores da GPU
tools\coleta.cmd 1 poda results\csv\poda.csv    # GRID com e sem poda, cerca de 4 min
tools\coleta.cmd 2                              # repetição
```

**6. Análise.** Gera em `results/fig` as Figuras 2 e 3, as Tabelas 1 a 4 e os valores citados no texto
(`numeros.txt`), na numeração do artigo. A Figura 1 é um diagrama.

```powershell
conda run -n busca-vizinho python -I tools/plots.py
conda run -n busca-vizinho python -I tools/numeros.py
```

**O que se espera reproduzir.** Os dados de entrada e as validações são determinísticos; os tempos
dependem do *hardware*. Na máquina do estudo, duas sessões diferem em 0,1% a 1,3% na mediana das
configurações (até 20% no pior caso, com OpenMP). O tempo da força bruta na GPU nos maiores $N$ é inflado
pelo lote pequeno (ver [`docs/PROTOCOLO.md`](docs/PROTOCOLO.md)).

## Limitações

O regime é o 1-NN exato dentro de $R$; kNN e a busca de todos os vizinhos no raio podem favorecer a
grade. A célula da grade tem lado $R$ (a ablação de $s$ a $5s$ não inverte o resultado nos degraus
paralelos), as consultas estão em ordem aleatória e há uma CPU, uma GPU e um modelo. Contadores de
CPU, construção na GPU e o ICP completo ficam para trabalho futuro.

## Uso de inteligência artificial

O código C++/CUDA, os scripts Python e esta documentação foram desenvolvidos com apoio do Claude Code
(Anthropic), em novembro de 2026, que também apoiou a preparação do texto do artigo. O desenho do
experimento, as decisões de projeto, a validação e a interpretação dos resultados são do autor, que
responde pelo conteúdo. Nenhuma medição é registrada sem antes passar pela validação contra a força
bruta.

## Licença e citação

O código (`src/`, `tools/`, `CMakeLists.txt`, `environment.yml`) está sob a licença [MIT](LICENSE). A
documentação e o artigo estão sob [CC BY 4.0](LICENSE-DOCS). Os modelos do Stanford não fazem parte do
repositório e seguem os termos de uso da fonte.

Para citar, use o botão *Cite this repository* do GitHub (arquivo [`CITATION.cff`](CITATION.cff)) ou:

> Danilo Murilo da Silva. *Grade com hash ou kd-tree? Estruturas de dados para busca do vizinho mais
> próximo em SIMD, OpenMP e GPU*. Instituto de Computação, Universidade Federal Fluminense, 2026.
> Código: https://github.com/DonisMuris/busca-vizinho-simd-gpu

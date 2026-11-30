<div align="center">

# Desempenho, Energia e Precisão em Operações Matriciais Aproximadas em Software

**Código experimental do Trabalho de Conclusão de Curso (TCC2) — Ciência da Computação, UFT**

![C](https://img.shields.io/badge/C11-GCC%209.4-00599C?logo=c&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Linux](https://img.shields.io/badge/Linux-perf%20%E2%89%A5%205.11-FCC624?logo=linux&logoColor=black)
![HTCondor](https://img.shields.io/badge/HTCondor-jobs-6E4C9E)
![Medições](https://img.shields.io/badge/medi%C3%A7%C3%B5es%20brutas-52.200-2E8B57)

*Vinícius Wanderley Arruda · Orientador: Prof. Dr. Tiago da Silva Almeida*

</div>

---

## Sumário

- [Sobre o trabalho](#sobre-o-trabalho)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Desenho experimental](#desenho-experimental)
- [Ambiente em que o experimento foi executado](#ambiente-em-que-o-experimento-foi-executado)
- [Como reproduzir](#como-reproduzir)
- [Como as campanhas foram executadas](#como-as-campanhas-foram-executadas)
- [Dados gerados](#dados-gerados)
- [Principais resultados](#principais-resultados)
- [Como citar](#como-citar)

---

## Sobre o trabalho

Este repositório contém os programas, scripts e arquivos de configuração usados
para avaliar, em **software serial**, dois mecanismos de computação aproximada:

| Mecanismo | Onde | O que faz |
|---|---|---|
| **Redução de precisão** | todas as operações | troca `double` (64 bits) por `float` (32 bits) mantendo todas as operações |
| **`skip_kernel`** | correlação 2D | visita apenas as posições do filtro com índices múltiplos do passo `s` e reescala os pesos pela norma L1 |
| **`skip_k`** | GEMM blocada | visita apenas os índices `k = 0, s, 2s, …` do somatório e escala o resultado por `N / ⌈N/s⌉` |

As operações avaliadas são a **correlação bidimensional válida** (em duas
organizações de memória: contígua e por linhas) e uma **multiplicação de
matrizes blocada própria** (GEMM, nas variantes DGEMM e SGEMM). Em cada
configuração são medidos tempo, contadores de hardware (`perf`), energia do
pacote (RAPL) e erro numérico.

> **Nota de nomenclatura.** Os nomes de arquivos e binários usam
> `conv_*`/“convolução” por herança do projeto original. O código calcula a
> **correlação cruzada válida** (sem inverter o filtro), convenção usada em
> aprendizado profundo.

---

## Estrutura do repositório

```text
matrix_convolution/
├── matrix_convolution_o0/      # campanha -O0  (referência sem otimização)
├── matrix_convolution_01/      # campanha -O1
├── matrix_convolution_02/      # campanha -O2
├── matrix_convolution_03/      # campanha -O3
├── matrix_convolution_0s/      # campanha -Os
├── comparacao_otimizacoes/     # pós-processamento que compara as cinco campanhas
├── docs/
│   ├── AMBIENTE_SARUE.md               # registro completo do servidor
│   └── SHA256SUMS_entradas_referencia.txt  # hashes das entradas usadas
├── CITATION.cff
└── README.md
```

As cinco pastas `matrix_convolution_*` são **cópias idênticas do mesmo
pipeline** (commit `1132020` deste repositório). A **única diferença** entre
elas é a linha `CFLAGS` do `Makefile`:

| Pasta | Flag | Observação |
|---|---|---|
| `matrix_convolution_o0` | `-O0` | letra **o** + zero |
| `matrix_convolution_01` | `-O1` | zero + um |
| `matrix_convolution_02` | `-O2` | zero + dois |
| `matrix_convolution_03` | `-O3` | zero + três |
| `matrix_convolution_0s` | `-Os` | zero + **s** |

Cada campanha foi mantida em uma pasta separada para que os binários, as
entradas e os resultados de um nível de otimização nunca se misturem com os de
outro.

Dentro de cada campanha:

```text
matrix_convolution_XX/
├── program/
│   ├── matrix_bench.c      # kernels (correlação contígua, por linhas e GEMM), medição e perf --control
│   ├── validate.c          # compara cada kernel com uma implementação ingênua
│   └── input_format.h      # formato binário das entradas (cabeçalho de 40 bytes)
├── scripts/
│   ├── generate_inputs.py  # gera as entradas fixas (SplitMix64) em float e double
│   ├── run_benchmark.sh    # executa a campanha (--quick ou --full)
│   ├── parse_results.py    # consolida os CSVs e verifica integridade
│   ├── collect_accuracy.py # calcula as métricas de erro fora da região medida
│   ├── generate_plots.py   # gera as figuras da campanha
│   ├── prepare_analysis_data.py
│   └── reset_generated.sh
├── condor/campanha_full.sub  # arquivo de submissão do HTCondor
├── inputs/README.md          # os .bin são gerados localmente (não versionados)
├── Makefile
├── requirements.txt
└── README.md                 # manual detalhado do pipeline
```

> As entradas binárias (~330 MiB por campanha) e os resultados brutos **não
> são versionados**. As entradas são determinísticas e podem ser regeneradas
> bit a bit; os hashes de referência estão em
> [`docs/SHA256SUMS_entradas_referencia.txt`](docs/SHA256SUMS_entradas_referencia.txt).

---

## Desenho experimental

```mermaid
flowchart LR
    A[generate_inputs.py<br/>SplitMix64] -->|.bin float| B
    A -->|.bin double| B
    B[make validate<br/>6 validadores] --> C[run_benchmark.sh --full]
    C --> P1[P1: instruções, ciclos,<br/>referências e falhas de cache]
    C --> P2[P2: desvios, falhas de predição,<br/>L1d e LLC]
    C --> P3[P3: energia RAPL<br/>power/energy-pkg]
    P1 & P2 & P3 --> D[parse_results.py<br/>collect_accuracy.py]
    D --> E[generate_plots.py]
    D --> F[comparacao_otimizacoes]
```

### Grade de parâmetros (perfil `--full`)

| Fator | Valores |
|---|---|
| Dimensão `N` | 512, 1024, 2048 |
| Precisão | `double`, `float` (binários e entradas separados) |
| Distribuições da correlação | uniforme positiva, normal padrão, exponencial (média 1) |
| Distribuições da GEMM | uniforme positiva, normal padrão |
| Filtros | aleatório positivo, gaussiano, Sobel horizontal generalizado; `K = 3, 5, 7` |
| Passos da correlação (`skip_kernel`) | 1 (completa), 2, 3 |
| Blocos da GEMM | 8, 16, 32, 64, 128 |
| Passos da GEMM (`skip_k`) | 1 (completa), 2, 4 |
| Repetições externas | 10 por configuração, com ordem das variantes rotacionada |
| Otimização | `-O0`, `-O1`, `-O2`, `-O3`, `-Os` (uma campanha por flag) |

### Princípios de medição

- **Somente o kernel é medido.** Leitura de arquivos, alocação, cópia,
  preparação do filtro, checksum e escrita ficam fora da região cronometrada.
- O `perf` é ligado e desligado em volta do lote de repetições com
  `perf stat --delay=-1 --control fd:…`; o tempo vem de `CLOCK_MONOTONIC`
  dentro do programa.
- Cada execução repete o kernel até somar 0,2 s (mínimo de 3 repetições),
  com aquecimento descartado, e reporta a mediana.
- **Precisão nativa:** entradas, pesos, acumuladores e saídas permanecem em
  `float` ou em `double`. Nenhuma conversão ocorre dentro do kernel.
- Sem `-ffast-math`, para não misturar erro do compilador com erro da técnica.
- Erro numérico calculado depois da medição, contra a referência adequada:
  `float` completo vs. `double` completo (precisão) e versão aproximada vs.
  completa de mesma precisão (supressão).
- Speedups agregados por **média geométrica**.

---

## Ambiente em que o experimento foi executado

| Item | Configuração |
|---|---|
| Servidor | **Saruê** — HP ProLiant DL360e Gen8 |
| Processador | 1 × Intel Xeon E5-2407 v2 @ 2,40 GHz (Ivy Bridge-EN, família 6, modelo 62) |
| Núcleos | 4 físicos, sem Hyper-Threading |
| Cache | L1d 4 × 32 KiB · L2 4 × 256 KiB · L3 10 MiB |
| Vetorização | AVX (256 bits), **sem** AVX2 e **sem** FMA |
| Memória | 32 GB |
| Sistema | Ubuntu Server 20.04 · kernel 5.4.0-216-generic |
| Compilador | GCC 9.4.0 (`-march=native` → `ivybridge`) |
| `perf` | 5.15.178 |
| Escalonador | HTCondor (universo `vanilla`, 4 CPUs e 8 GB reservados) |
| Núcleo do benchmark | CPU lógica 3 (afinidade fixa via `taskset`) |
| Governor | `powersave` (sem permissão para alterar; registrado com `TCC2_ALLOW_GOVERNOR=1`) |
| Turbo Boost | desativado (`intel_pstate/no_turbo=1`) |
| ASLR | desativado |
| NMI watchdog | ativo (multiplexação verificada; coletas aceitas com ≥ 99%) |
| `perf_event_paranoid` | 0 (necessário para RAPL em modo sistema) |
| Energia | `power/energy-pkg/` (o domínio DRAM não está disponível nesta CPU) |
| Potência ociosa do pacote | 2,58–2,66 W (medida no início e no fim de cada campanha) |

O registro completo (`lscpu`, versões e flags da CPU) está em
[`docs/AMBIENTE_SARUE.md`](docs/AMBIENTE_SARUE.md).

---

## Como reproduzir

### 1. Requisitos

- Linux x86-64 com acesso aos contadores de desempenho
- `gcc`, `make`, `python3`, `perf` **≥ 5.11** (precisa aceitar `--delay=-1` e `--control`),
  `taskset`, `sha256sum`, `mkfifo`
- Python: `numpy`, `pandas`, `matplotlib`, `scipy` (versões fixadas em `requirements.txt`)
- Opcional: HTCondor (`condor_submit`) para rodar a campanha sem depender da sessão SSH
- CPU Intel com RAPL para medir energia (ou `TCC2_ENERGY=0` para desligar)

### 2. Clonar e preparar o ambiente

```bash
git clone https://github.com/CSER-UFT/matrix_convolution.git
cd matrix_convolution/matrix_convolution_03        # escolha a campanha (flag) desejada

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### 3. Verificar o servidor

```bash
perf stat -h 2>&1 | grep -E -- '--control|--delay'   # as duas opções devem aparecer
perf stat -e instructions:u,cycles:u -- true          # contadores obrigatórios
perf stat -a -e power/energy-pkg/ -- sleep 1          # energia do pacote
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort -u
cat /proc/sys/kernel/perf_event_paranoid              # 0 para energia
cat /proc/sys/kernel/nmi_watchdog                     # 0 recomendado
```

Configuração recomendada (requer administrador):

```bash
sudo cpupower frequency-set -g performance
sudo sysctl -w kernel.perf_event_paranoid=0
sudo sysctl -w kernel.nmi_watchdog=0
```

> Para repetir **exatamente** as condições do TCC, mantenha o governor em
> `powersave` e exporte `TCC2_ALLOW_GOVERNOR=1` (ver
> [Como as campanhas foram executadas](#como-as-campanhas-foram-executadas)).

### 4. Gerar as entradas e conferir os hashes

```bash
python3 scripts/generate_inputs.py all     # quick (N=64,128) + full (N=512,1024,2048)
(cd inputs && sha256sum -c SHA256SUMS)

# confirma que as entradas são idênticas às usadas no TCC
diff <(sort inputs/SHA256SUMS) <(sort ../docs/SHA256SUMS_entradas_referencia.txt) \
  && echo "Entradas idênticas às do experimento original"
```

> As entradas são iguais para todas as flags. Para economizar tempo, gere-as
> uma vez e copie a pasta `inputs/` para as demais campanhas.

### 5. Compilar e validar

```bash
chmod +x scripts/*.sh
make clean
make validate      # os seis validadores precisam terminar com "OK:"
make vecreport     # relatório de vetorização em bin/vecreport.txt
```

### 6. Teste rápido (obrigatório antes da campanha completa)

```bash
TCC2_ALLOW_GOVERNOR=1 timeout 30m scripts/run_benchmark.sh --quick
```

O teste foi bem-sucedido se aparecer `Campanha concluida:` e existir
`results/quick_*/results_summary.csv`. O código de saída `124` indica que o
teste excedeu 30 minutos.

### 7. Campanha completa

Pelo HTCondor (como no TCC):

```bash
export TCC2_ALLOW_GOVERNOR=1      # somente se o governor não for "performance"
condor_submit condor/campanha_full.sub
condor_q
```

Ou diretamente, sem HTCondor:

```bash
TCC2_ALLOW_GOVERNOR=1 nohup scripts/run_benchmark.sh --full > campanha.log 2>&1 &
```

Uma campanha interrompida pode ser retomada com
`scripts/run_benchmark.sh --full --resume results/full_AAAAMMDD_HHMMSS`.

### 8. Gráficos de uma campanha

```bash
make plots DATA=results/full_AAAAMMDD_HHMMSS FIGURES=results/figuras_full
```

### 9. Comparação entre as cinco flags

Depois de executar as cinco campanhas, na raiz do repositório:

```bash
python3 -m pip install -r comparacao_otimizacoes/requirements.txt
python3 comparacao_otimizacoes/scripts/generate_comparison_plots.py \
  --campaign O0=matrix_convolution_o0/results/full_AAAAMMDD_HHMMSS \
  --campaign O1=matrix_convolution_01/results/full_AAAAMMDD_HHMMSS \
  --campaign O2=matrix_convolution_02/results/full_AAAAMMDD_HHMMSS \
  --campaign O3=matrix_convolution_03/results/full_AAAAMMDD_HHMMSS \
  --campaign Os=matrix_convolution_0s/results/full_AAAAMMDD_HHMMSS \
  --clean
```

As figuras e tabelas derivadas são gravadas em `comparacao_otimizacoes/results/`.

### Variáveis de ambiente úteis

| Variável | Padrão | Função |
|---|---|---|
| `TCC2_CPU` | último núcleo permitido | núcleo em que o benchmark é fixado |
| `TCC2_REPETITIONS` | 10 (`--full`) | execuções independentes por configuração |
| `TCC2_MIN_TIME` | 0,2 s | tempo mínimo de kernel por execução (P1 e P2) |
| `TCC2_MIN_REPS` | 3 | repetições mínimas por execução |
| `TCC2_ENERGY` | 1 | `0` desliga a passada de energia |
| `TCC2_ENERGY_MIN_TIME` | 1,0 s | tempo mínimo de kernel na passada de energia |
| `TCC2_IDLE_SECONDS` | 20 | duração de cada medição de potência ociosa |
| `TCC2_ALLOW_GOVERNOR` | — | `1` aceita governor diferente de `performance` |
| `TCC2_MARCH` | `native` | alvo do `-march` |

---

## Como as campanhas foram executadas

Para cada flag, o procedimento no Saruê foi:

1. Copiar o pipeline para uma pasta própria e alterar **somente** `CFLAGS` no `Makefile`.
2. Gerar as entradas (`generate_inputs.py all`) e conferir `SHA256SUMS`.
   As cinco campanhas registraram o mesmo manifesto de entradas
   (`input_manifest_sha256 = 25dcdaea…2e20`).
3. Rodar `make validate`, `make vecreport` e o teste `--quick`.
4. Submeter `condor/campanha_full.sub` com `TCC2_ALLOW_GOVERNOR=1`. Dentro do
   job, `run_benchmark.sh` recompila e revalida os binários no próprio nó,
   mede a potência ociosa por 20 s, executa as três passadas do `perf` em CPU 3
   e mede novamente a potência ociosa ao final.
5. Copiar os CSVs consolidados e gerar as figuras fora do servidor.

| Campanha | Flag | Início | Duração aproximada | Linhas brutas |
|---|---|---|---|---|
| O1 | `-O1` | 20/10/2026 16:16 | 22 h 19 min | 10.440 |
| O2 | `-O2` | 21/10/2026 14:35 | 21 h 47 min | 10.440 |
| O3 | `-O3` | 22/10/2026 12:22 | 12 h 43 min | 10.440 |
| Os | `-Os` | 23/10/2026 01:05 | 26 h 35 min | 10.440 |
| O0 | `-O0` | 28/10/2026 09:05 | 56 h 09 min | 10.440 |
| **Total** | | | | **52.200** |

Todos os jobs terminaram com código 0, os seis validadores passaram em todas as
campanhas e nenhuma métrica obrigatória ficou ausente ou não finita.

---

## Dados gerados

Cada campanha produz, em `results/full_AAAAMMDD_HHMMSS/`:

| Arquivo | Conteúdo |
|---|---|
| `environment.txt` | hardware, sistema, compilador, governor, eventos, hashes dos binários, commit |
| `manifest.csv` | lista de configurações executadas |
| `results_raw.csv` | 10.440 linhas: uma por execução e passada |
| `results_summary.csv` | 1.044 configurações com média, mediana, desvio padrão e CV |
| `comparisons_raw.csv` / `comparisons_summary.csv` | 11.820 comparações pareadas (`precision`, `approximation_double`, `approximation_float`, `combined`) com média geométrica |
| `accuracy.csv` | 1.182 comparações numéricas: `error_rel_norm` (Frobenius, principal), `rmse`, `error_max`, `psnr_db`, `error_abs_mean`, `error_rel_mean_elementwise` |
| `vecreport.txt` | laços vetorizados pelo GCC |

Os resultados não estão neste repositório; eles são reproduzidos executando o
pipeline acima.

---

## Principais resultados

| Técnica | Speedup (5 campanhas) | Erro relativo (Frobenius) |
|---|---|---|
| `float` completo, `-O3` | 1,62× (GEMM) a 1,91× (correlação contígua) | ~10⁻⁷ |
| `float` completo, demais flags | ≈ 1× | ~10⁻⁷ |
| `skip_kernel` passo 2 / 3 | 2,40–2,46× / 4,86–5,03× | fortemente dependente do filtro (Sobel é o pior caso) |
| `skip_k` passo 2 / 4 | 2,00–2,02× / 3,92–3,99× | uniforme: 0,027 / 0,047 · normal: ≈ 1 / ≈ √3 |

- A precisão simples só trouxe ganho expressivo quando o GCC vetorizou os laços (`-O3`, AVX de 32 bytes).
- Em entradas normais de média zero, o erro de `skip_k` segue a previsão teórica `√(s − 1)`.
- A energia do pacote caiu na mesma proporção do tempo; a potência média ficou próxima de 22 W.
- Os níveis de otimização não alteraram as saídas numéricas (amplitude do erro entre flags = 0).

Detalhes, figuras e discussão estão no texto do TCC.

---

## Como citar

```bibtex
@misc{arruda2026repositorio,
  author       = {Vinícius Wanderley Arruda},
  title        = {Desempenho, Energia e Precisão em Operações Matriciais
                  Aproximadas em Software: código experimental do TCC2},
  howpublished = {GitHub},
  year         = {2026},
  url          = {https://github.com/CSER-UFT/matrix_convolution}
}
```

O GitHub também exibe o botão **“Cite this repository”** a partir do arquivo
[`CITATION.cff`](CITATION.cff).

---

<div align="center">

Universidade Federal do Tocantins · Curso de Ciência da Computação · 2026

</div>

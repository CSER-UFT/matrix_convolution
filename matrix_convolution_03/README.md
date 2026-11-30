# Campanha `-O3`

Pipeline de medição do TCC2 compilado com `-O3`. As cinco pastas
`matrix_convolution_*` têm o mesmo código; só muda a flag em `CFLAGS` no
`Makefile`.

Requisitos, ambiente do Saruê e o passo a passo completo estão no
[README principal](../README.md).

## Execução resumida

```bash
python3 -m pip install -r requirements.txt
python3 scripts/generate_inputs.py all        # entradas do --quick e do --full
(cd inputs && sha256sum -c SHA256SUMS)
make validate                                 # os seis validadores terminam com "OK:"
TCC2_ALLOW_GOVERNOR=1 timeout 30m scripts/run_benchmark.sh --quick
TCC2_ALLOW_GOVERNOR=1 condor_submit condor/campanha_full.sub
```

`TCC2_ALLOW_GOVERNOR=1` só é necessário quando o governor não é `performance`
(no Saruê era `powersave`). Uma campanha interrompida pode ser retomada com
`scripts/run_benchmark.sh --full --resume results/full_AAAAMMDD_HHMMSS`.

Depois da campanha:

```bash
make plots DATA=results/full_AAAAMMDD_HHMMSS FIGURES=results/figuras_full
```

## Mensagens de erro mais comuns

| Mensagem | Causa provável |
|---|---|
| `nao aceita '--delay=-1 --control'` | `perf` anterior à versão 5.11 |
| `evento obrigatorio indisponivel` | `perf_event_paranoid` alto ou contador indisponível |
| `nenhum evento RAPL disponivel` | energia exige `perf_event_paranoid = 0` (ou `TCC2_ENERGY=0`) |
| `governor ... Use 'performance'` | governor diferente de `performance` sem `TCC2_ALLOW_GOVERNOR=1` |
| `entrada ausente` | entradas geradas só com `full`; use `generate_inputs.py all` |
| `contador ausente ou multiplexado` | NMI watchdog ativo ou disputa por contadores |

## Interface dos programas

```
bin/conv_linear_{double,float} <matriz.bin> <kernel.bin> [--step S] [--reps R | --min-time T] [--dump arq]
bin/conv_malloc_{double,float} <matriz.bin> <kernel.bin> [...]
bin/gemm_{double,float}        <gemm.bin>   <bloco>      [...]
```

`--step 1` é a versão completa. A saída tem `Reps`, `TimeMedian`, `TimeMin`,
`TimeMean`, `KeptTerms` e `Checksum`.

## CSVs gerados

* `results_raw.csv` / `results_summary.csv`: colunas `step`, `kernel_type`,
  `time_min`, `effective_ghz`, `full_operations`, `effective_gops` e, com
  energia, `energy_pkg_j`, `energy_ram_j` (vazia quando não há domínio DRAM),
  `energy_j`, `energy_dynamic_j`, `power_w`, `power_pkg_w`, `edp_js`.
  Contadores e energia são por execução do kernel.
* `comparisons_*.csv`: comparações `precision`, `approximation_double`,
  `approximation_float` e `combined`, com `step`, `time_speedup`,
  `cycles_speedup`, `energy_saving` e `edp_saving`; o resumo traz a média
  geométrica (`*_gmean`).
* `accuracy.csv`: `error_rel_norm` (principal), `psnr_db`, `rmse`, `error_max`,
  `error_abs_mean` e `error_rel_mean_elementwise`.

## Gráficos

`generate_plots.py` gera 28 figuras em 9 categorias (desempenho, comparações,
blocos da GEMM, qualidade numérica, compromisso entre erro e tempo, energia,
microarquitetura, reprodutibilidade e frequência efetiva), com índice em
`INDICE_GRAFICOS.md`. As figuras que não mostram todas as combinações usam o
recorte definido no topo do script (`CONV_DIST`, `CONV_KERNEL`, `GEMM_DIST`).

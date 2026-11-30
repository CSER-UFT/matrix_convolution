> Pós-processamento das cinco campanhas. Os resultados não são versionados: execute antes as campanhas e informe seus diretórios com `--campaign` (ver [README principal](../README.md#9-comparação-entre-as-cinco-flags)).

# Comparação dos níveis de otimização

Este módulo compara as campanhas `-O0`, `-O1`, `-O2`, `-O3` e `-Os` sem
executar novamente os programas C ou os benchmarks.

O script apenas lê os CSVs consolidados das cinco campanhas. Os resultados
originais não são modificados.

## Figuras implementadas

O conjunto inclui:

1. Speedup geral sobre `O0`;
2. Mapa geral de speedup por operação, precisão e técnica;
3. Participação de cada flag entre as melhores configurações;
4. Speedup por tamanho da matriz em `double` e `float`;
5. Tempo absoluto por tamanho em `double` e `float`;
6. Distribuição dos speedups;
7. Comparação direta entre `O2` e `O3`;
8. Ciclos, instruções e IPC relativos a `O0`;
9. Comportamento relativo de cache, L1 e LLC;
10. Energia do pacote relativa a `O0`;
11. EDP relativo a `O0`;
12. Ganho das aproximações em `double` e `float`;
13. Compromisso entre desempenho e erro numérico;
14. Consistência dos erros entre as flags;
15. Coeficiente de variação dos tempos;
16. Diferença entre as passagens P1 e P2;
17. Frequência efetiva corrigida por campanha.

Alguns tipos produzem uma figura para `double` e outra para `float`. Nenhuma
figura possui mais de três painéis. Com os dados atualmente disponíveis, a
execução completa produz **20 figuras comparativas**, cada uma em PDF e
PNG.

## Metodologia

- `O0` é a referência principal;
- as comparações usam a mediana das dez repetições de cada configuração;
- uma configuração somente é comparada com sua correspondente exata;
- razões são resumidas com média geométrica e intervalo de confiança;
- repetições de campanhas diferentes não são consideradas pareadas no tempo;
- energia corresponde ao RAPL do pacote do processador;
- no mapa de vencedores, resultados dentro de 1% do menor tempo são tratados
  como empate prático e dividem o crédito.

## Requisitos

O ambiente deve possuir Python com:

```text
pandas
numpy
matplotlib
scipy
```

As dependências já estão instaladas no ambiente Windows usado no projeto.

## Execução

A partir da raiz `TCC2`:

```powershell
python comparacao_otimizacoes\scripts\generate_comparison_plots.py --clean
```

O script usa por padrão as campanhas:

```text
matrix_convolution_o0/results/full_20261028_090503
matrix_convolution_01/results/full_20261020_161624
matrix_convolution_02/results/full_20261021_143533
matrix_convolution_03/results/full_20261022_122252
matrix_convolution_0s/results/full_20261023_010547
```

## Saída

Quando executado, o script criará:

```text
comparacao_otimizacoes/results/
├── csv/
├── figures/
│   ├── pdf/
│   └── png/
├── INDICE_GRAFICOS.csv
└── INDICE_GRAFICOS.md
```

As tabelas derivadas permitem auditar os valores usados nas figuras. O uso de
`--clean` remove somente a saída comparativa anterior; as cinco campanhas
originais permanecem intactas.

## Caminhos alternativos

Uma campanha pode ser redirecionada sem alterar o script:

```powershell
python comparacao_otimizacoes\scripts\generate_comparison_plots.py `
  --campaign O0=C:\caminho\para\full_o0 `
  --campaign O3=C:\caminho\para\full_o3 `
  --clean
```

## Observação

O script não mede desempenho. Ele apenas realiza o pós-processamento dos dados
já coletados no servidor Saruê.

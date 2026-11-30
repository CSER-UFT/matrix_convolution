#!/usr/bin/env python3
"""Compara as campanhas -O0, -O1, -O2, -O3 e -Os do TCC2.

Lê só os CSVs consolidados das campanhas: não executa os programas nem o perf
e não altera os resultados. Cada configuração é comparada com a mesma
configuração nas outras flags, usando -O0 como referência. As razões de
desempenho são resumidas por média geométrica, e a energia é a do pacote
(RAPL). Cada figura tem um único gráfico (12 x 7 pol.).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:  # IC normal como fallback documentado
    stats = None


OPTIMIZATIONS = ["O0", "O1", "O2", "O3", "Os"]
CANDIDATES = OPTIMIZATIONS[1:]
OPERATIONS = ["conv_linear", "conv_malloc", "gemm"]
PRECISIONS = ["double", "float"]

DEFAULT_CAMPAIGNS = {
    "O0": "matrix_convolution_o0/results/full_20261028_090503",
    "O1": "matrix_convolution_01/results/full_20261020_161624",
    "O2": "matrix_convolution_02/results/full_20261021_143533",
    "O3": "matrix_convolution_03/results/full_20261022_122252",
    "Os": "matrix_convolution_0s/results/full_20261023_010547",
}

CONFIG_KEYS = [
    "operation", "program", "precision", "technique", "step", "N", "dist",
    "parameter", "kernel_type",
]
ACCURACY_KEYS = [
    "operation", "N", "dist", "parameter", "kernel_type", "comparison", "step",
    "reference_program", "candidate_program", "reference_step", "candidate_step",
]

OP_LABEL = {
    "conv_linear": "Convolução contígua",
    "conv_malloc": "Convolução por linhas",
    "gemm": "Multiplicação de matrizes (GEMM)",
}
TECHNIQUE_LABEL = {
    "full": "Completa",
    "skip_kernel": "Skip kernel",
    "skip_k": "Skip k",
}
COMPARISON_LABEL = {
    "precision": "float completo / double completo",
    "approximation_double": "aproximação double",
    "approximation_float": "aproximação float",
    "combined": "float aproximado / double completo",
}

OPT_COLOR = {
    "O0": "#6B7280",
    "O1": "#2563EB",
    "O2": "#16A34A",
    "O3": "#DC2626",
    "Os": "#9333EA",
}
PREC_COLOR = {"double": "#1D4ED8", "float": "#EA580C"}
OP_COLOR = {
    "conv_linear": "#2563EB",
    "conv_malloc": "#16A34A",
    "gemm": "#DC2626",
}
COMPARISON_MARKER = {
    "precision": "o",
    "approximation_double": "s",
    "approximation_float": "^",
    "combined": "D",
}

INK = "#172033"
MUTED = "#5B6474"
GRID = "#D8DEE8"


def configure_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "lines.linewidth": 1.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
    })


def finite(values, positive: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    mask = np.isfinite(array)
    if positive:
        mask &= array > 0
    return array[mask]


def mean_ci(values) -> tuple[float, tuple[float, float]]:
    values = finite(values)
    if len(values) == 0:
        return math.nan, (math.nan, math.nan)
    center = float(np.mean(values))
    if len(values) == 1:
        return center, (0.0, 0.0)
    standard_error = float(np.std(values, ddof=1) / math.sqrt(len(values)))
    critical = float(stats.t.ppf(0.975, len(values) - 1)) if stats else 1.96
    half = critical * standard_error
    return center, (half, half)


def gmean_ci(values) -> tuple[float, tuple[float, float]]:
    values = finite(values, positive=True)
    if len(values) == 0:
        return math.nan, (math.nan, math.nan)
    logs = np.log(values)
    center = float(np.mean(logs))
    result = math.exp(center)
    if len(values) == 1:
        return result, (0.0, 0.0)
    standard_error = float(np.std(logs, ddof=1) / math.sqrt(len(values)))
    critical = float(stats.t.ppf(0.975, len(values) - 1)) if stats else 1.96
    half = critical * standard_error
    low = math.exp(center - half)
    high = math.exp(center + half)
    return result, (result - low, high - result)


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    num = pd.to_numeric(numerator, errors="coerce").to_numpy(dtype=float)
    den = pd.to_numeric(denominator, errors="coerce").to_numpy(dtype=float)
    return np.divide(
        num,
        den,
        out=np.full(num.shape, np.nan, dtype=float),
        where=np.isfinite(num) & np.isfinite(den) & (den != 0),
    )


def labeled_boxplot(ax, values, labels, **kwargs):
    """boxplot com rótulos no Matplotlib 3.9+ (tick_labels) e em versões anteriores (labels)."""
    try:
        return ax.boxplot(values, tick_labels=labels, **kwargs)
    except TypeError:
        return ax.boxplot(values, labels=labels, **kwargs)


def require_columns(frame: pd.DataFrame, columns, source: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Colunas ausentes em {source}: {', '.join(missing)}")


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ["kernel_type", "aux_input", "input"]:
        if column in frame:
            frame[column] = frame[column].fillna("").astype(str)
    for column in ["step", "N", "dist", "parameter", "repetition", "reference_step", "candidate_step"]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    return frame


class CampaignData:
    def __init__(self, root: Path, campaigns: dict[str, Path]):
        self.root = root
        self.paths = campaigns
        self.raw_parts = []
        self.summary_parts = []
        self.comparison_parts = []
        self.accuracy_parts = []
        self._load()
        self.raw = pd.concat(self.raw_parts, ignore_index=True)
        self.summary = pd.concat(self.summary_parts, ignore_index=True)
        self.comparisons = pd.concat(self.comparison_parts, ignore_index=True)
        self.accuracy = pd.concat(self.accuracy_parts, ignore_index=True)
        self._validate_configuration_sets()
        self.paired = self._pair_against_o0()
        self.o2_o3 = self._pair_two("O2", "O3")
        self.tradeoff = self._merge_tradeoff()
        self.accuracy_consistency = self._accuracy_consistency()

    def _load(self) -> None:
        required = {
            "results_raw.csv": self.raw_parts,
            "results_summary.csv": self.summary_parts,
            "comparisons_summary.csv": self.comparison_parts,
            "accuracy.csv": self.accuracy_parts,
        }
        for optimization in OPTIMIZATIONS:
            campaign = self.paths[optimization]
            if not campaign.is_dir():
                raise FileNotFoundError(f"Campanha {optimization} ausente: {campaign}")
            for filename, destination in required.items():
                path = campaign / filename
                if not path.is_file():
                    raise FileNotFoundError(f"Arquivo ausente em {optimization}: {path}")
                frame = normalize_frame(pd.read_csv(path, keep_default_na=False))
                frame["optimization"] = optimization
                destination.append(frame)

        require_columns(self.raw_parts[0], CONFIG_KEYS + ["repetition", "time_p1", "time_p2"], "results_raw.csv")
        require_columns(
            self.summary_parts[0],
            CONFIG_KEYS + [
                "time_sec_median", "cycles_median", "instructions_median", "ipc_median",
                "effective_ghz_median", "time_sec_cv",
            ],
            "results_summary.csv",
        )
        require_columns(
            self.comparison_parts[0],
            ["operation", "N", "dist", "parameter", "kernel_type", "comparison", "step",
             "time_speedup_gmean"],
            "comparisons_summary.csv",
        )
        require_columns(
            self.accuracy_parts[0],
            ACCURACY_KEYS + ["error_rel_norm", "rmse", "psnr_db"],
            "accuracy.csv",
        )

    def _validate_configuration_sets(self) -> None:
        reference = self.summary[self.summary.optimization == "O0"]
        if reference.duplicated(CONFIG_KEYS).any():
            raise ValueError("Configurações duplicadas no resumo de O0")
        reference_keys = set(map(tuple, reference[CONFIG_KEYS].itertuples(index=False, name=None)))
        for optimization in OPTIMIZATIONS[1:]:
            subset = self.summary[self.summary.optimization == optimization]
            if subset.duplicated(CONFIG_KEYS).any():
                raise ValueError(f"Configurações duplicadas no resumo de {optimization}")
            keys = set(map(tuple, subset[CONFIG_KEYS].itertuples(index=False, name=None)))
            missing = reference_keys - keys
            extra = keys - reference_keys
            if missing or extra:
                raise ValueError(
                    f"Campanha {optimization} não corresponde a O0: "
                    f"{len(missing)} ausentes, {len(extra)} extras"
                )

    @staticmethod
    def _metric_columns(frame: pd.DataFrame) -> list[str]:
        desired = [
            "time_sec_median", "cycles_median", "instructions_median", "ipc_median",
            "cache_miss_rate_median", "l1_dcache_load_misses_median",
            "llc_load_misses_median", "effective_ghz_median", "energy_j_median",
            "edp_js_median", "time_sec_cv",
        ]
        return [column for column in desired if column in frame]

    def _pair_two(self, reference_label: str, candidate_label: str) -> pd.DataFrame:
        metrics = self._metric_columns(self.summary)
        reference = self.summary[self.summary.optimization == reference_label][CONFIG_KEYS + metrics]
        candidate = self.summary[self.summary.optimization == candidate_label][CONFIG_KEYS + metrics]
        merged = reference.merge(candidate, on=CONFIG_KEYS, suffixes=("_reference", "_candidate"), validate="one_to_one")
        merged["reference_optimization"] = reference_label
        merged["optimization"] = candidate_label

        def ratio(name: str, inverse: bool = False):
            left = merged[f"{name}_{'candidate' if inverse else 'reference'}"]
            right = merged[f"{name}_{'reference' if inverse else 'candidate'}"]
            return safe_ratio(left, right)

        merged["time_speedup"] = ratio("time_sec_median")
        merged["cycles_speedup"] = ratio("cycles_median")
        merged["instruction_reduction"] = ratio("instructions_median")
        merged["ipc_ratio"] = ratio("ipc_median", inverse=True)
        if "energy_j_median_reference" in merged:
            merged["energy_speedup"] = ratio("energy_j_median")
        if "edp_js_median_reference" in merged:
            merged["edp_speedup"] = ratio("edp_js_median")
        if "cache_miss_rate_median_reference" in merged:
            merged["cache_miss_ratio"] = ratio("cache_miss_rate_median", inverse=True)
        if "l1_dcache_load_misses_median_reference" in merged:
            merged["l1_miss_ratio"] = ratio("l1_dcache_load_misses_median", inverse=True)
        if "llc_load_misses_median_reference" in merged:
            merged["llc_miss_ratio"] = ratio("llc_load_misses_median", inverse=True)
        if "effective_ghz_median_reference" in merged:
            merged["frequency_ratio"] = ratio("effective_ghz_median", inverse=True)
        return merged

    def _pair_against_o0(self) -> pd.DataFrame:
        return pd.concat([self._pair_two("O0", candidate) for candidate in CANDIDATES], ignore_index=True)

    def _merge_tradeoff(self) -> pd.DataFrame:
        keys = [
            "optimization", "operation", "N", "dist", "parameter", "kernel_type",
            "comparison", "step", "reference_program", "candidate_program",
        ]
        comparisons = self.comparisons.copy()
        accuracy = self.accuracy.copy()
        available = [column for column in keys if column in comparisons and column in accuracy]
        merged = comparisons.merge(accuracy, on=available, how="inner", validate="one_to_one")
        if len(merged) != len(comparisons):
            raise ValueError(
                f"Junção desempenho/erro incompleta: {len(merged)} de {len(comparisons)} linhas"
            )
        return merged

    def _accuracy_consistency(self) -> pd.DataFrame:
        metrics = [column for column in ["error_rel_norm", "rmse", "psnr_db"] if column in self.accuracy]
        records = []
        for keys, subset in self.accuracy.groupby(ACCURACY_KEYS, dropna=False):
            if set(subset.optimization) != set(OPTIMIZATIONS):
                raise ValueError(f"Comparação de precisão incompleta: {keys}")
            record = dict(zip(ACCURACY_KEYS, keys))
            for metric in metrics:
                values = pd.to_numeric(subset[metric], errors="coerce").to_numpy(dtype=float)
                finite_values = values[np.isfinite(values)]
                record[f"{metric}_span"] = (
                    float(finite_values.max() - finite_values.min()) if len(finite_values) else math.nan
                )
            records.append(record)
        return pd.DataFrame(records)


class ComparisonPlotter:
    def __init__(self, data: CampaignData, output: Path, formats: list[str], dpi: int, winner_tolerance: float):
        self.data = data
        self.output = output
        self.formats = formats
        self.dpi = dpi
        self.winner_tolerance = winner_tolerance
        self.index: list[dict[str, str]] = []

    @staticmethod
    def style_axis(ax, xlabel=None, ylabel=None, title=None, logy=False) -> None:
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        if title:
            panel_title = (title
                           .replace("Convolução contígua", "Convolução\ncontígua")
                           .replace("Convolução por linhas", "Convolução\npor linhas")
                           .replace("Multiplicação de matrizes (GEMM)",
                                    "Multiplicação de matrizes\n(GEMM)"))
            ax.set_title(panel_title, loc="left", fontsize=14, color=INK, pad=6)
        if logy:
            ax.set_yscale("log")
        ax.grid(True, color=GRID, linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelcolor=INK)

    @staticmethod
    def reference_line(ax, value=1.0) -> None:
        ax.axhline(value, color=MUTED, linewidth=1.1, linestyle="--", zorder=0)

    @staticmethod
    def title(fig, title: str, subtitle: str) -> None:
        """Não desenha título geral: ele fica na legenda da figura no texto."""
        del fig, title, subtitle

    def save(self, fig, category: str, name: str, title: str, question: str, source: str, filters: str) -> None:
        axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
        if len(axes) <= 1:
            self._save_figure(fig, category, name, title, question, source, filters)
            return

        fallback_ylabel = next((ax.get_ylabel() for ax in axes if ax.get_ylabel()), "")
        figure_handles, figure_labels = [], []
        for legend in fig.legends:
            labels = [text.get_text() for text in legend.get_texts()]
            handles = list(getattr(legend, "legend_handles", []))
            if handles and labels:
                figure_handles, figure_labels = handles, labels
            legend.set_visible(False)

        for position, ax in enumerate(axes, start=1):
            for candidate in axes:
                candidate.set_visible(candidate is ax)
            ax.tick_params(axis="y", labelleft=True)
            if fallback_ylabel and not ax.get_ylabel():
                ax.set_ylabel(fallback_ylabel)
            fig.set_size_inches(12.0, 7.0, forward=True)
            ax.set_position([0.15, 0.18, 0.81, 0.76])

            if ax.get_legend() is None:
                handles, labels = ax.get_legend_handles_labels()
                if not handles:
                    handles, labels = figure_handles, figure_labels
                if handles:
                    legend_columns = 2 if max(map(len, labels), default=0) > 15 else min(len(handles), 3)
                    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.20),
                              ncol=legend_columns, frameon=False, fontsize=12)

            descriptor = ax.get_title(loc="left") or ax.get_title() or ax.get_ylabel() or f"painel_{position}"
            panel_name = f"{name}_{self._slug(descriptor)}"
            panel_title = f"{title} — {descriptor.replace(chr(10), ' ')}"
            panel_filters = f"{filters}; painel={descriptor.replace(chr(10), ' ')}"
            self._save_figure(fig, category, panel_name, panel_title, question, source, panel_filters,
                              close=False)
        plt.close(fig)

    @staticmethod
    def _slug(value: str) -> str:
        value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
        value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
        return value or "grafico"

    def _save_figure(self, fig, category, name, title, question, source, filters, close=True) -> None:
        # Rótulos extensos ficam em duas colunas para preservar legibilidade
        # e espaço vertical na composição unitária usada pelo artigo.
        legends = list(fig.legends)
        legends.extend(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
        for legend in legends:
            labels = [text.get_text() for text in legend.get_texts()]
            if labels and max(map(len, labels)) > 15 and hasattr(legend, "set_ncols"):
                legend.set_ncols(2)
        paths = []
        for extension in self.formats:
            directory = self.output / "figures" / extension / category
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{name}.{extension}"
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
            paths.append(path.relative_to(self.output).as_posix())
        if close:
            plt.close(fig)
        self.index.append({
            "categoria": category,
            "figura": name,
            "titulo": title,
            "pergunta": question,
            "fonte": source,
            "filtros": filters,
            "arquivos": "; ".join(paths),
        })

    @staticmethod
    def operation_panels(width=12.0, height=7.0, sharey=False):
        fig, axes = plt.subplots(1, 3, figsize=(width * 3, height), sharey=sharey, squeeze=False)
        return fig, axes[0]

    def _geomean_bars(self, ax, data, metric: str, hue: str | None = None) -> None:
        x = np.arange(len(CANDIDATES), dtype=float)
        if hue is None:
            groups = [(None, data)]
            width = 0.65
        else:
            values = [value for value in PRECISIONS if value in set(data[hue])]
            groups = [(value, data[data[hue] == value]) for value in values]
            width = 0.72 / max(len(groups), 1)
        for index, (value, subset) in enumerate(groups):
            centers, errors = [], []
            for optimization in CANDIDATES:
                center, error = gmean_ci(subset[subset.optimization == optimization][metric])
                centers.append(center)
                errors.append(error)
            offset = (index - (len(groups) - 1) / 2) * width
            color = PREC_COLOR.get(value, "#2563EB")
            ax.bar(x + offset, centers, width=width * 0.92, color=color, alpha=0.82,
                   label=value if value else None, edgecolor="white", linewidth=0.7)
            ax.errorbar(x + offset, centers, yerr=np.asarray(errors).T, fmt="none",
                        ecolor=INK, elinewidth=1.0, capsize=2.5)
        ax.set_xticks(x, CANDIDATES)

    def overview_speedup(self) -> None:
        fig, axes = self.operation_panels(sharey=True)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.paired[self.data.paired.operation == operation]
            self._geomean_bars(ax, subset, "time_speedup", "precision")
            self.reference_line(ax)
            self.style_axis(ax, "Otimização", "Speedup sobre O0" if ax is axes[0] else None, OP_LABEL[operation])
        handles = [Patch(facecolor=PREC_COLOR[p], label=p) for p in PRECISIONS]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.06, 1, 1.00))
        title = "Ganho geral dos níveis de otimização"
        self.title(fig, title, "O0 é a referência; média geométrica e IC 95% das configurações correspondentes.")
        self.save(fig, "01_visao_geral", "speedup_geral_o0", title,
                  "Quanto cada nível melhora o tempo em relação a O0?", "comparacao_configuracoes.csv",
                  "todas as configurações; separado por operação e precisão")

    def speedup_by_size(self) -> None:
        data = self.data.paired[(self.data.paired.technique == "full") & (self.data.paired.step == 1)]
        for precision in PRECISIONS:
            fig, axes = self.operation_panels(sharey=False)
            for ax, operation in zip(axes, OPERATIONS):
                subset = data[(data.operation == operation) & (data.precision == precision)]
                for optimization in CANDIDATES:
                    points = []
                    for n, group in subset[subset.optimization == optimization].groupby("N"):
                        center, error = gmean_ci(group.time_speedup)
                        points.append((n, center, error))
                    if not points:
                        continue
                    points.sort()
                    x = np.array([p[0] for p in points])
                    y = np.array([p[1] for p in points])
                    e = np.array([p[2] for p in points]).T
                    ax.errorbar(x, y, yerr=e, color=OPT_COLOR[optimization], marker="o",
                                capsize=2.5, label=optimization)
                self.reference_line(ax)
                self.style_axis(ax, "Ordem da matriz (N)", "Speedup sobre O0" if ax is axes[0] else None, OP_LABEL[operation])
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted(subset.N.unique()))
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            fig.legend(handles=[Line2D([], [], color=OPT_COLOR[o], marker="o", label=o) for o in CANDIDATES],
                       loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
            fig.tight_layout(rect=(0, 0.06, 1, 1.00))
            title = f"Speedup por tamanho da matriz: {precision}"
            self.title(fig, title, "Somente versões completas; média geométrica e IC 95%.")
            self.save(fig, "02_desempenho", f"speedup_por_n_{precision}", title,
                      "O benefício do compilador depende do tamanho do problema?", "comparacao_configuracoes.csv",
                      f"técnica completa; precisão {precision}")

    def absolute_time_by_size(self) -> None:
        data = self.data.summary[(self.data.summary.technique == "full") & (self.data.summary.step == 1)]
        for precision in PRECISIONS:
            fig, axes = self.operation_panels(sharey=False)
            for ax, operation in zip(axes, OPERATIONS):
                subset = data[(data.operation == operation) & (data.precision == precision)]
                for optimization in OPTIMIZATIONS:
                    points = []
                    for n, group in subset[subset.optimization == optimization].groupby("N"):
                        center, error = gmean_ci(group.time_sec_median)
                        points.append((n, center, error))
                    if not points:
                        continue
                    points.sort()
                    ax.errorbar(
                        [p[0] for p in points], [p[1] for p in points],
                        yerr=np.asarray([p[2] for p in points]).T,
                        color=OPT_COLOR[optimization], marker="o", capsize=2.5, label=optimization,
                    )
                self.style_axis(ax, "Ordem da matriz (N)", "Tempo mediano (s)" if ax is axes[0] else None,
                                OP_LABEL[operation], logy=True)
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted(subset.N.unique()))
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            fig.legend(handles=[Line2D([], [], color=OPT_COLOR[o], marker="o", label=o) for o in OPTIMIZATIONS],
                       loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
            fig.tight_layout(rect=(0, 0.06, 1, 1.00))
            title = f"Tempo absoluto por tamanho: {precision}"
            self.title(fig, title, "Somente versões completas; média geométrica e escala logarítmica no tempo.")
            self.save(fig, "02_desempenho", f"tempo_absoluto_por_n_{precision}", title,
                      "Qual é a magnitude real dos tempos, além do speedup?", "resumos_consolidados.csv",
                      f"técnica completa; precisão {precision}")

    def speedup_distribution(self) -> None:
        fig, axes = self.operation_panels(sharey=True)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.paired[self.data.paired.operation == operation]
            values = [finite(subset[subset.optimization == opt].time_speedup, positive=True) for opt in CANDIDATES]
            boxes = labeled_boxplot(ax, values, CANDIDATES, patch_artist=True, showfliers=True,
                                    medianprops={"color": INK, "linewidth": 1.5})
            for patch, optimization in zip(boxes["boxes"], CANDIDATES):
                patch.set_facecolor(OPT_COLOR[optimization]); patch.set_alpha(0.55)
            self.reference_line(ax)
            self.style_axis(ax, "Otimização", "Speedup sobre O0" if ax is axes[0] else None, OP_LABEL[operation])
        fig.tight_layout(rect=(0, 0.01, 1, 1.00))
        title = "Distribuição do ganho sobre O0"
        self.title(fig, title, "Cada ponto representa uma configuração correspondente; a linha indica ausência de ganho.")
        self.save(fig, "02_desempenho", "distribuicao_speedup", title,
                  "A otimização ajuda de forma consistente?", "comparacao_configuracoes.csv", "todas as configurações")

    def o2_vs_o3(self) -> None:
        fig, axes = self.operation_panels(sharey=True)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.o2_o3[self.data.o2_o3.operation == operation]
            values = [finite(subset[subset.precision == precision].time_speedup, positive=True) for precision in PRECISIONS]
            boxes = labeled_boxplot(ax, values, PRECISIONS, patch_artist=True,
                                    medianprops={"color": INK, "linewidth": 1.5})
            for patch, precision in zip(boxes["boxes"], PRECISIONS):
                patch.set_facecolor(PREC_COLOR[precision]); patch.set_alpha(0.6)
            self.reference_line(ax)
            self.style_axis(ax, "Precisão", "Tempo O2 / tempo O3" if ax is axes[0] else None, OP_LABEL[operation])
        fig.tight_layout(rect=(0, 0.01, 1, 1.00))
        title = "Benefício adicional de O3 sobre O2"
        self.title(fig, title, "Acima de 1: O3 mais rápido; distribuição das configurações correspondentes.")
        self.save(fig, "02_desempenho", "o2_vs_o3", title,
                  "O ganho adicional de O3 é relevante?", "comparacao_o2_o3.csv", "todas as configurações")

    def winner_map(self) -> pd.DataFrame:
        pivot = self.data.summary.pivot(index=CONFIG_KEYS, columns="optimization", values="time_sec_median")
        records = []
        for index, row in pivot.iterrows():
            minimum = float(row.min())
            winners = [opt for opt in OPTIMIZATIONS if row[opt] <= minimum * (1.0 + self.winner_tolerance)]
            operation = index[CONFIG_KEYS.index("operation")]
            for winner in winners:
                records.append({"operation": operation, "optimization": winner, "credit": 1.0 / len(winners)})
        winners = pd.DataFrame(records)
        totals = winners.groupby("operation").credit.sum()
        result = winners.groupby(["operation", "optimization"]).credit.sum().reset_index()
        result["percent"] = result.apply(lambda row: 100.0 * row.credit / totals[row.operation], axis=1)

        fig, ax = plt.subplots(figsize=(12.0, 7.0))
        y = np.arange(len(OPERATIONS))
        left = np.zeros(len(OPERATIONS))
        for optimization in OPTIMIZATIONS:
            values = []
            for operation in OPERATIONS:
                match = result[(result.operation == operation) & (result.optimization == optimization)]
                values.append(float(match.percent.iloc[0]) if len(match) else 0.0)
            ax.barh(y, values, left=left, color=OPT_COLOR[optimization], label=optimization)
            left += np.asarray(values)
        ax.set_yticks(y, [OP_LABEL[operation] for operation in OPERATIONS])
        ax.set_xlim(0, 100)
        self.style_axis(ax, "Participação entre os melhores (%)", None)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1.00))
        title = "Qual otimização vence cada configuração?"
        self.title(fig, title, f"Empate prático: tempo até {self.winner_tolerance * 100:.1f}% do menor; crédito dividido entre empatados.")
        self.save(fig, "01_visao_geral", "mapa_vencedores", title,
                  "Qual flag aparece com maior frequência entre os melhores resultados?", "vencedores.csv",
                  "medianas das dez repetições")
        return result

    def overview_heatmap(self) -> None:
        data = self.data.paired.copy()
        data["category"] = data.apply(
            lambda row: (
                f"{OP_LABEL[row.operation]}\n"
                f"{row.precision} | {TECHNIQUE_LABEL.get(row.technique, row.technique)}"
            ),
            axis=1,
        )
        categories = list(dict.fromkeys(data.category))
        matrix = np.full((len(categories), len(CANDIDATES)), np.nan)
        for i, category in enumerate(categories):
            for j, optimization in enumerate(CANDIDATES):
                values = data[(data.category == category) & (data.optimization == optimization)].time_speedup
                matrix[i, j] = gmean_ci(values)[0]
        fig, ax = plt.subplots(figsize=(12.0, 7.0))
        image = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=max(0.5, np.nanpercentile(matrix, 5)),
                          vmax=np.nanpercentile(matrix, 95))
        ax.set_xticks(range(len(CANDIDATES)), CANDIDATES)
        ax.set_yticks(range(len(categories)), categories)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}×", ha="center", va="center", fontsize=11, color=INK)
        colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.08, fraction=0.04)
        colorbar.set_label("Speedup geométrico sobre O0")
        fig.tight_layout(rect=(0, 0, 1, 1.00))
        title = "Mapa geral do efeito das flags"
        self.title(fig, title, "Speedup geométrico por operação, precisão e técnica.")
        self.save(fig, "01_visao_geral", "heatmap_speedup", title,
                  "Em quais partes do experimento cada flag ajuda mais?", "comparacao_configuracoes.csv",
                  "agrupado por operação, precisão e técnica")

    def mechanisms(self) -> None:
        metrics = [
            ("cycles_speedup", "Redução de ciclos (O0 / Ox)"),
            ("instruction_reduction", "Redução de instruções (O0 / Ox)"),
            ("ipc_ratio", "Razão de IPC (Ox / O0)"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(36.0, 7.0), squeeze=False)
        axes = axes[0]
        x = np.arange(len(CANDIDATES))
        width = 0.23
        for ax, (metric, ylabel) in zip(axes, metrics):
            for index, operation in enumerate(OPERATIONS):
                values, errors = [], []
                subset = self.data.paired[self.data.paired.operation == operation]
                for optimization in CANDIDATES:
                    center, error = gmean_ci(subset[subset.optimization == optimization][metric])
                    values.append(center); errors.append(error)
                offset = (index - 1) * width
                ax.bar(x + offset, values, width=width, color=OP_COLOR[operation], alpha=0.82, label=OP_LABEL[operation])
                ax.errorbar(x + offset, values, yerr=np.asarray(errors).T, fmt="none", ecolor=INK, capsize=2)
            ax.set_xticks(x, CANDIDATES)
            self.reference_line(ax)
            self.style_axis(ax, "Otimização", ylabel)
        fig.legend(handles=[Patch(facecolor=OP_COLOR[o], label=OP_LABEL[o]) for o in OPERATIONS],
                   loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.08, 1, 1.00))
        title = "Mecanismos do ganho de desempenho"
        self.title(fig, title, "Média geométrica e IC 95%; acima de 1 indica melhoria sobre O0.")
        self.save(fig, "03_microarquitetura", "ciclos_instrucoes_ipc", title,
                  "O ganho vem de menos instruções, menos ciclos ou maior IPC?", "comparacao_configuracoes.csv",
                  "todas as configurações")

    def cache(self) -> None:
        metrics = [
            ("cache_miss_ratio", "Taxa de cache Ox / O0"),
            ("l1_miss_ratio", "Falhas L1 Ox / O0"),
            ("llc_miss_ratio", "Falhas LLC Ox / O0"),
        ]
        available = [(metric, label) for metric, label in metrics if metric in self.data.paired]
        if not available:
            return
        fig, axes = plt.subplots(1, len(available), figsize=(12.0 * len(available), 7.0), squeeze=False)
        axes = axes[0]
        for ax, (metric, label) in zip(axes, available):
            x = np.arange(len(CANDIDATES))
            width = 0.23
            for index, operation in enumerate(OPERATIONS):
                subset = self.data.paired[self.data.paired.operation == operation]
                centers, errors = [], []
                for optimization in CANDIDATES:
                    center, error = gmean_ci(subset[subset.optimization == optimization][metric])
                    centers.append(center); errors.append(error)
                offset = (index - 1) * width
                ax.bar(x + offset, centers, width=width, color=OP_COLOR[operation], alpha=0.82)
                ax.errorbar(x + offset, centers, yerr=np.asarray(errors).T, fmt="none", ecolor=INK, capsize=2)
            ax.set_xticks(x, CANDIDATES)
            self.reference_line(ax)
            self.style_axis(ax, "Otimização", label)
        fig.legend(handles=[Patch(facecolor=OP_COLOR[o], label=OP_LABEL[o]) for o in OPERATIONS],
                   loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.08, 1, 1.00))
        title = "Efeito das flags na hierarquia de cache"
        self.title(fig, title, "Razão Ox/O0; abaixo de 1 indica menos falhas ou menor taxa.")
        self.save(fig, "03_microarquitetura", "cache_relativo", title,
                  "As otimizações alteraram o comportamento de memória?", "comparacao_configuracoes.csv",
                  "todas as configurações com denominador não nulo")

    def energy_metric(self, metric: str, name: str, label: str, question: str) -> None:
        if metric not in self.data.paired:
            return
        fig, axes = self.operation_panels(sharey=True)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.paired[self.data.paired.operation == operation]
            self._geomean_bars(ax, subset, metric, "precision")
            self.reference_line(ax)
            self.style_axis(ax, "Otimização", label if ax is axes[0] else None, OP_LABEL[operation])
        fig.legend(handles=[Patch(facecolor=PREC_COLOR[p], label=p) for p in PRECISIONS],
                   loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.06, 1, 1.00))
        title = label
        self.title(fig, title, "O0 é a referência; média geométrica e IC 95%.")
        self.save(fig, "04_energia", name, title, question, "comparacao_configuracoes.csv",
                  "energia RAPL do pacote do processador")

    def approximation_speedup(self) -> None:
        data = self.data.comparisons[self.data.comparisons.comparison.isin(["approximation_double", "approximation_float"])]
        for precision, comparison in [("double", "approximation_double"), ("float", "approximation_float")]:
            fig, axes = self.operation_panels(sharey=False)
            for ax, operation in zip(axes, OPERATIONS):
                subset = data[(data.operation == operation) & (data.comparison == comparison)]
                for optimization in OPTIMIZATIONS:
                    points = []
                    for step, group in subset[subset.optimization == optimization].groupby("step"):
                        center, error = gmean_ci(group.time_speedup_gmean)
                        points.append((step, center, error))
                    if not points:
                        continue
                    points.sort()
                    ax.errorbar(
                        [p[0] for p in points], [p[1] for p in points],
                        yerr=np.asarray([p[2] for p in points]).T,
                        color=OPT_COLOR[optimization], marker="o", capsize=2.5, label=optimization,
                    )
                self.reference_line(ax)
                self.style_axis(ax, "Passo", "Speedup completa / aproximada" if ax is axes[0] else None,
                                OP_LABEL[operation])
                ax.set_xticks(sorted(subset.step.unique()))
            fig.legend(handles=[Line2D([], [], color=OPT_COLOR[o], marker="o", label=o) for o in OPTIMIZATIONS],
                       loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
            fig.tight_layout(rect=(0, 0.06, 1, 1.00))
            title = f"Ganho da aproximação em {precision}"
            self.title(fig, title, "Cada aproximação é comparada à versão completa da mesma precisão.")
            self.save(fig, "05_aproximacao", f"speedup_aproximacao_{precision}", title,
                      "A flag do compilador altera o benefício de pular operações?", "comparacoes_consolidadas.csv",
                      f"aproximações em {precision}")

    def performance_error_tradeoff(self) -> None:
        fig, axes = self.operation_panels(sharey=False)
        comparisons = ["precision", "approximation_double", "approximation_float", "combined"]
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.tradeoff[self.data.tradeoff.operation == operation].copy()
            errors = pd.to_numeric(subset.error_rel_norm, errors="coerce").to_numpy(dtype=float)
            positive = errors[np.isfinite(errors) & (errors > 0)]
            floor = float(positive.min() / 10.0) if len(positive) else 1e-18
            subset["error_for_plot"] = np.where(np.isfinite(errors) & (errors > 0), errors, floor)
            for optimization in OPTIMIZATIONS:
                for comparison in comparisons:
                    group = subset[(subset.optimization == optimization) & (subset.comparison == comparison)]
                    if group.empty:
                        continue
                    ax.scatter(
                        pd.to_numeric(group.error_for_plot, errors="coerce"),
                        pd.to_numeric(group.time_speedup_gmean, errors="coerce"),
                        s=22, alpha=0.45, color=OPT_COLOR[optimization],
                        marker=COMPARISON_MARKER[comparison], edgecolors="none",
                    )
            self.reference_line(ax)
            self.style_axis(ax, "Erro relativo (norma)", "Speedup" if ax is axes[0] else None,
                            OP_LABEL[operation], logy=True)
            ax.set_xscale("log")
        optimization_handles = [Patch(facecolor=OPT_COLOR[o], label=o) for o in OPTIMIZATIONS]
        comparison_handles = [Line2D([], [], color=INK, marker=COMPARISON_MARKER[c], linestyle="", label=COMPARISON_LABEL[c])
                              for c in comparisons]
        fig.legend(handles=optimization_handles + comparison_handles, loc="lower center", ncol=5,
                   frameon=False, bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout(rect=(0, 0.16, 1, 1.00))
        title = "Compromisso entre desempenho e erro numérico"
        self.title(fig, title, "Cada ponto representa uma configuração; erros nulos aparecem no piso da escala logarítmica.")
        self.save(fig, "06_precisao", "tradeoff_desempenho_erro", title,
                  "Qual desempenho é obtido para cada custo numérico?", "tradeoff_consolidado.csv",
                  "todas as comparações de precisão e aproximação")

    def accuracy_consistency(self) -> None:
        metrics = [
            ("error_rel_norm_span", "Amplitude do\nerro relativo"),
            ("rmse_span", "Amplitude do\nRMSE"),
            ("psnr_db_span", "Amplitude do\nPSNR (dB)"),
        ]
        available = [(metric, label) for metric, label in metrics if metric in self.data.accuracy_consistency]
        if not available:
            return
        matrix = np.zeros((len(OPERATIONS), len(available)), dtype=float)
        for row, operation in enumerate(OPERATIONS):
            subset = self.data.accuracy_consistency[
                self.data.accuracy_consistency.operation == operation
            ]
            for column, (metric, _) in enumerate(available):
                values = finite(subset[metric])
                matrix[row, column] = float(values.max()) if len(values) else math.nan

        fig, ax = plt.subplots(figsize=(12.0, 7.0))
        positive = matrix[np.isfinite(matrix) & (matrix > 0)]
        if len(positive):
            floor = float(positive.min() / 10.0)
            display = np.log10(np.maximum(matrix, floor))
            image = ax.imshow(display, aspect="auto", cmap="YlOrRd")
            colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.16, fraction=0.05)
            colorbar.set_label("log10 da maior amplitude entre as flags")
        else:
            ax.imshow(np.zeros_like(matrix), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#DCFCE7"]))

        ax.set_yticks(range(len(OPERATIONS)), [OP_LABEL[operation] for operation in OPERATIONS])
        ax.set_xticks(range(len(available)), [label for _, label in available])
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                text = "0\n(idêntico)" if value == 0 else f"{value:.3e}"
                ax.text(column, row, text, ha="center", va="center", fontsize=11, color=INK)
        ax.tick_params(axis="x", rotation=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout(rect=(0, 0.02, 1, 1.00))
        title = "Consistência numérica entre as flags"
        self.title(fig, title, "Amplitude máxima menos mínima entre O0, O1, O2, O3 e Os para a mesma comparação.")
        self.save(fig, "06_precisao", "consistencia_erro_flags", title,
                  "A otimização do compilador alterou os erros numéricos?", "consistencia_precisao.csv",
                  "configurações correspondentes nas cinco campanhas")

    def frequency(self) -> None:
        fig, axes = self.operation_panels(sharey=True)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.summary[self.data.summary.operation == operation]
            values = [finite(subset[subset.optimization == opt].effective_ghz_median, positive=True) for opt in OPTIMIZATIONS]
            boxes = labeled_boxplot(ax, values, OPTIMIZATIONS, patch_artist=True,
                                    medianprops={"color": INK, "linewidth": 1.5}, showfliers=True)
            for patch, optimization in zip(boxes["boxes"], OPTIMIZATIONS):
                patch.set_facecolor(OPT_COLOR[optimization]); patch.set_alpha(0.55)
            self.style_axis(ax, "Otimização", "Frequência efetiva (GHz)" if ax is axes[0] else None,
                            OP_LABEL[operation])
        fig.tight_layout(rect=(0, 0.01, 1, 1.00))
        title = "Frequência efetiva por campanha"
        self.title(fig, title, "Ciclos e tempo medidos juntos em P1; governor powersave e turbo desativado.")
        self.save(fig, "08_diagnosticos", "frequencia_efetiva_flags", title,
                  "A frequência pode explicar diferenças entre campanhas?", "resumos_consolidados.csv",
                  "todas as configurações")

    def variability(self) -> None:
        fig, axes = self.operation_panels(sharey=False)
        for ax, operation in zip(axes, OPERATIONS):
            subset = self.data.summary[self.data.summary.operation == operation].copy()
            subset["cv_percent"] = 100.0 * pd.to_numeric(subset.time_sec_cv, errors="coerce")
            values = [finite(subset[subset.optimization == opt].cv_percent) for opt in OPTIMIZATIONS]
            boxes = labeled_boxplot(ax, values, OPTIMIZATIONS, patch_artist=True,
                                    medianprops={"color": INK, "linewidth": 1.5}, showfliers=True)
            for patch, optimization in zip(boxes["boxes"], OPTIMIZATIONS):
                patch.set_facecolor(OPT_COLOR[optimization]); patch.set_alpha(0.55)
            self.style_axis(ax, "Otimização", "CV do tempo (%)" if ax is axes[0] else None, OP_LABEL[operation])
        fig.tight_layout(rect=(0, 0.01, 1, 1.00))
        title = "Variabilidade das dez repetições"
        self.title(fig, title, "Coeficiente de variação do tempo por configuração; valores menores indicam maior estabilidade.")
        self.save(fig, "07_confiabilidade", "cv_tempo_flags", title,
                  "As campanhas apresentaram dispersões semelhantes?", "resumos_consolidados.csv",
                  "dez repetições por configuração")

    def p1_p2_difference(self) -> None:
        data = self.data.raw.copy()
        p1 = pd.to_numeric(data.time_p1, errors="coerce")
        p2 = pd.to_numeric(data.time_p2, errors="coerce")
        data["p1_p2_percent"] = 100.0 * (p1 - p2).abs() / (0.5 * (p1 + p2))
        fig, axes = self.operation_panels(sharey=False)
        for ax, operation in zip(axes, OPERATIONS):
            subset = data[data.operation == operation]
            values = [finite(subset[subset.optimization == opt].p1_p2_percent) for opt in OPTIMIZATIONS]
            boxes = labeled_boxplot(ax, values, OPTIMIZATIONS, patch_artist=True, showfliers=True,
                                    medianprops={"color": INK, "linewidth": 1.5})
            for patch, optimization in zip(boxes["boxes"], OPTIMIZATIONS):
                patch.set_facecolor(OPT_COLOR[optimization]); patch.set_alpha(0.55)
            self.style_axis(ax, "Otimização", "Diferença relativa P1/P2 (%)" if ax is axes[0] else None,
                            OP_LABEL[operation])
        fig.tight_layout(rect=(0, 0.01, 1, 1.00))
        title = "Consistência temporal entre as passagens P1 e P2"
        self.title(fig, title, "Diferença absoluta dividida pela média das duas medições; menor é melhor.")
        self.save(fig, "07_confiabilidade", "diferenca_p1_p2", title,
                  "As duas passagens independentes produziram tempos semelhantes?", "dados_brutos_consolidados.csv",
                  "todas as repetições")

    def write_tables(self, winners: pd.DataFrame) -> None:
        directory = self.output / "csv"
        directory.mkdir(parents=True, exist_ok=True)
        self.data.paired.to_csv(directory / "comparacao_configuracoes.csv", index=False)
        self.data.o2_o3.to_csv(directory / "comparacao_o2_o3.csv", index=False)
        self.data.raw.to_csv(directory / "dados_brutos_consolidados.csv", index=False)
        self.data.summary.to_csv(directory / "resumos_consolidados.csv", index=False)
        self.data.comparisons.to_csv(directory / "comparacoes_consolidadas.csv", index=False)
        self.data.tradeoff.to_csv(directory / "tradeoff_consolidado.csv", index=False)
        self.data.accuracy_consistency.to_csv(directory / "consistencia_precisao.csv", index=False)
        winners.to_csv(directory / "vencedores.csv", index=False)

    def write_index(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        csv_path = self.output / "INDICE_GRAFICOS.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.index[0].keys())
            writer.writeheader(); writer.writerows(self.index)
        lines = [
            "# Índice dos gráficos comparativos", "",
            f"Total: **{len(self.index)} figuras**, em {', '.join(self.formats)}.", "",
            "Referência principal: **O0**. Razões de desempenho usam configurações correspondentes.", "",
            "| Categoria | Figura | Pergunta | Filtros | Fonte |", "| --- | --- | --- | --- | --- |",
        ]
        for item in self.index:
            lines.append(
                f"| `{item['categoria']}` | `{item['figura']}` | {item['pergunta']} | "
                f"{item['filtros']} | `{item['fonte']}` |"
            )
        (self.output / "INDICE_GRAFICOS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self) -> None:
        self.overview_speedup()
        self.overview_heatmap()
        winners = self.winner_map()
        self.speedup_by_size()
        self.absolute_time_by_size()
        self.speedup_distribution()
        self.o2_vs_o3()
        self.mechanisms()
        self.cache()
        self.energy_metric("energy_speedup", "energia_relativa_o0", "Redução de energia (O0 / Ox)",
                           "As otimizações reduziram a energia do pacote?")
        self.energy_metric("edp_speedup", "edp_relativo_o0", "Melhoria de EDP (O0 / Ox)",
                           "Qual flag oferece o melhor compromisso entre tempo e energia?")
        self.approximation_speedup()
        self.performance_error_tradeoff()
        self.accuracy_consistency()
        self.variability()
        self.p1_p2_difference()
        self.frequency()
        self.write_tables(winners)
        self.write_index()


def parse_campaign_overrides(values: list[str], root: Path) -> dict[str, Path]:
    result = {label: (root / relative).resolve() for label, relative in DEFAULT_CAMPAIGNS.items()}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Campanha inválida: {value}; use ROTULO=CAMINHO")
        label, raw_path = value.split("=", 1)
        label = label.strip()
        if label not in OPTIMIZATIONS:
            raise ValueError(f"Rótulo desconhecido: {label}")
        path = Path(raw_path.strip())
        result[label] = (path if path.is_absolute() else root / path).resolve()
    return result


def main() -> None:
    script_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Gera comparações entre O0, O1, O2, O3 e Os.")
    parser.add_argument("--root", type=Path, default=script_root, help="raiz que contém as cinco campanhas")
    parser.add_argument("--output", type=Path, default=None, help="diretório de saída")
    parser.add_argument("--campaign", action="append", default=[], metavar="ROTULO=CAMINHO",
                        help="sobrescreve o caminho de uma campanha; pode ser repetido")
    parser.add_argument("--formats", default="pdf,png", help="pdf,png,svg separados por vírgula")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--winner-tolerance", type=float, default=0.01,
                        help="tolerância relativa para empate no mapa de vencedores")
    parser.add_argument("--clean", action="store_true", help="remove somente a saída comparativa anterior")
    args = parser.parse_args()

    root = args.root.resolve()
    output = (args.output or (root / "comparacao_otimizacoes" / "results")).resolve()
    formats = [item.strip().lower() for item in args.formats.split(",") if item.strip()]
    invalid = sorted(set(formats) - {"pdf", "png", "svg"})
    if invalid:
        raise SystemExit("Formatos inválidos: " + ", ".join(invalid))
    if not 0 <= args.winner_tolerance <= 0.25:
        raise SystemExit("--winner-tolerance deve estar entre 0 e 0.25")
    campaigns = parse_campaign_overrides(args.campaign, root)

    if args.clean and output.exists():
        shutil.rmtree(output)
    configure_style()
    data = CampaignData(root, campaigns)
    plotter = ComparisonPlotter(data, output, formats, args.dpi, args.winner_tolerance)
    plotter.run()
    print(f"Comparação concluída: {len(plotter.index)} figuras em {output}")
    print(f"Índice: {output / 'INDICE_GRAFICOS.md'}")


if __name__ == "__main__":
    main()

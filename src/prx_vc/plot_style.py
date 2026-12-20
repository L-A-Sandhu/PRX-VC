"""Regional forecast reporting style."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib as mpl

import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator

FONT_SIZE = 11

MANUSCRIPT_WIDTH = 6.75

THREE_PANEL_HEIGHT = 2.95

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE - 1,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.format": "pdf",
    "savefig.dpi": 300,
})

MODEL_COLOR = {
    "edRVFL": "#0072B2",
    "LSTM": "#E69F00",
    "TCN": "#009E73",
    "iTransformer": "#CC79A7",
    "PatchTST": "#56B4E9",
    "PRX-Net": "#D55E00",
}

MODEL_MARKER = {
    "edRVFL": "o",
    "LSTM": "s",
    "TCN": "^",
    "iTransformer": "D",
    "PatchTST": "P",
    "PRX-Net": "*",
}

MODEL_LINESTYLE = {
    "edRVFL": "-",
    "LSTM": "--",
    "TCN": "-.",
    "iTransformer": ":",
    "PatchTST": "-",
    "PRX-Net": "-",
}

MODEL_LABEL = {
    "edRVFL": "edRVFL",
    "LSTM": "LSTM",
    "TCN": "TCN",
    "iTransformer": "iTransformer",
    "PatchTST": "PatchTST",
    "PRX-Net": "PRX-Net",
}

METRIC_PANELS = [
    ("NRMSE_percent", "NRMSE (%)"),
    ("NMAE_percent", "NMAE (%)"),
    ("R2", r"$R^2$"),
]

def aggregate_cross_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["Model", "Horizon"], as_index=False)[
            ["RMSE", "MAE", "R2", "NRMSE_percent", "NMAE_percent"]
        ]
        .mean()
    )

def apply_axis_format(ax, metric: str) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.42, color="#D8E7F3")
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color("#334E68")

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))

    if metric == "R2":
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        y = []
        for line in ax.lines:
            y.extend(line.get_ydata())
        if y:
            ymin = float(np.nanmin(y))
            ymax = float(np.nanmax(y))
            span = max(ymax - ymin, 0.006)
            ax.set_ylim(ymin - 0.18 * span, ymax + 0.18 * span)

def plot_top3_horizon(df: pd.DataFrame, models: list[str], out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(MANUSCRIPT_WIDTH, THREE_PANEL_HEIGHT))

    # Tighten the y-label padding and inter-panel spacing so long labels such as
    # NRMSE (%) are not clipped while preserving a compact manuscript layout.
    fig.subplots_adjust(
        left=0.088,
        right=0.992,
        bottom=0.225,
        top=0.775,
        wspace=0.46,
    )

    handles = []
    labels = []

    for ax, (metric, ylabel) in zip(axes, METRIC_PANELS):
        for model in models:
            sub = df[df["Model"] == model].sort_values("Horizon").copy()
            if sub.empty:
                continue

            color = MODEL_COLOR.get(model, "#4E79A7")
            marker = MODEL_MARKER.get(model, "o")
            linestyle = MODEL_LINESTYLE.get(model, "-")

            line, = ax.plot(
                sub["Horizon"],
                sub[metric],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4.2 if marker != "*" else 6.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                linewidth=1.35 if model not in ["A6 PRX-Net", "PRX-Net"] else 1.65,
                label=MODEL_LABEL.get(model, model),
            )

            if metric == METRIC_PANELS[0][0]:
                handles.append(line)
                labels.append(MODEL_LABEL.get(model, model))

        ax.set_xlabel("Forecast horizon (h)", labelpad=6)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.tick_params(axis="y", pad=2)
        ax.set_xticks(sorted(df["Horizon"].unique()))
        apply_axis_format(ax, metric)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(3, len(labels)),
        frameon=False,
        columnspacing=1.05,
        handlelength=1.80,
        handletextpad=0.40,
    )

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"[WRITE] {out_pdf}")

"""Figures for the paper, drawn from results/*.csv (run the experiment scripts first).

  paper/figures/gap_vs_length.png - simulated Sharpe gap vs 1/N against history length, one curve per method
  paper/figures/backtest.png      - realized Sharpe gap vs 1/N on real data, volatility-scaled weights
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import portfolio as base  # applies the shared rcParams style
from simulation_backtest import LABELS, METHODS, OUT

FIG_DIR = base.ROOT / "paper" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"
# Validated categorical order (dataviz reference palette, light mode).
COLORS = {"sample": "#257de0", "ridge": "#f47230", "lw": "#00b894", "shrink": "#6a4ce2", "shrink_lw": "#f2a600"}
MARKERS = {"sample": "o", "ridge": "s", "lw": "^", "shrink": "D", "shrink_lw": "v"}
DASHES = {"shrink_lw": (4, 2)}
MAX_GAP = 0.1804 - 0.1428  # best possible Sharpe minus 1/N's


def gap_vs_length():
    summary = pd.read_csv(OUT / "simulation_summary.csv")
    crossings = pd.read_csv(OUT / "crossovers.csv").set_index("method")
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for method in METHODS:
        curve = summary[summary["method"] == method].sort_values("length")
        color = COLORS[method]
        ax.fill_between(curve["length"], curve["low"], curve["high"], color=color, alpha=0.18, linewidth=0)
        line, = ax.plot(curve["length"], curve["gap"], color=color, linewidth=2, marker=MARKERS[method],
                        markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, label=LABELS[method])
        if method in DASHES:
            line.set_dashes(DASHES[method])
    ax.axhline(0, color=MUTED, linewidth=1.2, linestyle="--")
    ax.axhline(MAX_GAP, color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate(f"Known parameters: +{MAX_GAP:.3f}", (62, MAX_GAP), xytext=(0, 4), textcoords="offset points",
                color=MUTED, fontsize=8)
    ax.annotate("1/N", (62, 0), xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=8)

    # Crossovers: a tick on the zero line plus the interval as a short bar; one label per cluster.
    groups = [(("shrink", "shrink_lw"), 0.024, "Mean shrinkage\n(±LW): {lo}–{hi} mo"),
              (("lw", "sample", "ridge"), -0.022, "LW / sample / ridge:\n{lo}–{hi} mo")]
    for methods, y_text, template in groups:
        for method in methods:
            row = crossings.loc[method]
            ax.plot([row["low"], row["high"]], [0, 0], color=COLORS[method], linewidth=4, alpha=0.6,
                    solid_capstyle="butt", zorder=4)
            ax.plot(row["crossover_months"], 0, marker="|", color=INK, markersize=10, zorder=5)
        values = crossings.loc[list(methods), "crossover_months"]
        x = values.mean()
        ax.annotate(template.format(lo=int(round(values.min())), hi=int(round(values.max()))), (x, 0),
                    xytext=(x, y_text), textcoords="data", ha="center", va="top" if y_text < 0 else "bottom", fontsize=8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})

    ax.set_xscale("log")
    ticks = [60, 120, 240, 480, 960, 1920, 3840]
    ax.set_xticks(ticks, [f"{t:,}\n({t // 12} yr)" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.08, 0.042)
    ax.set(xlabel="Months of history used to estimate the portfolio",
           ylabel="True monthly Sharpe ratio minus 1/N's",
           title="Simulation: Sharpe gap vs 1/N, 1,000 histories per length")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(FIG_DIR / "gap_vs_length.png", dpi=220)


def backtest():
    table = pd.read_csv(OUT / "backtest_summary.csv")
    ml = pd.read_csv(OUT / "ml_backtest_summary.csv")
    windows = sorted(table["window"].unique())
    # Top to bottom: forecasters (ridge, RF, MLP), a gap, then the shrinkage estimators and the baseline.
    order = [("ridge", "Ridge forecast"), ("rf", "Random forest"), ("mlp", "Neural network (MLP)"), None,
             ("shrink_lw", LABELS["shrink_lw"]), ("shrink", LABELS["shrink"]), ("lw", LABELS["lw"]),
             ("sample", "Sample (baseline)")]
    colors = {**COLORS, "rf": MUTED, "mlp": MUTED}
    markers = {**MARKERS, "rf": "P", "mlp": "X"}
    ys = {item[0]: len(order) - 1 - i for i, item in enumerate(order) if item}
    fig, axes = plt.subplots(1, len(windows), figsize=(7.2, 3.9), sharey=True, constrained_layout=True)
    for ax, window in zip(axes, windows):
        rows = table[(table["window"] == window) & (table["right"] == "1/N")].set_index("left")
        ml_rows = ml[(ml["window"] == window) & (ml["right"] == "1/N")].set_index("left")
        for method, y in ys.items():
            row = ml_rows.loc[method] if method in ("rf", "mlp") else rows.loc[method]
            ax.plot([row["low"], row["high"]], [y, y], color=colors[method], linewidth=2.2, solid_capstyle="round")
            ax.plot(row["gap"], y, marker=markers[method], color=colors[method], markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=1.2, linestyle="--")
        ax.set_xlim(-0.2, 0.08)
        ax.grid(False, axis="y")
        months = int(rows["months_scored"].iloc[0])
        ax.set_title(f"{window}-month window\n{months:,} test months", fontsize=9, loc="center")
        ax.set_xlabel("Realized Sharpe minus 1/N's", fontsize=8)
    axes[0].set_yticks(list(ys.values()), [label for item in order if item for label in [item[1]]], fontsize=8)
    fig.suptitle("Real data: rolling backtest with volatility-scaled weights",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(FIG_DIR / "backtest.png", dpi=220)


if __name__ == "__main__":
    gap_vs_length()
    backtest()

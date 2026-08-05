from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_ORDER = ["ordinary_var", "sparse_var", "pcmci"]
METHOD_LABELS = {
    "ordinary_var": "ordinary var",
    "sparse_var": "sparse var",
    "pcmci": "pcmci+",
}
CONDITION_ORDER = ["ideal", "measurement", "observation", "context_observed", "context_hidden"]
CONDITION_LABELS = {
    "ideal": "ideal",
    "measurement": "measurement",
    "observation": "observation",
    "context_observed": "context observed",
    "context_hidden": "context hidden",
}


def recovery_by_condition(
    main: pd.DataFrame,
    path: str | Path,
    intervals: pd.DataFrame | None = None,
) -> None:
    """plot mean cross-edge f1 across observation conditions."""
    pivot = (
        main.loc[main["method"].isin(METHOD_ORDER)]
        .pivot(index="condition", columns="method", values="f1")
        .reindex(index=CONDITION_ORDER, columns=METHOD_ORDER)
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(pivot.index))
    width = 0.24
    interval_lookup = None
    if intervals is not None:
        interval_lookup = (
            intervals.loc[
                intervals["metric"].eq("f1")
                & intervals["method"].isin(METHOD_ORDER)
            ]
            .set_index(["condition", "method"])
        )

    for index, method in enumerate(METHOD_ORDER):
        estimates = pivot[method].to_numpy()
        errors = None
        if interval_lookup is not None:
            lows = np.array([
                interval_lookup.loc[(condition, method), "bootstrap_ci_low"]
                for condition in pivot.index
            ])
            highs = np.array([
                interval_lookup.loc[(condition, method), "bootstrap_ci_high"]
                for condition in pivot.index
            ])
            errors = np.vstack([estimates - lows, highs - estimates])
        ax.bar(
            x + (index - 1) * width,
            estimates,
            width=width,
            label=METHOD_LABELS[method],
            yerr=errors,
            capsize=2 if errors is not None else 0,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[item] for item in pivot.index], rotation=20, ha="right")
    ax.set_ylabel("mean cross-edge f1")
    ax.set_title("graph recovery across observation conditions")
    ax.set_ylim(0, 0.55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def edge_strength_figure(strength: pd.DataFrame, path: str | Path) -> None:
    """plot recovery under weak and moderate true edges."""
    pivot = (
        strength.loc[strength["method"].isin(METHOD_ORDER)]
        .pivot(index="edge_strength_label", columns="method", values="f1")
        .reindex(index=["weak", "moderate"], columns=METHOD_ORDER)
    )

    fig, ax = plt.subplots(figsize=(8, 5.2))
    x = np.arange(len(pivot.index))
    width = 0.24
    for index, method in enumerate(METHOD_ORDER):
        ax.bar(
            x + (index - 1) * width,
            pivot[method],
            width=width,
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["0.08", "0.15"])
    ax.set_xlabel("true cross-edge magnitude")
    ax.set_ylabel("mean cross-edge f1")
    ax.set_title("recovery depends strongly on edge magnitude")
    ax.set_ylim(0, 0.55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def hidden_context_tradeoff(intervals: pd.DataFrame, path: str | Path) -> None:
    """plot paired f1 and false-positive changes when context is hidden."""
    frame = intervals.loc[
        intervals["contrast"].eq("context_hidden_minus_context_observed")
        & intervals["method"].isin(METHOD_ORDER)
        & intervals["metric"].isin(["f1", "false_positive_rate"])
    ].copy()
    pivot = frame.pivot(index="method", columns="metric", values="estimate").reindex(METHOD_ORDER)
    low = frame.pivot(index="method", columns="metric", values="bootstrap_ci_low").reindex(METHOD_ORDER)
    high = frame.pivot(index="method", columns="metric", values="bootstrap_ci_high").reindex(METHOD_ORDER)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(pivot.index))
    width = 0.34
    for offset, metric, label in [
        (-width / 2, "f1", "change in f1"),
        (width / 2, "false_positive_rate", "change in false-positive rate"),
    ]:
        estimates = pivot[metric].to_numpy()
        errors = np.vstack([
            estimates - low[metric].to_numpy(),
            high[metric].to_numpy() - estimates,
        ])
        ax.bar(x + offset, estimates, width=width, label=label, yerr=errors, capsize=3)
    ax.axhline(0, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[item] for item in pivot.index])
    ax.set_ylabel("hidden minus observed context")
    ax.set_title("hidden context raises apparent recovery and false positives")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_figures(table_dir: str | Path, figure_dir: str | Path) -> list[Path]:
    """regenerate all repository figures from result tables."""
    table_dir = Path(table_dir)
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    main = pd.read_csv(table_dir / "main_results.csv")
    strength = pd.read_csv(table_dir / "edge_strength.csv")
    intervals = pd.read_csv(table_dir / "paired_contrast_intervals.csv")
    primary_intervals = pd.read_csv(table_dir / "bootstrap_intervals.csv")

    paths = [
        figure_dir / "recovery_by_condition.png",
        figure_dir / "edge_strength.png",
        figure_dir / "hidden_context_tradeoff.png",
    ]
    recovery_by_condition(main, paths[0], primary_intervals)
    edge_strength_figure(strength, paths[1])
    hidden_context_tradeoff(intervals, paths[2])
    return paths

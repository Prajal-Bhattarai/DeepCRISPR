"""Matplotlib figures (headless 'Agg' backend): EDA and evaluation plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .preprocessing import CELL_LINE_COLUMN, CELL_LINE_DISPLAY, TARGET_COLUMN  # noqa: E402

DPI = 130


def _display(name: str) -> str:
    return CELL_LINE_DISPLAY.get(name, name)


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------------------- EDA
def plot_efficacy_distributions(df: pd.DataFrame, path: str | Path) -> None:
    """Histogram of normalized efficacy: all data (left) and per cell line (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df[TARGET_COLUMN], bins=40, color="#4C78A8", edgecolor="white")
    axes[0].set(xlabel="Normalized efficacy", ylabel="Number of observations",
                title="All cell lines combined")
    for name, group in df.groupby(CELL_LINE_COLUMN):
        axes[1].hist(group[TARGET_COLUMN], bins=40, density=True, histtype="step",
                     linewidth=1.8, label=_display(name))
    axes[1].set(xlabel="Normalized efficacy", ylabel="Density", title="Per cell line (density)")
    axes[1].legend()
    _save(fig, path)


def plot_boxplot_by_cell_line(df: pd.DataFrame, path: str | Path) -> None:
    names = sorted(df[CELL_LINE_COLUMN].unique())
    data = [df.loc[df[CELL_LINE_COLUMN] == n, TARGET_COLUMN] for n in names]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(data, tick_labels=[_display(n) for n in names])
    ax.set(xlabel="Cell line", ylabel="Normalized efficacy", title="sgRNA efficacy across cell lines")
    _save(fig, path)


# ------------------------------------------------------------------------ evaluation
def plot_loss_curves(history: pd.DataFrame, path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss (MSE)")
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss (MSE)")
    best = history.loc[history["val_loss"].idxmin()]
    ax.axvline(best["epoch"], color="grey", linestyle="--", linewidth=1,
               label=f"Best epoch ({int(best['epoch'])})")
    ax.set(xlabel="Epoch", ylabel="MSE loss", title=title)
    ax.legend()
    _save(fig, path)


def plot_actual_vs_predicted(y_true, y_pred, path: str | Path, title: str, metrics: dict | None = None) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.35, color="#4C78A8")
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1, label="Perfect prediction")
    if metrics:
        text = f"Pearson r = {metrics['pearson']:.3f}\nSpearman = {metrics['spearman']:.3f}\nR² = {metrics['r2']:.3f}"
        ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set(xlabel="Actual normalized efficacy", ylabel="Predicted normalized efficacy", title=title)
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_residuals(y_true, y_pred, path: str | Path, title: str) -> None:
    """Residual = actual - predicted. Histogram (left) and residual vs. prediction (right)."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(residuals, bins=40, color="#F58518", edgecolor="white")
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set(xlabel="Residual (actual - predicted)", ylabel="Count", title=f"{title}: residual distribution")
    axes[1].scatter(y_pred, residuals, s=8, alpha=0.35, color="#F58518")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set(xlabel="Predicted normalized efficacy", ylabel="Residual", title="Residuals vs. prediction")
    _save(fig, path)


def plot_error_distribution(y_true, y_pred, path: str | Path, title: str) -> None:
    """Distribution of absolute prediction errors."""
    errors = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(errors, bins=40, color="#54A24B", edgecolor="white")
    ax.axvline(errors.mean(), color="black", linestyle="--", label=f"Mean = {errors.mean():.3f}")
    ax.axvline(np.median(errors), color="grey", linestyle=":", label=f"Median = {np.median(errors):.3f}")
    ax.set(xlabel="Absolute error |actual - predicted|", ylabel="Count", title=f"{title}: prediction error")
    ax.legend()
    _save(fig, path)


def plot_per_cell_line(per_line: dict, path: str | Path, title: str) -> None:
    """Bar charts of Pearson correlation and RMSE for each cell line."""
    names = list(per_line)
    labels = [_display(n) for n in names]
    pearson = [per_line[n]["pearson"] if per_line[n]["pearson"] is not None else np.nan for n in names]
    rmse = [per_line[n]["rmse"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, pearson, color="#4C78A8")
    axes[0].set(ylabel="Pearson r", title=f"{title}: Pearson by cell line")
    axes[1].bar(labels, rmse, color="#E45756")
    axes[1].set(ylabel="RMSE", title="RMSE by cell line")
    _save(fig, path)


def plot_model_comparison(per_model: dict[str, dict], path: str | Path) -> None:
    """Grouped bars: Pearson correlation per cell line (plus overall) for several models."""
    models = list(per_model)
    groups = ["overall"] + [k for k in next(iter(per_model.values()))["per_cell_line"]]
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, model in enumerate(models):
        values = []
        for g in groups:
            m = per_model[model]["overall"] if g == "overall" else per_model[model]["per_cell_line"][g]
            values.append(np.nan if m["pearson"] is None else m["pearson"])
        ax.bar(np.arange(len(groups)) + i * width, values, width, label=model)
    ax.set_xticks(np.arange(len(groups)) + width * (len(models) - 1) / 2)
    ax.set_xticklabels(["Overall"] + [_display(g) for g in groups[1:]])
    ax.set(ylabel="Pearson r (test set)", title="Test-set Pearson correlation by cell line")
    ax.legend(fontsize=8)
    _save(fig, path)

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss_curves(history: dict, path, title="Training curves"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="validation")
    ax.set(xlabel="epoch", ylabel="MSE loss", title=title)
    ax.legend()
    _save(fig, path)


def plot_actual_vs_pred(y_true, y_pred, path, title="Actual vs predicted"):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.3)
    lo, hi = min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set(xlabel="actual efficacy", ylabel="predicted efficacy", title=title)
    _save(fig, path)


def plot_residuals(y_true, y_pred, path, title="Residuals"):
    res = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    sns.histplot(res, kde=True, ax=axes[0])
    axes[0].set(xlabel="actual - predicted", title=title)
    axes[1].scatter(y_pred, res, s=6, alpha=0.3)
    axes[1].axhline(0, color="r", ls="--", lw=1)
    axes[1].set(xlabel="predicted", ylabel="residual", title="Residuals vs predicted")
    _save(fig, path)


def plot_model_comparison(metrics_df: pd.DataFrame, path, metrics=("RMSE", "R2", "Pearson", "Spearman")):
    """metrics_df: index = model name, columns include `metrics`."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        metrics_df[m].plot.bar(ax=ax)
        ax.set(title=m, xlabel="")
        ax.tick_params(axis="x", rotation=45)
    _save(fig, path)


def plot_importance(values: np.ndarray, path, title, xlabels=None, ylabel="importance"):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(np.arange(len(values)), values)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(xlabels if xlabels is not None else np.arange(1, len(values) + 1), fontsize=8)
    ax.set(xlabel="position (5' to 3')", ylabel=ylabel, title=title)
    _save(fig, path)


def plot_heatmap(matrix: np.ndarray, path, title, yticklabels="ACGT"):
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.heatmap(matrix, ax=ax, cmap="coolwarm", center=0, yticklabels=list(yticklabels),
                xticklabels=np.arange(1, matrix.shape[1] + 1))
    ax.set(xlabel="position (5' to 3')", title=title)
    _save(fig, path)

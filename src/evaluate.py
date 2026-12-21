"""Regression metrics, test-set evaluation and result files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import visualization as viz
from .preprocessing import CELL_LINE_COLUMN, SEQUENCE_COLUMN, TARGET_COLUMN
from .utils import save_json


def compute_metrics(y_true, y_pred) -> dict:
    """MAE, MSE, RMSE, R², Pearson and Spearman. Undefined correlations are NaN.

    * MAE  - average absolute error, in the units of the target.
    * MSE / RMSE - squared error; RMSE is back in target units and penalises large errors.
    * R²   - fraction of target variance explained (0 = as good as predicting the mean; can be < 0).
    * Pearson - linear correlation between predictions and truth.
    * Spearman - rank correlation (does the model order sgRNAs correctly?).
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    mse = float(mean_squared_error(y_true, y_pred))
    metrics = {
        "n": int(y_true.size),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)) if y_true.size >= 2 else float("nan"),
        "pearson": float("nan"),
        "spearman": float("nan"),
    }
    if y_true.size >= 2 and np.ptp(y_true) > 1e-12 and np.ptp(y_pred) > 1e-12:  # correlation needs variance
        metrics["pearson"] = float(pearsonr(y_true, y_pred)[0])
        metrics["spearman"] = float(spearmanr(y_true, y_pred)[0])
    return metrics


def per_cell_line_metrics(y_true, y_pred, cell_names) -> dict:
    """Metrics computed separately within each cell line."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cell_names = np.asarray(cell_names)
    return {
        name: compute_metrics(y_true[cell_names == name], y_pred[cell_names == name])
        for name in sorted(set(cell_names.tolist()))
    }


def predict_loader(model, loader, device):
    """Run the model over a DataLoader -> (y_true, y_pred, cell_idx) NumPy arrays."""
    import torch

    model.eval()
    preds, targets, cells = [], [], []
    with torch.no_grad():
        for x, cell, y in loader:
            out = model(x.to(device), cell.to(device))
            preds.append(out.detach().cpu().numpy())
            targets.append(y.numpy())
            cells.append(cell.numpy())
    return np.concatenate(targets), np.concatenate(preds), np.concatenate(cells)


def evaluate_predictions(
    name: str,
    split: str,
    sequences,
    cell_names,
    y_true,
    y_pred,
    dirs: dict[str, Path],
    *,
    make_plots: bool = False,
    save_predictions: bool = False,
    title: str | None = None,
) -> dict:
    """Compute overall + per-cell-line metrics, save JSON (and optionally CSV/plots)."""
    overall = compute_metrics(y_true, y_pred)
    per_line = per_cell_line_metrics(y_true, y_pred, cell_names)
    result = {"name": name, "split": split, "overall": overall, "per_cell_line": per_line}
    save_json(result, dirs["metrics"] / f"{name}_{split}_metrics.json")

    if save_predictions:
        pd.DataFrame(
            {SEQUENCE_COLUMN: list(sequences), CELL_LINE_COLUMN: list(cell_names),
             "actual": y_true, "predicted": y_pred}
        ).to_csv(dirs["experiments"] / f"{name}_{split}_predictions.csv", index=False)

    if make_plots:
        label = title or name
        plots = dirs["plots"]
        viz.plot_actual_vs_predicted(y_true, y_pred, plots / f"{name}_{split}_actual_vs_predicted.png",
                                     f"{label} ({split})", overall)
        viz.plot_residuals(y_true, y_pred, plots / f"{name}_{split}_residuals.png", label)
        viz.plot_error_distribution(y_true, y_pred, plots / f"{name}_{split}_error_distribution.png", label)
        viz.plot_per_cell_line(per_line, plots / f"{name}_{split}_per_cell_line.png", label)
    return result


def evaluate_checkpoint(cfg: dict, checkpoint_path, device, split: str = "test", dirs=None) -> dict:
    """Load a checkpoint and evaluate it on one partition (default: the untouched test set)."""
    from .data_loader import get_splits
    from .dataset import make_dataloaders
    from .model import load_checkpoint
    from .utils import result_dirs

    dirs = dirs or result_dirs(cfg)
    model, ckpt = load_checkpoint(checkpoint_path, device)
    meta = ckpt["meta"]
    _, splits, _ = get_splits(cfg)
    loaders = make_dataloaders(
        {split: splits[split]}, meta["cell_lines"], batch_size=256,
        sequence_length=meta["sequence_length"],
    )
    loader = loaders[split]
    y_true, y_pred, _ = predict_loader(model, loader, device)
    return evaluate_predictions(
        meta["name"], split, loader.dataset.sequences, loader.dataset.cell_line_names,
        y_true, y_pred, dirs, make_plots=True, save_predictions=True,
        title=meta.get("display_name", meta["name"]),
    )

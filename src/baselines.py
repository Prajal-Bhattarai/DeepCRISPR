"""Non-deep-learning baselines evaluated on the same train/val/test partitions."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import compute_metrics, evaluate_predictions
from .preprocessing import (
    BASES,
    CELL_LINE_COLUMN,
    SEQUENCE_COLUMN,
    TARGET_COLUMN,
    encode_cell_lines,
    validate_sequence,
)
from .utils import save_json


def kmer_features(sequences, kmer_sizes=(1, 2, 3)) -> np.ndarray:
    """Position-independent k-mer frequencies (each k contributes 4**k columns)."""
    vocab = {k: {"".join(p): i for i, p in enumerate(itertools.product(BASES, repeat=k))} for k in kmer_sizes}
    offsets, total = {}, 0
    for k in kmer_sizes:
        offsets[k] = total
        total += 4**k
    sequences = [validate_sequence(s) for s in sequences]
    features = np.zeros((len(sequences), total), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for k in kmer_sizes:
            windows = len(seq) - k + 1
            for i in range(windows):
                features[row, offsets[k] + vocab[k][seq[i : i + k]]] += 1.0 / windows
    return features


class MeanBaseline:
    """Always predicts the training-set mean efficacy."""

    def fit(self, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, n: int):
        return np.full(n, self.mean_)


class CellLineMeanBaseline:
    """Predicts the training-set mean efficacy of the observation's cell line."""

    def fit(self, cell_names, y):
        cell_names, y = np.asarray(cell_names), np.asarray(y)
        self.global_mean_ = float(np.mean(y))
        self.means_ = {c: float(y[cell_names == c].mean()) for c in set(cell_names.tolist())}
        return self

    def predict(self, cell_names):
        return np.array([self.means_.get(c, self.global_mean_) for c in cell_names])


def _design_matrix(frame, kmer_sizes, cell_lines, with_cell_line: bool) -> np.ndarray:
    features = kmer_features(frame[SEQUENCE_COLUMN], kmer_sizes)
    if with_cell_line:
        idx = encode_cell_lines(frame[CELL_LINE_COLUMN], cell_lines)
        features = np.hstack([features, np.eye(len(cell_lines), dtype=np.float32)[idx]])
    return features


def run_baselines(cfg: dict, splits: dict, cell_lines: list[str], dirs: dict) -> dict:
    """Fit all baselines on train, tune ridge alpha on validation, report val and test."""
    train, val, test = splits["train"], splits["val"], splits["test"]
    y_train, y_val, y_test = (d[TARGET_COLUMN].to_numpy() for d in (train, val, test))
    kmer_sizes = tuple(cfg["baselines"]["kmer_sizes"])
    alphas = cfg["baselines"]["ridge_alphas"]
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    configs: dict[str, dict] = {}

    mean_model = MeanBaseline().fit(y_train)
    predictions["mean_baseline"] = (mean_model.predict(len(val)), mean_model.predict(len(test)))
    configs["mean_baseline"] = {"train_mean": mean_model.mean_}

    cell_model = CellLineMeanBaseline().fit(train[CELL_LINE_COLUMN], y_train)
    predictions["cell_line_mean_baseline"] = (
        cell_model.predict(val[CELL_LINE_COLUMN]), cell_model.predict(test[CELL_LINE_COLUMN]))
    configs["cell_line_mean_baseline"] = {"train_means": cell_model.means_}

    for name, with_cell in (("kmer_ridge", False), ("kmer_cellline_ridge", True)):
        x_train = _design_matrix(train, kmer_sizes, cell_lines, with_cell)
        x_val = _design_matrix(val, kmer_sizes, cell_lines, with_cell)
        x_test = _design_matrix(test, kmer_sizes, cell_lines, with_cell)
        best = None
        for alpha in alphas:  # alpha is selected on the validation set only
            with warnings.catch_warnings():
                # k-mer frequencies of one k sum to 1 (collinear columns), so very small alphas are
                # ill-conditioned; sklearn warns but the solution is still valid for model selection.
                warnings.filterwarnings("ignore", message="An ill-conditioned matrix")
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x_train, y_train)
            val_mse = compute_metrics(y_val, model.predict(x_val))["mse"]
            if best is None or val_mse < best[0]:
                best = (val_mse, alpha, model)
        _, best_alpha, best_model = best
        predictions[name] = (best_model.predict(x_val), best_model.predict(x_test))
        configs[name] = {"kmer_sizes": list(kmer_sizes), "n_features": int(x_train.shape[1]),
                         "selected_alpha": best_alpha, "alphas_tried": alphas}

    results = {}
    for name, (p_val, p_test) in predictions.items():
        evaluate_predictions(name, "val", val[SEQUENCE_COLUMN], val[CELL_LINE_COLUMN], y_val, p_val, dirs)
        results[name] = evaluate_predictions(
            name, "test", test[SEQUENCE_COLUMN], test[CELL_LINE_COLUMN], y_test, p_test, dirs,
            save_predictions=False)
        save_json(configs[name], dirs["experiments"] / f"{name}_training_config.json")
    return results

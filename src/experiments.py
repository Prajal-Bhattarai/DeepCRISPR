"""High-level commands: prepare, baselines, comparison table, model selection, sweep."""
from __future__ import annotations

import itertools
import shutil

import pandas as pd

from . import visualization as viz
from .baselines import run_baselines
from .data_loader import get_splits
from .evaluate import evaluate_checkpoint
from .preprocessing import CELL_LINE_COLUMN, split_assignment_table
from .utils import MODEL_INFO, load_json, result_dirs, save_json

CNN_MODELS = ("sequence_cnn", "cellline_cnn")


def prepare(cfg: dict) -> dict:
    """Validate data, create the leakage-free split, save a data report and EDA plots."""
    dirs = result_dirs(cfg)
    df, splits, report = get_splits(cfg)
    save_json(report, dirs["metrics"] / "data_report.json")
    split_assignment_table(splits).to_csv(dirs["processed"] / "split_assignment.csv", index=False)
    viz.plot_efficacy_distributions(df, dirs["plots"] / "eda_efficacy_distribution.png")
    viz.plot_boxplot_by_cell_line(df, dirs["plots"] / "eda_boxplot_by_cell_line.png")
    print(f"Rows: {report['n_rows']} | unique sgRNAs: {report['n_unique_sequences']}")
    print(f"Rows per partition: {report['split_rows']}")
    print(f"Unique sequences per partition: {report['split_unique_sequences']}")
    print(f"Sequence overlaps between partitions: {report['split_sequence_overlaps']}")
    return report


def run_baseline_experiments(cfg: dict) -> dict:
    dirs = result_dirs(cfg)
    df, splits, _ = get_splits(cfg)
    cell_lines = list(cfg["data"]["sheets"])
    results = run_baselines(cfg, splits, cell_lines, dirs)
    for name, res in results.items():
        o = res["overall"]
        print(f"{name:26s} test MAE {o['mae']:.4f} | RMSE {o['rmse']:.4f} | R2 {o['r2']:.4f}")
    return results


def train_cnn(cfg: dict, model_type: str, device, overrides: dict | None = None, name: str | None = None) -> dict:
    from .train import train_model  # imported lazily: needs PyTorch

    df, splits, _ = get_splits(cfg)
    return train_model(cfg, model_type, splits, list(cfg["data"]["sheets"]), device,
                       name=name, overrides=overrides)


def select_best(cfg: dict) -> dict:
    """Pick the CNN with the lowest VALIDATION MSE and copy it to models/best_model.pth."""
    dirs = result_dirs(cfg)
    val_mse = {}
    for name in CNN_MODELS:
        path = dirs["metrics"] / f"{name}_val_metrics.json"
        if path.exists():
            val_mse[name] = load_json(path)["overall"]["mse"]
    if not val_mse:
        raise FileNotFoundError("No trained CNN found. Run `python main.py train` first.")
    best = min(val_mse, key=val_mse.get)
    shutil.copyfile(dirs["models"] / f"{best}.pth", dirs["models"] / "best_model.pth")
    selection = {"selected_model": best, "validation_mse": val_mse,
                 "criterion": "lowest validation MSE (test set not used)"}
    save_json(selection, dirs["experiments"] / "selected_model.json")
    print(f"Selected model: {best} (validation MSE {val_mse[best]:.5f}) -> models/best_model.pth")
    return selection


def compare(cfg: dict) -> pd.DataFrame:
    """Build the experiment comparison table from saved metric files."""
    dirs = result_dirs(cfg)
    rows, per_model, long_rows = [], {}, []
    for key, (display, features) in MODEL_INFO.items():
        test_path = dirs["metrics"] / f"{key}_test_metrics.json"
        if not test_path.exists():
            continue
        test = load_json(test_path)
        val_path = dirs["metrics"] / f"{key}_val_metrics.json"
        val_mse = load_json(val_path)["overall"]["mse"] if val_path.exists() else None
        o = test["overall"]
        rows.append({"Model": display, "Input features": features, "Val MSE": val_mse,
                     "Test MAE": o["mae"], "Test RMSE": o["rmse"], "Test R2": o["r2"],
                     "Test Pearson": o["pearson"], "Test Spearman": o["spearman"]})
        per_model[display] = test
        for cell, m in test["per_cell_line"].items():
            long_rows.append({"model": display, "cell_line": cell, **m})
    if not rows:
        raise FileNotFoundError("No test metrics found. Run baselines / evaluate first.")

    table = pd.DataFrame(rows)
    table.to_csv(dirs["experiments"] / "model_comparison.csv", index=False)
    pd.DataFrame(long_rows).to_csv(dirs["experiments"] / "per_cell_line_comparison.csv", index=False)

    def fmt(v):
        return "n/a" if v is None or pd.isna(v) else f"{v:.4f}"
    lines = ["| Model | Input features | Val MSE | Test MAE | Test RMSE | Test R² | Test Pearson | Test Spearman |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['Model']} | {r['Input features']} | {fmt(r['Val MSE'])} | {fmt(r['Test MAE'])} | "
                     f"{fmt(r['Test RMSE'])} | {fmt(r['Test R2'])} | {fmt(r['Test Pearson'])} | {fmt(r['Test Spearman'])} |")
    (dirs["experiments"] / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    viz.plot_model_comparison(per_model, dirs["plots"] / "model_comparison_per_cell_line.png")
    print("\n".join(lines))
    return table


def sweep(cfg: dict, model_type: str, device) -> pd.DataFrame:
    """Small validation-only grid over dropout / weight decay / batch norm (no test data used)."""
    from .train import train_model  # imported lazily: needs PyTorch

    dirs = result_dirs(cfg)
    _, splits, _ = get_splits(cfg)
    cell_lines = list(cfg["data"]["sheets"])
    grid = cfg["sweep"]
    rows = []
    for dropout, wd, bn in itertools.product(grid["dropout"], grid["weight_decay"], grid["batch_norm"]):
        overrides = {"dropout": dropout, "weight_decay": wd, "batch_norm": bn}
        out = train_model(cfg, model_type, splits, cell_lines, device, overrides=overrides,
                          save_artifacts=False, verbose=False)
        rows.append({"model": model_type, **overrides, "best_val_mse": out["best_val_loss"],
                     "best_epoch": out["best_epoch"], "epochs_run": out["epochs_run"]})
        print(f"dropout={dropout} weight_decay={wd} batch_norm={bn} -> best val MSE {out['best_val_loss']:.5f}")
    table = pd.DataFrame(rows).sort_values("best_val_mse").reset_index(drop=True)
    table.to_csv(dirs["experiments"] / f"sweep_{model_type}_validation.csv", index=False)
    print("\nBest configuration on validation:\n", table.head(1).to_string(index=False))
    return table


def run_all(cfg: dict, device, overrides: dict | None = None) -> pd.DataFrame:
    """Full pipeline: prepare -> baselines -> train both CNNs -> select -> test -> compare."""
    prepare(cfg)
    run_baseline_experiments(cfg)
    for model_type in CNN_MODELS:
        train_cnn(cfg, model_type, device, overrides)
    select_best(cfg)  # chosen on validation data only
    dirs = result_dirs(cfg)
    for model_type in CNN_MODELS:
        evaluate_checkpoint(cfg, dirs["models"] / f"{model_type}.pth", device, "test", dirs)
    return compare(cfg)

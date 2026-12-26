"""Evaluate trained checkpoints (and baselines) on the held-out TEST set, once.
Usage: python -m scripts.evaluate --runs mlp cnn cnn_bilstm"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from scripts.baselines import baseline_models, features
from src.data.dataset import make_loaders
from src.data.preprocessing import TargetScaler, load_splits
from src.evaluation.metrics import regression_metrics
from src.evaluation.plots import plot_actual_vs_pred, plot_model_comparison, plot_residuals
from src.models import get_model
from src.training.trainer import predict
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="checkpoint run names")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, d = cfg["training"], cfg["data"]
    device = get_device()
    splits, meta = load_splits(d["processed_dir"])
    fig = Path(t["figures_dir"])
    rows = {}

    for run in args.runs:
        ck = torch.load(Path(t["checkpoint_dir"]) / f"{run}.pt", map_location=device)
        rcfg = ck["config"]
        set_seed(rcfg["seed"])
        scaler = TargetScaler.from_state(ck["scaler"])
        loaders, extra_dim = make_loaders(splits, meta, t["batch_size"],
                                          rcfg["data"]["use_cell_line"], scaler)
        model = get_model(rcfg["model"]["name"], rcfg["model"].get("params"),
                          rcfg["data"]["seq_len"], ck["extra_dim"]).to(device)
        model.load_state_dict(ck["model_state"])
        y, p = predict(model, loaders["test"], device)
        y, p = scaler.inverse(y), scaler.inverse(p)
        rows[run] = regression_metrics(y, p)
        plot_actual_vs_pred(y, p, fig / f"{run}_test_actual_vs_pred.png", f"{run} (test)")
        plot_residuals(y, p, fig / f"{run}_test_residuals.png", f"{run} (test)")

    if not args.skip_baselines:
        set_seed(cfg["seed"])
        X = {k: features(v, meta["cell_lines"], d["use_cell_line"]) for k, v in splits.items()}
        for name, m in baseline_models(cfg["seed"]).items():
            m.fit(X["train"], splits["train"]["label"].to_numpy())
            rows[f"baseline_{name}"] = regression_metrics(
                splits["test"]["label"].to_numpy(), m.predict(X["test"]))

    df = pd.DataFrame(rows).T
    out = Path(t["metrics_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "test_metrics.csv")
    (out / "test_metrics.md").write_text(df.round(4).to_markdown())
    plot_model_comparison(df, fig / "model_comparison_test.png")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()

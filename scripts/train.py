"""Train one model. Usage: python -m scripts.train --config configs/cnn.yaml [--seed 1]"""
import argparse
import json
from pathlib import Path

from src.data.dataset import make_loaders
from src.data.preprocessing import TargetScaler, load_splits
from src.evaluation.metrics import regression_metrics
from src.evaluation.plots import plot_actual_vs_pred, plot_loss_curves, plot_residuals
from src.models import count_parameters, get_model
from src.training.trainer import fit, predict
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


def run(cfg: dict, run_name: str | None = None, verbose: bool = True) -> dict:
    d, t = cfg["data"], cfg["training"]
    run_name = run_name or cfg["run_name"]
    set_seed(cfg["seed"])
    device = get_device()

    splits, meta = load_splits(d["processed_dir"])
    scaler = TargetScaler(d["target_transform"]).fit(splits["train"]["label"])
    loaders, extra_dim = make_loaders(splits, meta, t["batch_size"], d["use_cell_line"],
                                      scaler, t["num_workers"], cfg["seed"])
    model = get_model(cfg["model"]["name"], cfg["model"].get("params"), d["seq_len"], extra_dim)
    if verbose:
        print(f"{run_name}: {count_parameters(model):,} parameters on {device}")

    extra_state = {"config": cfg, "scaler": scaler.state(), "extra_dim": extra_dim,
                   "cell_lines": meta["cell_lines"]}
    hist = fit(model, loaders["train"], loaders["val"], t, device, run_name,
               t["checkpoint_dir"], t["metrics_dir"], extra_state, verbose)

    # Validation metrics only. The test set is evaluated once, in scripts.evaluate.
    y, p = predict(model, loaders["val"], device)
    y, p = scaler.inverse(y), scaler.inverse(p)
    val_metrics = regression_metrics(y, p)
    fig = Path(t["figures_dir"])
    plot_loss_curves(hist, fig / f"{run_name}_loss.png", f"{run_name}: loss")
    plot_actual_vs_pred(y, p, fig / f"{run_name}_val_actual_vs_pred.png", f"{run_name} (validation)")
    plot_residuals(y, p, fig / f"{run_name}_val_residuals.png", f"{run_name} (validation)")
    out = {"run": run_name, "best_epoch": hist["best_epoch"], "val": val_metrics}
    with open(Path(t["metrics_dir"]) / f"{run_name}_val_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    if verbose:
        print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    name = cfg["run_name"]
    if args.seed is not None:
        cfg["seed"] = args.seed
        name = f"{name}_seed{args.seed}"
    run(cfg, name)


if __name__ == "__main__":
    main()

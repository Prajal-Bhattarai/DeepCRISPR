"""Position-wise importance for a trained model on the test set.
Usage: python -m scripts.explain --run cnn [--n 2000]"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import CRISPRDataset
from src.data.preprocessing import TargetScaler, load_splits
from src.evaluation.explain import perturbation_importance, saliency
from src.evaluation.plots import plot_heatmap, plot_importance
from src.models import get_model
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=2000, help="test sequences to use")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, d = cfg["training"], cfg["data"]
    device = get_device()
    ck = torch.load(Path(t["checkpoint_dir"]) / f"{args.run}.pt", map_location=device)
    rcfg = ck["config"]
    set_seed(rcfg["seed"])
    splits, meta = load_splits(d["processed_dir"])
    test = splits["test"].sample(n=min(args.n, len(splits["test"])), random_state=rcfg["seed"])
    ds = CRISPRDataset(test, meta["cell_lines"], TargetScaler.from_state(ck["scaler"]),
                       rcfg["data"]["use_cell_line"])
    model = get_model(rcfg["model"]["name"], rcfg["model"].get("params"),
                      rcfg["data"]["seq_len"], ck["extra_dim"]).to(device)
    model.load_state_dict(ck["model_state"])

    fig, run = Path(t["figures_dir"]), args.run
    pert = perturbation_importance(model, ds.x, ds.extra, device)
    sal = saliency(model, ds.x, ds.extra, device)
    plot_importance(pert["mean_abs_effect"], fig / f"{run}_perturbation_position.png",
                    f"{run}: mean |change in prediction| per position", ylabel="mean |delta|")
    plot_heatmap(pert["to_base_effect"], fig / f"{run}_perturbation_to_base.png",
                 f"{run}: mean change in prediction when position is mutated TO base")
    plot_importance(sal["per_position"], fig / f"{run}_saliency_position.png",
                    f"{run}: gradient x input saliency per position", ylabel="mean |grad*input|")
    np.savez(Path(t["metrics_dir"]) / f"{run}_importance.npz",
             perturbation_abs=pert["mean_abs_effect"], perturbation_to_base=pert["to_base_effect"],
             saliency_position=sal["per_position"], saliency_per_base=sal["per_base"])
    print(f"Saved explainability figures for {run} to {fig}")
    print("These show what the model is sensitive to, not proven biological mechanism.")


if __name__ == "__main__":
    main()

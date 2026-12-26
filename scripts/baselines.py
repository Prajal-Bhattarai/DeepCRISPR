"""Non-deep baselines on identical splits. Usage: python -m scripts.baselines --config configs/base.yaml
Reports validation metrics only; test metrics come from scripts.evaluate."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from src.data.dataset import cell_line_matrix
from src.data.encoding import encode_batch
from src.data.preprocessing import load_splits
from src.evaluation.metrics import regression_metrics
from src.utils.config import load_config
from src.utils.seed import set_seed


def features(df, cell_lines, use_cell_line):
    x = encode_batch(df["sequence"].tolist()).reshape(len(df), -1)
    return np.hstack([x, cell_line_matrix(df, cell_lines)]) if use_cell_line else x


def baseline_models(seed):
    return {
        "mean": DummyRegressor(strategy="mean"),
        "median": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=seed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    set_seed(cfg["seed"])
    splits, meta = load_splits(d["processed_dir"])
    X = {k: features(v, meta["cell_lines"], d["use_cell_line"]) for k, v in splits.items()}
    y = {k: v["label"].to_numpy() for k, v in splits.items()}

    results = {}
    for name, m in baseline_models(cfg["seed"]).items():
        m.fit(X["train"], y["train"])
        results[name] = {"val": regression_metrics(y["val"], m.predict(X["val"]))}
        print(name, json.dumps(results[name]["val"], indent=2))
    out = Path(cfg["training"]["metrics_dir"]) / "baselines_val_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

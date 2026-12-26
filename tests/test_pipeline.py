"""End-to-end smoke test on synthetic data: raw Excel -> splits -> train -> predict."""
import numpy as np
import pandas as pd

from scripts.train import run
from src.data.loader import load_raw
from src.data.preprocessing import clean_dataframe, load_splits, save_splits, split_by_sequence
from src.utils.config import load_config


def test_end_to_end(tmp_path, synth, monkeypatch):
    xlsx = tmp_path / "raw.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        for cl, g in synth.groupby("cell_line"):
            g.rename(columns={"sequence": "sgRNA", "label": "Normalized efficacy"}) \
             .drop(columns="cell_line").to_excel(w, sheet_name=cl, index=False)

    raw = load_raw(xlsx, "sgRNA", "Normalized efficacy")
    assert set(raw["cell_line"]) == {"A", "B"}
    clean, _ = clean_dataframe(raw, 23)
    splits = split_by_sequence(clean, 0.7, 0.15, 0.15, 0)
    save_splits(splits, tmp_path / "proc", {"cell_lines": ["A", "B"], "seq_len": 23})
    loaded, meta = load_splits(tmp_path / "proc")
    assert meta["cell_lines"] == ["A", "B"] and len(loaded["train"]) == len(splits["train"])

    cfg = load_config("configs/cnn.yaml")
    cfg["data"].update(processed_dir=str(tmp_path / "proc"), use_cell_line=True)
    cfg["model"]["params"]["channels"] = 8
    cfg["training"].update(epochs=2, checkpoint_dir=str(tmp_path / "ck"),
                           metrics_dir=str(tmp_path / "m"), figures_dir=str(tmp_path / "f"))
    out = run(cfg, "smoke", verbose=False)
    assert np.isfinite(out["val"]["RMSE"])
    assert (tmp_path / "f" / "smoke_loss.png").exists()

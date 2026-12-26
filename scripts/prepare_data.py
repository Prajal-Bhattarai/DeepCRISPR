"""Load -> validate -> clean -> grouped split -> similarity check -> save.
Usage: python -m scripts.prepare_data --config configs/base.yaml"""
import argparse
import json
from pathlib import Path

from src.data.loader import load_raw
from src.data.preprocessing import clean_dataframe, save_splits, similarity_report, split_by_sequence
from src.data.validation import validate_dataset
from src.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, seed = cfg["data"], cfg["seed"]

    raw = load_raw(d["raw_path"], d["seq_col"], d["label_col"], d.get("cell_line_col"))
    report = validate_dataset(raw, "sequence", "label", expected_len=d["seq_len"])
    print(report)

    clean, log = clean_dataframe(raw, d["seq_len"])
    print("\nCleaning log:", json.dumps(log, indent=2))

    s = d["split"]
    splits = split_by_sequence(clean, s["train"], s["val"], s["test"], seed)
    sizes = {k: {"rows": len(v), "unique_sequences": int(v["sequence"].nunique())}
             for k, v in splits.items()}
    print("\nSplit sizes:", json.dumps(sizes, indent=2))

    train_seqs = set(splits["train"]["sequence"])
    for k in ("val", "test"):
        assert not (train_seqs & set(splits[k]["sequence"])), f"leak: train/{k}"
    assert not (set(splits["val"]["sequence"]) & set(splits["test"]["sequence"])), "leak: val/test"

    sim = {k: similarity_report(splits["train"]["sequence"], splits[k]["sequence"])
           for k in ("val", "test")}
    print("\nNearest-train-neighbour Hamming distance:", json.dumps(sim, indent=2))

    meta = {"cell_lines": sorted(clean["cell_line"].astype(str).unique()),
            "seq_len": d["seq_len"], "seed": seed, "split": s,
            "validation": report.to_dict(), "cleaning": log,
            "sizes": sizes, "similarity": sim}
    save_splits(splits, d["processed_dir"], meta)
    print(f"\nSaved splits to {d['processed_dir']}")


if __name__ == "__main__":
    main()

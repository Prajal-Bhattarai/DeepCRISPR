"""Print a validation report for the raw dataset.
Usage: python -m scripts.validate_data --config configs/base.yaml"""
import argparse

from src.data.loader import load_raw
from src.data.validation import validate_dataset
from src.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    d = load_config(args.config)["data"]
    df = load_raw(d["raw_path"], d["seq_col"], d["label_col"], d.get("cell_line_col"))
    df = df.rename(columns={"sequence": "sequence", "label": "label"})
    print(f"Cell lines: {sorted(df['cell_line'].unique())}")
    print(validate_dataset(df, "sequence", "label", expected_len=d["seq_len"]))


if __name__ == "__main__":
    main()

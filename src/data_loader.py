"""Load the Excel workbook (one sheet per cell line) into a validated DataFrame."""
from __future__ import annotations

import pandas as pd

from .preprocessing import (
    CELL_LINE_COLUMN,
    check_no_leakage,
    normalise_sequences,
    split_by_sequence,
    validate_dataframe,
)
from .utils import resolve_path


def load_dataset(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Read every cell-line sheet, add the 'Cell line' column, validate, return (df, report)."""
    path = resolve_path(cfg["data"]["workbook"])
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md for how to obtain it."
        )
    frames = []
    for sheet in cfg["data"]["sheets"]:
        try:
            frame = pd.read_excel(path, sheet_name=sheet)
        except ValueError as exc:
            raise ValueError(f"Sheet '{sheet}' not found in {path.name}.") from exc
        frame[CELL_LINE_COLUMN] = sheet
        frames.append(frame)
    df = normalise_sequences(pd.concat(frames, ignore_index=True))
    report = validate_dataframe(df, cfg["data"]["sequence_length"])
    return df, report


def get_splits(cfg: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Load the data and create the deterministic, leakage-checked train/val/test split."""
    df, report = load_dataset(cfg)
    splits = split_by_sequence(
        df,
        seed=cfg["seed"],
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
    )
    report["split_sequence_overlaps"] = check_no_leakage(splits)
    report["split_rows"] = {k: int(len(v)) for k, v in splits.items()}
    report["split_unique_sequences"] = {k: int(v["sgRNA"].nunique()) for k, v in splits.items()}
    return df, splits, report

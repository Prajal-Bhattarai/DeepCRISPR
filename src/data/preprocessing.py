"""Cleaning, leakage-safe splitting, similarity analysis, target scaling."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.validation import VALID_BASES, normalize_sequence


def clean_dataframe(df: pd.DataFrame, seq_len: int) -> tuple[pd.DataFrame, dict]:
    """Normalise sequences and drop unusable rows. Returns (clean_df, log)."""
    log = {"rows_in": len(df)}
    df = df.copy()

    before = len(df)
    df = df.dropna(subset=["sequence", "label"])
    log["dropped_missing"] = before - len(df)

    df["sequence"] = df["sequence"].astype(str).map(normalize_sequence)

    before = len(df)
    df = df[df["sequence"].map(lambda s: set(s) <= VALID_BASES)]
    log["dropped_invalid_nucleotides"] = before - len(df)

    before = len(df)
    df = df[df["sequence"].str.len() == seq_len]
    log["dropped_wrong_length"] = before - len(df)

    # Exact duplicates of (sequence, cell_line, label) carry no new information.
    before = len(df)
    df = df.drop_duplicates(subset=["sequence", "cell_line", "label"])
    log["dropped_exact_duplicates"] = before - len(df)

    log["rows_out"] = len(df)
    log["unique_sequences_out"] = int(df["sequence"].nunique())
    return df.reset_index(drop=True), log


def split_by_sequence(df: pd.DataFrame, train: float, val: float, test: float,
                      seed: int) -> dict[str, pd.DataFrame]:
    """Group-aware split: all rows sharing a sequence (e.g. several cell lines)
    land in the same partition, so no sequence is ever in two partitions."""
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.")
    uniq = np.array(sorted(df["sequence"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = int(round(n * train))
    n_val = int(round(n * val))
    parts = {
        "train": set(uniq[:n_train]),
        "val": set(uniq[n_train:n_train + n_val]),
        "test": set(uniq[n_train + n_val:]),
    }
    return {k: df[df["sequence"].isin(v)].reset_index(drop=True) for k, v in parts.items()}


def _to_int_matrix(seqs) -> np.ndarray:
    lut = np.zeros(256, dtype=np.int8)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    return np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])


def similarity_report(train_seqs, query_seqs, thresholds=(0, 1, 2, 3, 4),
                      chunk: int = 256) -> dict:
    """For each query sequence, the minimum Hamming distance to any training
    sequence. Exact-sequence grouping does not stop near-duplicates leaking
    across splits; this quantifies how much of that there is."""
    tr = _to_int_matrix(sorted(set(train_seqs)))
    q = _to_int_matrix(sorted(set(query_seqs)))
    mins = np.empty(len(q), dtype=np.int32)
    for start in range(0, len(q), chunk):
        block = q[start:start + chunk]                               # (c, L)
        d = (block[:, None, :] != tr[None, :, :]).sum(axis=2)       # (c, N)
        mins[start:start + chunk] = d.min(axis=1)
    return {
        "n_query_unique": int(len(q)),
        "min_distance_mean": float(mins.mean()),
        "fraction_with_train_neighbour_within": {
            str(t): float((mins <= t).mean()) for t in thresholds},
    }


class TargetScaler:
    """Optional target standardisation, fit on the training set only."""

    def __init__(self, mode: str = "none"):
        if mode not in {"none", "standardize"}:
            raise ValueError(f"Unknown target_transform '{mode}'")
        self.mode, self.mean, self.std = mode, 0.0, 1.0

    def fit(self, y) -> "TargetScaler":
        if self.mode == "standardize":
            y = np.asarray(y, dtype=np.float64)
            self.mean, self.std = float(y.mean()), float(y.std() or 1.0)
        return self

    def transform(self, y):
        return (np.asarray(y) - self.mean) / self.std

    def inverse(self, y):
        return np.asarray(y) * self.std + self.mean

    def state(self) -> dict:
        return {"mode": self.mode, "mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s: dict) -> "TargetScaler":
        obj = cls(s["mode"])
        obj.mean, obj.std = s["mean"], s["std"]
        return obj


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path, meta: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_splits(in_dir: str | Path) -> tuple[dict[str, pd.DataFrame], dict]:
    in_dir = Path(in_dir)
    splits = {n: pd.read_csv(in_dir / f"{n}.csv") for n in ("train", "val", "test")}
    with open(in_dir / "meta.json") as f:
        meta = json.load(f)
    return splits, meta

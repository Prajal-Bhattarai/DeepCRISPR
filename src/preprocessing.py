"""Validated preprocessing: sequence checks, one-hot encoding and leakage-free splits.

No observation is ever silently dropped: invalid data raises a clear error instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEQUENCE_COLUMN = "sgRNA"
TARGET_COLUMN = "Normalized efficacy"
CELL_LINE_COLUMN = "Cell line"
SEQUENCE_LENGTH = 23

BASES = "ACGT"
BASE_TO_INDEX = {base: i for i, base in enumerate(BASES)}
# Same encoding as the original notebook: A, C, G, T -> one-hot vectors of length 4.
BASE_TO_VECTOR = {
    "A": [1, 0, 0, 0],
    "C": [0, 1, 0, 0],
    "G": [0, 0, 1, 0],
    "T": [0, 0, 0, 1],
}
CELL_LINE_DISPLAY = {"hct116": "HCT116", "hek293t": "HEK293T", "hela": "HeLa", "hl60": "HL60"}


class DataValidationError(ValueError):
    """Raised when the dataset contains missing or invalid values."""


# --------------------------------------------------------------------------- sequences
def is_valid_sequence(sequence: object, length: int = SEQUENCE_LENGTH) -> bool:
    """True if `sequence` is an upper-case string of `length` A/C/G/T characters."""
    return (
        isinstance(sequence, str)
        and len(sequence) == length
        and set(sequence) <= set(BASES)
    )


def validate_sequence(sequence: object, length: int = SEQUENCE_LENGTH) -> str:
    """Normalise (strip, upper-case) and validate one sgRNA sequence.

    Raises ValueError for missing values, wrong length or characters outside A/C/G/T.
    """
    if sequence is None or (isinstance(sequence, float) and np.isnan(sequence)):
        raise ValueError("Sequence is missing.")
    if not isinstance(sequence, str):
        raise ValueError(f"Sequence must be a string, got {type(sequence).__name__}.")
    seq = sequence.strip().upper()
    if len(seq) != length:
        raise ValueError(f"Sequence must be {length} nucleotides long, got {len(seq)}.")
    bad = sorted(set(seq) - set(BASES))
    if bad:
        raise ValueError(f"Sequence contains invalid characters {bad}; only A, C, G, T are allowed.")
    return seq


def one_hot_encode(sequence: str, length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """One-hot encode one sequence into a float32 array of shape (length, 4)."""
    seq = validate_sequence(sequence, length)
    indices = np.fromiter((BASE_TO_INDEX[b] for b in seq), dtype=np.int64, count=len(seq))
    encoded = np.zeros((len(seq), 4), dtype=np.float32)
    encoded[np.arange(len(seq)), indices] = 1.0
    return encoded


def encode_sequences(sequences, length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """One-hot encode many sequences -> float32 array of shape (N, length, 4)."""
    sequences = list(sequences)
    if not sequences:
        return np.zeros((0, length, 4), dtype=np.float32)
    return np.stack([one_hot_encode(s, length) for s in sequences])


# ------------------------------------------------------------------------ cell lines
def normalize_cell_line(name: str, cell_lines: list[str]) -> str:
    """Map user input such as 'HEK293T' to the canonical key 'hek293t'."""
    key = str(name).strip().lower()
    if key not in cell_lines:
        raise ValueError(f"Unknown cell line '{name}'. Valid options: {', '.join(cell_lines)}.")
    return key


def encode_cell_lines(values, cell_lines: list[str]) -> np.ndarray:
    """Map cell-line names to integer indices following the order of `cell_lines`."""
    index = {name: i for i, name in enumerate(cell_lines)}
    out = []
    for value in values:
        key = str(value).strip().lower()
        if key not in index:
            raise ValueError(f"Unknown cell line '{value}'. Valid options: {', '.join(cell_lines)}.")
        out.append(index[key])
    return np.asarray(out, dtype=np.int64)


# ---------------------------------------------------------------------- dataframe
def normalise_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and upper-case the sgRNA column (no rows are removed)."""
    out = df.copy()
    out[SEQUENCE_COLUMN] = out[SEQUENCE_COLUMN].map(
        lambda s: s.strip().upper() if isinstance(s, str) else s
    )
    return out


def validate_dataframe(df: pd.DataFrame, sequence_length: int = SEQUENCE_LENGTH) -> dict:
    """Validate the combined dataset and return a data-quality report.

    Raises DataValidationError on missing columns, missing values, invalid sequences
    or non-finite targets. Rows are never dropped.
    """
    required = [SEQUENCE_COLUMN, TARGET_COLUMN, CELL_LINE_COLUMN]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    na_counts = df[required].isna().sum()
    if na_counts.any():
        raise DataValidationError(f"Missing values found: {na_counts[na_counts > 0].to_dict()}")

    invalid = ~df[SEQUENCE_COLUMN].map(lambda s: is_valid_sequence(s, sequence_length))
    if invalid.any():
        examples = df.loc[invalid, SEQUENCE_COLUMN].head(5).tolist()
        raise DataValidationError(
            f"{int(invalid.sum())} sequences are not {sequence_length}-nt A/C/G/T strings, e.g. {examples}"
        )

    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise DataValidationError(f"'{TARGET_COLUMN}' contains non-numeric or non-finite values.")

    sequences = df[SEQUENCE_COLUMN]
    return {
        "n_rows": int(len(df)),
        "n_unique_sequences": int(sequences.nunique()),
        "rows_per_cell_line": df[CELL_LINE_COLUMN].value_counts().to_dict(),
        "sequence_lengths": sequences.str.len().value_counts().to_dict(),
        "nucleotide_alphabet": sorted(set("".join(sequences.unique()))),
        "terminal_dinucleotides": sequences.str[-2:].value_counts().to_dict(),
        "missing_values": {c: int(v) for c, v in df[required].isna().sum().items()},
        "duplicate_sequence_within_cell_line": int(df.duplicated([SEQUENCE_COLUMN, CELL_LINE_COLUMN]).sum()),
        "cell_lines_per_sequence": sequences.to_frame()
        .assign(cl=df[CELL_LINE_COLUMN])
        .groupby(SEQUENCE_COLUMN)["cl"].nunique().value_counts().sort_index().to_dict(),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_by_cell_line": df.groupby(CELL_LINE_COLUMN)[TARGET_COLUMN]
        .agg(["count", "mean", "std", "min", "median", "max"]).to_dict("index"),
    }


# ---------------------------------------------------------------------------- splits
def split_by_sequence(
    df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Split on UNIQUE sgRNA sequences so one sequence never spans two partitions.

    Reproduces the notebook procedure: unique sequences (order of appearance) are
    permuted with a NumPy RandomState(seed), then cut 70/15/15. All rows (all cell
    lines) of a sequence follow that sequence into the same partition.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to less than 1.")
    unique = df[SEQUENCE_COLUMN].drop_duplicates().to_numpy(dtype=object)
    shuffled = np.random.RandomState(seed).permutation(unique)

    n_total = len(shuffled)
    n_train = int(train_frac * n_total)
    n_val = int(val_frac * n_total)
    groups = {
        "train": set(shuffled[:n_train]),
        "val": set(shuffled[n_train : n_train + n_val]),
        "test": set(shuffled[n_train + n_val :]),
    }
    return {
        name: df[df[SEQUENCE_COLUMN].isin(seqs)].copy().reset_index(drop=True)
        for name, seqs in groups.items()
    }


def check_no_leakage(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Verify that no sequence appears in two partitions; raise if one does."""
    seqs = {name: set(d[SEQUENCE_COLUMN]) for name, d in splits.items()}
    overlaps = {
        "train_val": len(seqs["train"] & seqs["val"]),
        "train_test": len(seqs["train"] & seqs["test"]),
        "val_test": len(seqs["val"] & seqs["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Data leakage detected between partitions: {overlaps}")
    return overlaps


def split_assignment_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Table of (sgRNA, split) for every unique sequence, for transparency."""
    rows = [(s, name) for name, d in splits.items() for s in d[SEQUENCE_COLUMN].unique()]
    return pd.DataFrame(rows, columns=[SEQUENCE_COLUMN, "split"])

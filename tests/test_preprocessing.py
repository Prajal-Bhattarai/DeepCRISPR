import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    DataValidationError,
    check_no_leakage,
    encode_cell_lines,
    encode_sequences,
    normalize_cell_line,
    normalise_sequences,
    one_hot_encode,
    split_by_sequence,
    validate_dataframe,
    validate_sequence,
)
from tests.synthetic import CELLS, make_synthetic_df

GOOD = "CTTGCTCGCGCAGGACGAGGCGG"


def test_validate_sequence_normalises_and_accepts_valid():
    assert validate_sequence(GOOD) == GOOD
    assert validate_sequence("  " + GOOD.lower() + " ") == GOOD


def test_validate_sequence_rejects_bad_input():
    for bad in ["ACGT", GOOD + "A", "N" + GOOD[1:], "U" * 23, "", None, float("nan"), 123]:
        with pytest.raises(ValueError):
            validate_sequence(bad)


def test_one_hot_encode_matches_notebook_encoding():
    enc = one_hot_encode("ACGT" + "A" * 19)
    assert enc.shape == (23, 4)
    assert enc.dtype == np.float32
    assert enc[:4].tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert (enc.sum(axis=1) == 1).all()


def test_encode_sequences_batch_shape():
    assert encode_sequences([GOOD, GOOD]).shape == (2, 23, 4)
    assert encode_sequences([]).shape == (0, 23, 4)


def test_cell_line_encoding_and_normalisation():
    assert encode_cell_lines(["hela", "HCT116"], CELLS).tolist() == [2, 0]
    assert normalize_cell_line("HEK293T", CELLS) == "hek293t"
    with pytest.raises(ValueError):
        normalize_cell_line("jurkat", CELLS)
    with pytest.raises(ValueError):
        encode_cell_lines(["nope"], CELLS)


def test_split_is_leak_free_complete_and_deterministic():
    df = make_synthetic_df(400, seed=1)
    a = split_by_sequence(df, seed=42)
    b = split_by_sequence(df, seed=42)
    c = split_by_sequence(df, seed=7)
    assert check_no_leakage(a) == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert sum(len(v) for v in a.values()) == len(df)  # no rows lost
    assert a["train"]["sgRNA"].tolist() == b["train"]["sgRNA"].tolist()
    assert set(a["train"]["sgRNA"]) != set(c["train"]["sgRNA"])
    n_unique = df["sgRNA"].nunique()
    assert a["train"]["sgRNA"].nunique() == int(0.70 * n_unique)
    assert a["val"]["sgRNA"].nunique() == int(0.15 * n_unique)


def test_split_keeps_all_cell_lines_of_a_sequence_together():
    df = make_synthetic_df(300, seed=2)
    splits = split_by_sequence(df)
    for name, part in splits.items():
        others = pd.concat([v for k, v in splits.items() if k != name])
        assert not set(part["sgRNA"]) & set(others["sgRNA"])


def test_leakage_check_raises_when_overlap_exists():
    df = make_synthetic_df(50)
    with pytest.raises(RuntimeError):
        check_no_leakage({"train": df, "val": df, "test": df})


def test_validate_dataframe_report_and_errors():
    df = make_synthetic_df(60)
    report = validate_dataframe(df)
    assert report["n_rows"] == len(df)
    assert report["nucleotide_alphabet"] == ["A", "C", "G", "T"]

    bad_seq = df.copy()
    bad_seq.loc[0, "sgRNA"] = "ACGT"
    with pytest.raises(DataValidationError):
        validate_dataframe(bad_seq)

    missing = df.copy()
    missing.loc[0, "Normalized efficacy"] = np.nan
    with pytest.raises(DataValidationError):
        validate_dataframe(missing)

    with pytest.raises(DataValidationError):
        validate_dataframe(df.drop(columns=["Cell line"]))


def test_normalise_sequences_does_not_drop_rows():
    df = make_synthetic_df(20)
    messy = df.copy()
    messy["sgRNA"] = messy["sgRNA"].str.lower() + " "
    fixed = normalise_sequences(messy)
    assert len(fixed) == len(df)
    assert fixed["sgRNA"].tolist() == df["sgRNA"].tolist()

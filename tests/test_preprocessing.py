import numpy as np
import pandas as pd

from src.data.preprocessing import (TargetScaler, clean_dataframe, similarity_report,
                                    split_by_sequence)


def test_clean_dataframe_drops_bad_rows():
    df = pd.DataFrame({
        "sequence": ["acgt" * 5 + "agg", "ACGN" + "A" * 19, "ACGT", None, "ACGT" * 5 + "AGG"],
        "label": [0.1, 0.2, 0.3, 0.4, 0.1],
        "cell_line": ["A"] * 5})
    out, log = clean_dataframe(df, 23)
    assert len(out) == 1
    assert log["dropped_invalid_nucleotides"] == 1 and log["dropped_wrong_length"] == 1


def test_split_has_no_sequence_overlap(synth):
    parts = split_by_sequence(synth, 0.7, 0.15, 0.15, seed=1)
    s = {k: set(v["sequence"]) for k, v in parts.items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    assert sum(len(v) for v in parts.values()) == len(synth)   # nothing lost


def test_split_keeps_all_cell_lines_of_a_sequence_together(synth):
    parts = split_by_sequence(synth, 0.7, 0.15, 0.15, seed=1)
    for v in parts.values():
        assert (v.groupby("sequence")["cell_line"].nunique() == 2).all()


def test_split_is_deterministic(synth):
    a = split_by_sequence(synth, 0.7, 0.15, 0.15, seed=3)
    b = split_by_sequence(synth, 0.7, 0.15, 0.15, seed=3)
    assert a["test"]["sequence"].tolist() == b["test"]["sequence"].tolist()


def test_similarity_report_known_distances():
    train = ["AAAA", "CCCC"]
    rep = similarity_report(train, ["AAAA", "AAAT", "GGGG"], thresholds=(0, 1, 3, 4))
    f = rep["fraction_with_train_neighbour_within"]
    assert abs(f["0"] - 1 / 3) < 1e-9 and abs(f["1"] - 2 / 3) < 1e-9 and abs(f["3"] - 2 / 3) < 1e-9 and f["4"] == 1.0


def test_target_scaler_roundtrip_and_none():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    s = TargetScaler("standardize").fit(y)
    assert np.allclose(s.inverse(s.transform(y)), y)
    assert abs(s.transform(y).mean()) < 1e-9
    assert np.array_equal(TargetScaler("none").fit(y).transform(y), y)
    assert np.allclose(TargetScaler.from_state(s.state()).transform(y), s.transform(y))

import pandas as pd

from src.data.validation import normalize_sequence, validate_dataset


def test_normalize_sequence():
    assert normalize_sequence(" acgu ") == "ACGT"


def test_clean_data_has_no_issues():
    df = pd.DataFrame({"seq": ["ACGT" * 5 + "AGG", "TTTT" * 5 + "TGG"], "y": [0.1, 0.9]})
    r = validate_dataset(df, "seq", "y", expected_len=23)
    assert r.issues == [] and r.n_unique_seqs == 2


def test_detects_invalid_missing_duplicates():
    df = pd.DataFrame({"seq": ["ACGN", "ACGT", "ACGT", None], "y": [0.1, 0.5, 0.5, 0.2]})
    r = validate_dataset(df, "seq", "y")
    assert r.n_invalid_chars == 1 and r.n_missing_seq == 1 and r.n_duplicate_rows == 1


def test_detects_conflicting_labels_and_wrong_length():
    df = pd.DataFrame({"seq": ["ACGT", "ACGT"], "y": [0.1, 0.9]})
    r = validate_dataset(df, "seq", "y", expected_len=23)
    assert r.n_seqs_with_conflicting_labels == 1
    assert any("lengths" in i for i in r.issues)

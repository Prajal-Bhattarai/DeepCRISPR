import numpy as np
import pytest

from src.baselines import CellLineMeanBaseline, MeanBaseline, kmer_features
from src.evaluate import compute_metrics, per_cell_line_metrics


def test_perfect_prediction_metrics():
    y = np.array([0.1, 0.4, 0.2, 0.9])
    m = compute_metrics(y, y)
    assert m["mae"] == 0 and m["mse"] == 0 and m["rmse"] == 0
    assert m["r2"] == pytest.approx(1.0)
    assert m["pearson"] == pytest.approx(1.0)
    assert m["spearman"] == pytest.approx(1.0)


def test_known_values():
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    y_pred = np.array([0.0, 1.0, 2.0, 5.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(0.5)
    assert m["mse"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(1.0)


def test_mean_prediction_has_zero_r2_and_undefined_correlation():
    y = np.array([0.1, 0.4, 0.2, 0.9])
    m = compute_metrics(y, np.full_like(y, y.mean()))
    assert m["r2"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(m["pearson"]) and np.isnan(m["spearman"])


def test_metrics_reject_bad_shapes():
    with pytest.raises(ValueError):
        compute_metrics([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_per_cell_line_metrics_split_correctly():
    y = np.array([0.1, 0.2, 0.3, 0.4])
    out = per_cell_line_metrics(y, y, ["a", "a", "b", "b"])
    assert set(out) == {"a", "b"} and out["a"]["n"] == 2


def test_kmer_features_shape_and_normalisation():
    feats = kmer_features(["A" * 23, "ACGT" * 5 + "ACG"], kmer_sizes=(1, 2, 3))
    assert feats.shape == (2, 4 + 16 + 64)
    assert feats[0, 0] == pytest.approx(1.0)       # all 'A' -> frequency 1 for 1-mer 'A'
    assert np.allclose(feats[:, :4].sum(axis=1), [1.0, 1.0])
    with pytest.raises(ValueError):
        kmer_features(["ACGT"])


def test_mean_baselines():
    mean = MeanBaseline().fit([0.0, 1.0])
    assert mean.predict(3).tolist() == [0.5, 0.5, 0.5]
    cell = CellLineMeanBaseline().fit(["a", "a", "b"], [0.0, 1.0, 4.0])
    assert cell.predict(["a", "b", "unseen"]).tolist() == [0.5, 4.0, 5.0 / 3]

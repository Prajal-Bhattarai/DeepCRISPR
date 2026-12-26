import numpy as np

from src.evaluation.metrics import regression_metrics


def test_perfect_prediction():
    y = np.array([0.1, 0.4, 0.7, 0.9])
    m = regression_metrics(y, y)
    assert m["MSE"] == 0 and m["R2"] == 1 and abs(m["Pearson"] - 1) < 1e-12 and abs(m["Spearman"] - 1) < 1e-12


def test_known_values():
    y, p = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 4.0])
    m = regression_metrics(y, p)
    assert abs(m["MSE"] - 2 / 3) < 1e-12 and abs(m["MAE"] - 2 / 3) < 1e-12
    assert abs(m["RMSE"] - np.sqrt(2 / 3)) < 1e-12


def test_constant_prediction_gives_nan_correlation():
    m = regression_metrics([1, 2, 3], [5, 5, 5])
    assert np.isnan(m["Pearson"]) and np.isnan(m["Spearman"])

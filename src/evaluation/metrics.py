import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_true, y_pred))
    constant = np.ptp(y_pred) < 1e-12 or np.ptp(y_true) < 1e-12
    return {
        "MSE": mse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "Pearson": float("nan") if constant else float(pearsonr(y_true, y_pred)[0]),
        "Spearman": float("nan") if constant else float(spearmanr(y_true, y_pred)[0]),
    }

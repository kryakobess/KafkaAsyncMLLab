import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
    max_error,
    median_absolute_error
)

def get_metrics_for_regressor(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    mape = mean_absolute_percentage_error(y_true, y_pred)
    max_err = max_error(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)

    errors = y_true - y_pred

    metrics = {
        "metrics": {
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "r2": float(r2),
            "mape_percent": float(mape),
            "max_error": float(max_err),
            "median_absolute_error": float(medae),

            "errors_mean": float(np.mean(errors)),
            "errors_std": float(np.std(errors)),
        },

        "error_quantiles": {
            "q10": float(np.percentile(np.abs(errors), 10)),
            "q25": float(np.percentile(np.abs(errors), 25)),
            "q50": float(np.percentile(np.abs(errors), 50)),
            "q75": float(np.percentile(np.abs(errors), 75)),
            "q90": float(np.percentile(np.abs(errors), 90)),
            "q95": float(np.percentile(np.abs(errors), 95)),
            "q99": float(np.percentile(np.abs(errors), 99)),
        },

        "data_info": {
            "n_samples": len(y_true),
            "y_mean": float(np.mean(y_true)),
            "y_std": float(np.std(y_true)),
            "y_min": float(np.min(y_true)),
            "y_max": float(np.max(y_true)),
        }
    }

    return metrics
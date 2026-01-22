# Layer1_LSTM/metrics.py

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

def compute_basic_metrics(y_true, y_pred):
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    safe_true = np.where(y_true == 0, 1e-8, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / safe_true)) * 100
    return rmse, mae, r2, mape

def approximate_accuracy(y_true, y_pred):
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mean_actual = np.mean(y_true) if np.mean(y_true) != 0 else 1e-8
    acc = 100 * (1 - rmse / mean_actual)
    acc = max(0, min(acc, 100))
    return acc

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def evaluate_regression(y_true, y_pred):
    return {
        'rmse': rmse(y_true, y_pred),
        'mse': ((y_true - y_pred) ** 2).mean(),
        'r2': r2_score(y_true, y_pred)
    }
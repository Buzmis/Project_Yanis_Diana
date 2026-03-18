import numpy as np
from sklearn.metrics import mean_absolute_error

def smape(y_true, y_pred):
    return np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred))
    )

def mae (y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

"""The Random Forest model and the standard metrics, shared by every experiment."""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

from .config import SEED

DEFAULT_PARAMS = dict(n_estimators=100, max_features=0.33, min_samples_leaf=1)


def build_model(params=None):
    """Median imputation (for the few rows featurization failed on) + Random Forest."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    rf = RandomForestRegressor(**p, n_jobs=-1, random_state=SEED)
    return make_pipeline(SimpleImputer(strategy="median"), rf)


def load_params(path):
    if path is None:
        return None
    with open(path) as f:
        return json.load(f)["best_params"]


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return {"n": 0, "MAE": None, "RMSE": None, "R2": None}
    return {
        "n": int(len(y_true)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
    }

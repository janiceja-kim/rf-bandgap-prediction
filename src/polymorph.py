"""Polymorph-specific evaluation (answers the interim feedback on how polymorph
results are evaluated).

Definitions
  polymorph entry      its reduced formula appears more than once in the full dataset
  single entry         its formula appears exactly once

Metrics, all computed on the TEST set
  1. subset MAE        MAE on polymorph entries vs single-structure entries.
                       For the random split we also split polymorphs into
                       "formula seen in training" vs "formula unseen".
  2. ranking accuracy  for every pair of test entries with the same formula whose
                       true gaps differ by more than min_diff eV, did the model put
                       them in the right order? Ties count 0.5. A composition-only
                       model always ties, so it scores exactly 0.5.
  3. spread            for formulas with 2+ test entries: mean std of the true gaps
                       vs mean std of the predicted gaps. Composition-only predicts 0.
"""
import numpy as np
import pandas as pd

from .models import metrics


def subset_metrics(preds, train_formulas=None):
    out = {
        "single": metrics(*_yt_yp(preds[~preds["is_polymorph"]])),
        "polymorph": metrics(*_yt_yp(preds[preds["is_polymorph"]])),
        "metal": metrics(*_yt_yp(preds[preds["is_metal"]])),
        "nonmetal": metrics(*_yt_yp(preds[~preds["is_metal"]])),
    }
    if train_formulas is not None:
        poly = preds[preds["is_polymorph"]]
        seen = poly["formula"].isin(train_formulas)
        out["polymorph_formula_seen_in_train"] = metrics(*_yt_yp(poly[seen]))
        out["polymorph_formula_unseen"] = metrics(*_yt_yp(poly[~seen]))
    return out


def ranking_accuracy(preds, min_diff=0.1):
    scores = []
    for _, g in preds.groupby("formula"):
        if len(g) < 2:
            continue
        yt, yp = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        i, j = np.triu_indices(len(g), k=1)
        keep = np.abs(yt[i] - yt[j]) > min_diff
        if not keep.any():
            continue
        true_sign = np.sign(yt[i] - yt[j])[keep]
        pred_sign = np.sign(yp[i] - yp[j])[keep]
        s = np.where(pred_sign == 0, 0.5, (true_sign == pred_sign).astype(float))
        scores.append(s)
    if not scores:
        return {"ranking_accuracy": None, "n_pairs": 0, "n_formulas": 0}
    allscores = np.concatenate(scores)
    return {"ranking_accuracy": float(allscores.mean()),
            "n_pairs": int(len(allscores)), "n_formulas": len(scores)}


def spread(preds):
    g = preds.groupby("formula").agg(true_std=("y_true", "std"),
                                     pred_std=("y_pred", "std"), n=("y_true", "size"))
    g = g[g["n"] >= 2]
    if g.empty:
        return {"true_spread": None, "pred_spread": None, "n_formulas": 0}
    return {"true_spread": float(g["true_std"].mean()),
            "pred_spread": float(g["pred_std"].mean()), "n_formulas": int(len(g))}


def evaluate(preds, train_formulas=None, min_diff=0.1):
    """preds needs columns: formula, y_true, y_pred, is_polymorph, is_metal."""
    return {"subsets": subset_metrics(preds, train_formulas),
            "ranking": ranking_accuracy(preds, min_diff),
            "spread": spread(preds)}


def _yt_yp(df):
    return df["y_true"].to_numpy(), df["y_pred"].to_numpy()

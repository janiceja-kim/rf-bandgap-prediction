"""Shared evaluation helpers for the next-step experiments.

Only code needed by several scripts lives here, following the course labs.
Run the experiment scripts from the repository root; they import this file.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


# Shared Evaluation Helpers START

# 1. Paired bootstrap for the MAE difference between two models
def paired_bootstrap(y_true, pred_a, pred_b, n_boot=2000, seed=0):
    """Return the MAE gain of model B over model A and its 95% interval.

    A positive gain means model B has the lower MAE on the same test rows.
    """
    y_true = np.asarray(y_true, dtype=float)
    diff = (np.abs(y_true - np.asarray(pred_a, dtype=float))
            - np.abs(y_true - np.asarray(pred_b, dtype=float)))
    # Assumption: test rows are independent. Same-formula rows are
    # correlated, so this interval is somewhat too narrow; the grouped
    # folds give the more conservative check.
    rng = np.random.default_rng(seed)
    boot = np.array([
        diff[rng.integers(0, len(diff), len(diff))].mean()
        for _ in range(n_boot)
    ])
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"gain": float(diff.mean()), "ci_low": float(low),
            "ci_high": float(high)}


# 2. Same-formula MAE, pairwise ranking, and within-formula spread
def same_formula_metrics(test_table):
    """Return the same-formula metrics used in structural_extension.py.

    test_table needs columns: formula, is_polymorph, seen_in_train,
    y_true, and y_pred. The logic matches structural_extension.py section 4.
    """
    poly = test_table[test_table["is_polymorph"]]
    single = test_table[~test_table["is_polymorph"]]
    seen_poly = poly[poly["seen_in_train"]]
    unseen_poly = poly[~poly["seen_in_train"]]

    # Eligible pairs share a formula and differ by more than 0.1 eV.
    pair_scores = []
    rank_formulas = 0
    for _, group in test_table.groupby("formula"):
        if len(group) < 2:
            continue
        true_gap = group["y_true"].to_numpy()
        pred_gap = group["y_pred"].to_numpy()
        i, j = np.triu_indices(len(group), k=1)
        eligible = np.abs(true_gap[i] - true_gap[j]) > 0.1
        if not eligible.any():
            continue
        rank_formulas += 1
        true_sign = np.sign(true_gap[i] - true_gap[j])[eligible]
        pred_sign = np.sign(pred_gap[i] - pred_gap[j])[eligible]
        # A predicted tie receives half credit.
        pair_scores.extend(np.where(
            pred_sign == 0, 0.5, true_sign == pred_sign,
        ))

    def subset_mae(table):
        if not len(table):
            return np.nan
        return mean_absolute_error(table["y_true"], table["y_pred"])

    # Spread uses only formulas with 2+ test entries.
    spread = test_table.groupby("formula").filter(
        lambda group: len(group) > 1
    ).groupby("formula")
    return {
        "n_repeated_test": len(poly),
        "MAE_repeated": subset_mae(poly),
        "MAE_single": subset_mae(single),
        "n_seen_repeated": len(seen_poly),
        "MAE_seen_repeated": subset_mae(seen_poly),
        "n_unseen_repeated": len(unseen_poly),
        "MAE_unseen_repeated": subset_mae(unseen_poly),
        "pair_ranking_accuracy": (
            float(np.mean(pair_scores)) if pair_scores else np.nan
        ),
        "n_eligible_pairs": len(pair_scores),
        "n_pair_formulas": rank_formulas,
        "true_spread": float(spread["y_true"].std().mean()),
        "predicted_spread": float(spread["y_pred"].std().mean()),
        "n_spread_formulas": spread.ngroups,
    }


# 3. Headroom: share of same-formula differences a model resolves
def within_formula_headroom(formula, y_true, pred_base, pred_new):
    """Return the oracle headroom and the share a new model achieves.

    Uses test rows whose formula has 2+ test entries, as in
    extension_diagnostics.py section 3. pred_base is the reference model
    (composition only); pred_new is the model being evaluated.
    """
    table = pd.DataFrame({
        "formula": np.asarray(formula), "y_true": np.asarray(y_true),
        "base": np.asarray(pred_base), "new": np.asarray(pred_new),
    })
    table = table[table.groupby("formula")["formula"].transform("size") > 1]
    if not len(table):
        return {"n_headroom_rows": 0, "max_within_gain": np.nan,
                "within_gain": np.nan, "fraction_achieved": np.nan}
    group = table.groupby("formula")
    # Assumption: the oracle adds the true deviation from the formula's mean
    # test gap to the reference prediction; the new model's within-formula
    # part adds its own deviation from its formula mean. Both keep the
    # reference model's formula-level prediction.
    true_dev = table["y_true"] - group["y_true"].transform("mean")
    new_dev = table["new"] - group["new"].transform("mean")
    oracle = np.clip(table["base"] + true_dev, 0, None)  # gaps are >= 0
    within = np.clip(table["base"] + new_dev, 0, None)

    mae_base = mean_absolute_error(table["y_true"], table["base"])
    mae_oracle = mean_absolute_error(table["y_true"], oracle)
    mae_within = mean_absolute_error(table["y_true"], within)
    max_gain = mae_base - mae_oracle
    return {
        "n_headroom_rows": len(table),
        "max_within_gain": max_gain,
        "within_gain": mae_base - mae_within,
        "fraction_achieved": (
            (mae_base - mae_within) / max_gain if max_gain > 0 else np.nan
        ),
    }

# Shared Evaluation Helpers END

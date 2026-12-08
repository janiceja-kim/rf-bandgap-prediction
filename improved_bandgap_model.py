"""Improved band-gap model: chemistry features, two stages, nested tuning.

Run replicate_benchmark.py, structural_extension.py, and grouped_folds.py
first, from the repository root, with the same RF_BANDGAP_SMALL_RUN setting.
This script adds band-gap-related chemistry features, fits a two-stage
XGBoost model (zero vs. nonzero gap, then the gap), selects features by
permutation importance, tunes XGBoost and the zero-gap threshold inside each
split's training rows (nested), and scores each change on the five
formula-grouped folds and the random split against the original Random
Forest baseline.
"""

from pathlib import Path
import json
import multiprocessing
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from matminer.datasets import load_dataset
from matminer.featurizers.base import MultipleFeaturizer
from matminer.featurizers.composition import (
    AtomicOrbitals, BandCenter, ElectronegativityDiff, ElementFraction,
    OxidationStates, TMetalFraction,
)
from matminer.featurizers.conversions import CompositionToOxidComposition
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier, XGBRegressor

from evaluation_helpers import paired_bootstrap


# Improved Model START
# Target the baseline's two largest error sources: zero-gap materials that a
# single regressor smears, and nonzero gaps whose chemistry the general
# Magpie statistics describe only indirectly.

# 1. Settings and cached data
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
N_JOBS = os.cpu_count() if FULL_RUN else 1
N_FOLDS = 5
TARGET = "gap pbe"
MIN_GAIN_EV = 0.01       # Success rule: minimum meaningful MAE gain.
MIN_POSITIVE_FOLDS = 4   # Success rule: gain > 0 in at least 4 of 5 folds.
ZERO_GAP_THRESHOLD = 0.5  # Predict a zero gap when P(zero gap) >= 0.5.
K_VALUES = [10, 20, 40, 80, 160]  # Feature counts tried in selection.
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")
# Test predictions are saved per fit and shared with model_comparison.py, so
# its Random Forest and XGBoost baseline fits are reused.
PRED_DIR = DATA_DIR / "model_comparison_predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)
RANK_DIR = DATA_DIR / "feature_ranking"
RANK_DIR.mkdir(parents=True, exist_ok=True)

# UofT colour palette (same as the labs)
BLUE = "#002A5C"
GOLD = "#E8A400"
GREEN = "#1a7a4a"
RED = "#c0392b"
GRAY = "#9E9E9E"
GROUP_COLORS = {"composition": GRAY, "density": GOLD,
                "chemistry": BLUE, "geometry": GREEN}

meta = pd.read_pickle(DATA_DIR / "meta.pkl").reset_index(drop=True)
X_magpie = pd.read_pickle(DATA_DIR / "magpie.pkl").reset_index(drop=True)
X_density = pd.read_pickle(DATA_DIR / "density.pkl").reset_index(drop=True)
baseline_record = json.loads(
    (RESULTS_DIR / "baseline_random.json").read_text()
)
SEED = baseline_record["seed"]
RF_PARAMS = baseline_record["params"]
# Same XGBoost settings as model_comparison.py, so its fits are reused.
XGB_PARAMS = dict(
    n_estimators=600, learning_rate=0.05, max_depth=8,
    subsample=0.8, colsample_bytree=0.5, tree_method="hist",
    random_state=SEED, n_jobs=-1,
)
y = meta[TARGET].to_numpy()
assert len(X_magpie) == len(X_density) == len(meta)


# 2. Band-gap-related chemistry features
# Assumption: these composition featurizers describe the gap's physics more
# directly than the general Magpie statistics:
# - AtomicOrbitals: HOMO/LUMO energies and an estimated atomic-orbital gap
# - BandCenter: estimated band centre (geometric mean electronegativity)
# - TMetalFraction: share of transition-metal atoms
# - OxidationStates, ElectronegativityDiff: ionic character, from guessed
#   oxidation states (NaN when no charge-balanced guess exists)
# - ElementFraction: share of each element
chem_path = DATA_DIR / "chemistry.pkl"
if chem_path.exists():
    X_chem = pd.read_pickle(chem_path).reset_index(drop=True)
else:
    # Assumption: macOS defaults to "spawn", which re-runs this script in
    # every matminer worker; "fork" keeps the workers cheap.
    multiprocessing.set_start_method("fork", force=True)
    started = time.time()
    # The small run uses the first 2,000 rows, as in replicate_benchmark.py.
    structures = load_dataset("matbench_mp_gap").reset_index(
        drop=True
    )["structure"].iloc[:len(meta)]
    assert structures.map(
        lambda s: s.composition.reduced_formula
    ).reset_index(drop=True).equals(meta["formula"])
    table = pd.DataFrame({
        "composition": structures.map(lambda s: s.composition).to_numpy()
    })
    plain_featurizer = MultipleFeaturizer([
        AtomicOrbitals(), BandCenter(), TMetalFraction(), ElementFraction(),
    ])
    plain_featurizer.set_n_jobs(N_JOBS)
    table = plain_featurizer.featurize_dataframe(
        table, col_id="composition", ignore_errors=True,
    )
    # Guess oxidation states first; the ionic features need them.
    to_oxid = CompositionToOxidComposition()
    to_oxid.set_n_jobs(N_JOBS)
    table = to_oxid.featurize_dataframe(
        table, col_id="composition", ignore_errors=True,
    )
    ionic_featurizer = MultipleFeaturizer([
        OxidationStates(), ElectronegativityDiff(),
    ])
    ionic_featurizer.set_n_jobs(N_JOBS)
    table = ionic_featurizer.featurize_dataframe(
        table, col_id="composition_oxid", ignore_errors=True,
    )
    # AtomicOrbitals also returns text labels; keep its numeric outputs.
    numeric_labels = (
        ["HOMO_energy", "LUMO_energy", "gap_AO"]
        + [label for featurizer in [BandCenter(), TMetalFraction(),
                                    ElementFraction(), OxidationStates(),
                                    ElectronegativityDiff()]
           for label in featurizer.feature_labels()]
    )
    X_chem = table[numeric_labels].apply(
        pd.to_numeric, errors="coerce"
    ).astype(float)
    X_chem["oxidation guess failed"] = (
        table["composition_oxid"].isna().astype(float)
    )
    # Assumption: element columns that never occur carry no information.
    X_chem = X_chem.loc[:, X_chem.nunique(dropna=False) > 1]
    X_chem.to_pickle(chem_path)
    print(f"Chemistry features took "
          f"{(time.time() - started) / 60:.1f} min")
assert len(X_chem) == len(meta)
print(f"Chemistry features: {X_chem.shape[1]}")


# 3. Baseline features and the full candidate pool
# Assumption: geometry features from geometry_feature_extension.py join the
# pool only if both of their caches exist.
BASE_SET = "Composition + density"
POOL_SET = "Composition + density + chemistry"
parts = [X_magpie.add_prefix("composition__"),
         X_density.add_prefix("density__"),
         X_chem.add_prefix("chemistry__")]
geometry_paths = [DATA_DIR / "local.pkl", DATA_DIR / "symmetry.pkl"]
if all(path.exists() for path in geometry_paths):
    X_geometry = pd.concat([
        pd.read_pickle(path).reset_index(drop=True) for path in geometry_paths
    ], axis=1)
    assert len(X_geometry) == len(meta) and X_geometry.shape[1] == 17
    parts.append(X_geometry.add_prefix("geometry__"))
    POOL_SET += " + geometry"
feature_sets = {
    "Composition only": parts[0],
    BASE_SET: pd.concat(parts[:2], axis=1),
    POOL_SET: pd.concat(parts, axis=1),
}
X_pool = feature_sets[POOL_SET]
print("Feature sets:", {name: X.shape[1] for name, X in feature_sets.items()})


# 4. Load the five grouped folds and the random split
# The grouped folds test unseen formulas; the random split matches the
# original baseline and Matbench, so the final model can be compared with both.
folds = []
for fold in range(N_FOLDS):
    fold_split = json.loads(
        (SPLITS_DIR / f"grouped_fold{fold}_n{len(meta)}.json").read_text()
    )
    train_idx = np.asarray(fold_split["train"])
    test_idx = np.asarray(fold_split["test"])
    assert not set(meta.iloc[train_idx]["formula"]) & set(
        meta.iloc[test_idx]["formula"]
    )
    folds.append((f"grouped_fold{fold}", train_idx, test_idx))
random_record = json.loads(
    (SPLITS_DIR / f"random_n{len(meta)}.json").read_text()
)
random_split = ("random", np.asarray(random_record["train"]),
                np.asarray(random_record["test"]))
all_splits = folds + [random_split]


# 5. Models, including the two-stage predictor
def make_random_forest():
    # Same settings as the baseline in replicate_benchmark.py.
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(**RF_PARAMS))


def make_xgboost():
    return make_pipeline(SimpleImputer(strategy="median"),
                         XGBRegressor(**XGB_PARAMS))


def fit_predict_two_stage(X_train, y_train, X_test, clf_params=XGB_PARAMS,
                          reg_params=XGB_PARAMS,
                          threshold=ZERO_GAP_THRESHOLD):
    """Classify zero vs. nonzero gap, then predict the nonzero gaps.

    Returns the gap predictions and the predicted P(zero gap).
    """
    classifier = make_pipeline(SimpleImputer(strategy="median"),
                               XGBClassifier(**clf_params))
    classifier.fit(X_train, (y_train == 0).astype(int))
    p_zero = classifier.predict_proba(X_test)[:, 1]
    nonzero = y_train > 0
    regressor = make_pipeline(SimpleImputer(strategy="median"),
                              XGBRegressor(**reg_params))
    regressor.fit(X_train[nonzero], y_train[nonzero])
    gap = np.clip(regressor.predict(X_test), 0, None)
    # Assumption: a hard cut-off (0.5 unless tuned on training rows). A
    # missed nonzero gap is predicted as exactly 0 eV.
    return np.where(p_zero >= threshold, 0.0, gap), p_zero


def score(y_test, y_pred, p_zero=None):
    """MAE, RMSE, R², and MAE on zero-gap and nonzero-gap test rows."""
    return {
        "y_pred": y_pred,
        "p_zero": p_zero,
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
        "r2": r2_score(y_test, y_pred),
        "mae_zero_gap": mean_absolute_error(
            y_test[y_test == 0], y_pred[y_test == 0]),
        "mae_nonzero_gap": mean_absolute_error(
            y_test[y_test != 0], y_pred[y_test != 0]),
    }


def prediction_path(split_name, model_name, set_name):
    """File name shared with model_comparison.py for one fit."""
    return PRED_DIR / (
        f"{split_name}__{model_name}__{set_name}.npy"
        .replace(" ", "_").replace("+", "plus")
        .replace("(", "").replace(")", "")
    )


def feature_group(column):
    """Feature group from the column prefix (e.g. 'chemistry')."""
    return column.split("__")[0]


# 6. Rank all features inside each split's training rows
# Permutation importance: shuffle one feature and measure how much the MAE
# gets worse. Assumption: every split's training rows get their own inner
# 80/20 formula-grouped split; one XGBoost regressor is scored on up to
# 5,000 inner validation rows. The same inner split is used for every later
# choice (k, settings, threshold), so test rows are never used.
rankings, inner_splits = {}, {}
for split_name, train_idx, _ in all_splits:
    inner_train, inner_val = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEED,
    ).split(train_idx, groups=meta.loc[train_idx, "formula"]))
    inner_train, inner_val = train_idx[inner_train], train_idx[inner_val]
    inner_splits[split_name] = (inner_train, inner_val)
    rank_path = RANK_DIR / f"{split_name}__{X_pool.shape[1]}.csv"
    if rank_path.exists():
        rankings[split_name] = pd.read_csv(rank_path, index_col=0).iloc[:, 0]
        continue
    model = make_xgboost().fit(X_pool.iloc[inner_train], y[inner_train])
    scored = np.random.default_rng(SEED).choice(
        inner_val, min(5000, len(inner_val)), replace=False)
    importance = permutation_importance(
        model, X_pool.iloc[scored], y[scored],
        scoring="neg_mean_absolute_error", n_repeats=3, random_state=SEED,
    )
    rankings[split_name] = pd.Series(
        importance.importances_mean, index=X_pool.columns,
        name="mae_increase_eV",
    ).sort_values(ascending=False)
    rankings[split_name].to_csv(rank_path)
    print(f"Ranked features for {split_name}")
pd.DataFrame(rankings).to_csv(RESULTS_DIR / "feature_ranking.csv")
top20 = [set(rankings[name].index[:20]) for name, _, _ in folds]
print(f"Features in the top 20 of all {N_FOLDS} grouped folds: "
      f"{len(set.intersection(*top20))} of 20")


# 7. Choose how many top features to keep, separately for each split
# Assumption: keep the smallest k whose inner validation MAE is within
# 0.002 eV of the best k; each split uses only its own training rows.
curves, K_BEST = {}, {}
for split_name, _, _ in all_splits:
    inner_train, inner_val = inner_splits[split_name]
    ranking = rankings[split_name]
    curve_path = RANK_DIR / f"{split_name}__{X_pool.shape[1]}_curve.csv"
    if curve_path.exists():
        curve = pd.read_csv(curve_path, index_col=0).iloc[:, 0]
    else:
        curve = {}
        for k in ([k for k in K_VALUES if k < X_pool.shape[1]]
                  + [X_pool.shape[1]]):
            columns = list(ranking.index[:k])
            model = make_xgboost().fit(X_pool.iloc[inner_train][columns],
                                       y[inner_train])
            curve[k] = mean_absolute_error(
                y[inner_val],
                np.clip(model.predict(X_pool.iloc[inner_val][columns]),
                        0, None),
            )
        curve = pd.Series(curve, name="inner_val_mae")
        curve.to_csv(curve_path)
    curves[split_name] = curve
    K_BEST[split_name] = int(curve.index[curve <= curve.min() + 0.002][0])
SELECTED_SET = "Top-k features"
print("Chosen k per split:", K_BEST)


def selected_columns(split_name):
    """The top-k features chosen inside this split's training rows."""
    return list(rankings[split_name].index[:K_BEST[split_name]])


# 8. Fit the untuned approaches on all five folds
runs = [
    ("Random Forest", "Composition only"),   # original baseline
    ("Random Forest", BASE_SET),
    ("Random Forest", POOL_SET),
    ("XGBoost", BASE_SET),
    ("XGBoost", POOL_SET),
    ("Two-stage XGBoost", POOL_SET),
    ("Two-stage XGBoost", SELECTED_SET),
]


def fit_untuned(split_name, train_idx, test_idx, model_name, set_name):
    """Fit one untuned run (or load its saved predictions)."""
    X = (X_pool[selected_columns(split_name)] if set_name == SELECTED_SET
         else feature_sets[set_name])
    pred_path = prediction_path(split_name, model_name, set_name)
    prob_path = prediction_path(split_name, "P zero gap", set_name)
    if pred_path.exists():
        return (np.load(pred_path),
                np.load(prob_path) if prob_path.exists() else None)
    if model_name == "Two-stage XGBoost":
        y_raw, p_zero = fit_predict_two_stage(
            X.iloc[train_idx], y[train_idx], X.iloc[test_idx])
        np.save(prob_path, p_zero)
    else:
        make_model = (make_random_forest if model_name == "Random Forest"
                      else make_xgboost)
        model = make_model().fit(X.iloc[train_idx], y[train_idx])
        y_raw, p_zero = model.predict(X.iloc[test_idx]), None
    np.save(pred_path, y_raw)
    return y_raw, p_zero


results = {}
started = time.time()
for split_name, train_idx, test_idx in folds:
    for model_name, set_name in runs:
        y_raw, p_zero = fit_untuned(split_name, train_idx, test_idx,
                                    model_name, set_name)
        # Assumption: gaps cannot be negative, so predictions are clipped
        # at 0 before scoring.
        results[(split_name, model_name, set_name)] = score(
            y[test_idx], np.clip(y_raw, 0, None), p_zero)
    print(f"Finished {split_name} ({(time.time() - started) / 60:.1f} min)")
fold_names = [name for name, _, _ in folds]
pooled_test = np.concatenate([test_idx for _, _, test_idx in folds])


def mean_table(run_list):
    """Mean of each score over the five grouped folds, one row per run."""
    return pd.DataFrame([
        {"model": model_name, "feature_set": set_name,
         **{key: np.mean([results[(name, model_name, set_name)][key]
                          for name in fold_names])
            for key in ["mae", "rmse", "r2", "mae_zero_gap",
                        "mae_nonzero_gap"]}}
        for model_name, set_name in run_list
    ])


summary = mean_table(runs)
summary.to_csv(RESULTS_DIR / "improved_model.csv", index=False)
print("\nMean over grouped folds (eV):")
print(summary.round(4).to_string(index=False))


# 9. Zero-gap classifier check
rows = []
for split_name, _, test_idx in folds:
    p_zero = results[(split_name, "Two-stage XGBoost", POOL_SET)]["p_zero"]
    # Theory check: probabilities must lie in [0, 1].
    assert 0 <= p_zero.min() and p_zero.max() <= 1
    is_zero = y[test_idx] == 0
    called_zero = p_zero >= ZERO_GAP_THRESHOLD
    rows.append({
        "split": split_name,
        "accuracy": (called_zero == is_zero).mean(),
        "zero_gaps_found": called_zero[is_zero].mean(),
        "nonzero_called_zero": called_zero[~is_zero].mean(),
    })
classifier_check = pd.DataFrame(rows)
classifier_check.to_csv(RESULTS_DIR / "improved_model_classifier.csv",
                        index=False)
print("\nZero-gap classifier:")
print(classifier_check.round(3).to_string(index=False))


# 10. MAE reduction from each change, with the success rule
# Gain = baseline MAE - new MAE, so a positive gain means a smaller error.
def measure_gain(label, base, new):
    """Paired MAE gain of run `new` over run `base`, with the success rule."""
    fold_gains = np.array([
        results[(name, *base)]["mae"] - results[(name, *new)]["mae"]
        for name in fold_names
    ])
    pooled = paired_bootstrap(
        y[pooled_test],
        np.concatenate([results[(name, *base)]["y_pred"]
                        for name in fold_names]),
        np.concatenate([results[(name, *new)]["y_pred"]
                        for name in fold_names]),
    )
    return {
        "change": label,
        **{f"fold{k}_gain": gain for k, gain in enumerate(fold_gains)},
        "positive_folds": int((fold_gains > 0).sum()),
        **{f"pooled_{key}": value for key, value in pooled.items()},
        "passes_success_rule": bool(
            pooled["gain"] >= MIN_GAIN_EV
            and (fold_gains > 0).sum() >= MIN_POSITIVE_FOLDS
            and pooled["ci_low"] > 0
        ),
    }


comparisons = [
    ("Density features (Random Forest)",
     ("Random Forest", "Composition only"), ("Random Forest", BASE_SET)),
    ("Chemistry features (Random Forest)",
     ("Random Forest", BASE_SET), ("Random Forest", POOL_SET)),
    ("Chemistry features (XGBoost)",
     ("XGBoost", BASE_SET), ("XGBoost", POOL_SET)),
    ("Two-stage instead of one model",
     ("XGBoost", POOL_SET), ("Two-stage XGBoost", POOL_SET)),
    ("Keep only the top-k features",
     ("Two-stage XGBoost", POOL_SET), ("Two-stage XGBoost", SELECTED_SET)),
]
gains = pd.DataFrame([measure_gain(*comparison)
                      for comparison in comparisons])
gains.to_csv(RESULTS_DIR / "improved_model_gains.csv", index=False)
print("\nMAE reduction from each change (positive = smaller error):")
print(gains[["change", "positive_folds", "pooled_gain", "pooled_ci_low",
             "pooled_ci_high", "passes_success_rule"]]
      .round(4).to_string(index=False))


# 11. Nested tuning: XGBoost settings inside each split's training rows
# Random search over 20 settings; trial 0 is the current setting. Early
# stopping on the inner validation rows picks the number of trees.
TUNE_DIR = DATA_DIR / "tuning"
TUNE_DIR.mkdir(parents=True, exist_ok=True)
N_TRIALS = 20
SEARCH_SPACE = {
    "max_depth": [6, 8, 10, 12],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [1, 3, 10],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.3, 0.5, 0.7],
    "reg_lambda": [1, 3, 10],
}
current = {key: XGB_PARAMS[key] for key in
           ["max_depth", "learning_rate", "subsample", "colsample_bytree"]}
current.update(min_child_weight=1, reg_lambda=1)   # XGBoost defaults
rng = np.random.default_rng(SEED)
trials = [current] + [
    {key: rng.choice(values).item() for key, values in SEARCH_SPACE.items()}
    for _ in range(N_TRIALS - 1)
]
SEARCH = dict(n_estimators=3000, tree_method="hist", random_state=SEED,
              n_jobs=-1, early_stopping_rounds=100)


def inner_data(split_name):
    """Imputed inner train/validation features for this split's top-k."""
    inner_train, inner_val = inner_splits[split_name]
    columns = selected_columns(split_name)
    imputer = SimpleImputer(strategy="median").fit(
        X_pool.iloc[inner_train][columns])
    return (imputer.transform(X_pool.iloc[inner_train][columns]),
            imputer.transform(X_pool.iloc[inner_val][columns]),
            y[inner_train], y[inner_val])


def run_trials(split_name, stage):
    """Regressor: MAE on nonzero gaps. Classifier: log loss, zero vs. not."""
    path = (TUNE_DIR / f"{split_name}__{stage}__top{K_BEST[split_name]}"
                       f"_{N_TRIALS}trials.csv")
    if path.exists():
        return pd.read_csv(path)
    X_in_train, X_in_val, y_in_train, y_in_val = inner_data(split_name)
    rows = []
    for params in trials:
        if stage == "regressor":
            keep_train, keep_val = y_in_train > 0, y_in_val > 0
            model = XGBRegressor(**SEARCH, **params, eval_metric="mae")
            model.fit(X_in_train[keep_train], y_in_train[keep_train],
                      eval_set=[(X_in_val[keep_val], y_in_val[keep_val])],
                      verbose=False)
        else:
            model = XGBClassifier(**SEARCH, **params, eval_metric="logloss")
            model.fit(X_in_train, (y_in_train == 0).astype(int),
                      eval_set=[(X_in_val, (y_in_val == 0).astype(int))],
                      verbose=False)
        rows.append({**params, "n_estimators": model.best_iteration + 1,
                     "score": model.best_score})
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


def best_params(table):
    """The lowest-scoring trial, as XGBoost settings."""
    best = table.loc[table["score"].idxmin()].drop("score").to_dict()
    best = {key: (float(value) if key == "learning_rate"
                  or not float(value).is_integer() else int(value))
            for key, value in best.items()}
    return {**XGB_PARAMS, **best}


tuned_params = {
    split_name: {stage: best_params(run_trials(split_name, stage))
                 for stage in ["classifier", "regressor"]}
    for split_name, _, _ in all_splits
}


# 12. Nested tuning: zero-gap threshold inside each split's training rows
THRESHOLDS = np.round(np.arange(0.05, 0.71, 0.05), 2)
TUNED_THRESHOLD = {}
for split_name, _, _ in all_splits:
    X_in_train, X_in_val, y_in_train, y_in_val = inner_data(split_name)
    classifier = XGBClassifier(
        **tuned_params[split_name]["classifier"]
    ).fit(X_in_train, (y_in_train == 0).astype(int))
    regressor = XGBRegressor(
        **tuned_params[split_name]["regressor"]
    ).fit(X_in_train[y_in_train > 0], y_in_train[y_in_train > 0])
    p_in_val = classifier.predict_proba(X_in_val)[:, 1]
    gap_in_val = np.clip(regressor.predict(X_in_val), 0, None)
    threshold_mae = pd.Series({
        t: mean_absolute_error(
            y_in_val, np.where(p_in_val >= t, 0.0, gap_in_val))
        for t in THRESHOLDS
    })
    TUNED_THRESHOLD[split_name] = float(threshold_mae.idxmin())
print("Chosen threshold per split:", TUNED_THRESHOLD)


# 13. Score the nested-tuned two-stage model on all five folds
TUNED_05 = ("Tuned two-stage, threshold 0.5", SELECTED_SET)
FINAL = ("Tuned two-stage, tuned threshold", SELECTED_SET)


def fit_tuned(split_name, train_idx, test_idx, threshold):
    """Fit the tuned two-stage model on one split (or load its predictions)."""
    # The threshold is part of the file name, so a new threshold never
    # reuses old predictions.
    pred_path = prediction_path(
        split_name, f"Nested tuned two-stage t{threshold}", SELECTED_SET)
    if pred_path.exists():
        return np.load(pred_path)
    X = X_pool[selected_columns(split_name)]
    y_pred, _ = fit_predict_two_stage(
        X.iloc[train_idx], y[train_idx], X.iloc[test_idx],
        clf_params=tuned_params[split_name]["classifier"],
        reg_params=tuned_params[split_name]["regressor"],
        threshold=threshold,
    )
    np.save(pred_path, y_pred)
    return y_pred


for split_name, train_idx, test_idx in folds:
    for run, threshold in [(TUNED_05, 0.5),
                           (FINAL, TUNED_THRESHOLD[split_name])]:
        results[(split_name, *run)] = score(
            y[test_idx], fit_tuned(split_name, train_idx, test_idx,
                                   threshold))
story_runs = [
    ("Random Forest", "Composition only"), ("XGBoost", BASE_SET),
    ("XGBoost", POOL_SET), ("Two-stage XGBoost", POOL_SET),
    ("Two-stage XGBoost", SELECTED_SET), TUNED_05, FINAL,
]
final_table = mean_table(story_runs)
final_table.to_csv(RESULTS_DIR / "improved_model_final.csv", index=False)
tuning_gains = pd.DataFrame([
    measure_gain("Tuned XGBoost settings (threshold 0.5)",
                 ("Two-stage XGBoost", SELECTED_SET), TUNED_05),
    measure_gain("Tuned threshold", TUNED_05, FINAL),
    measure_gain("Final model vs. original RF baseline",
                 ("Random Forest", "Composition only"), FINAL),
])
tuning_gains.to_csv(RESULTS_DIR / "improved_model_tuning_gains.csv",
                    index=False)
print("\nFinal table (mean over grouped folds):")
print(final_table.round(4).to_string(index=False))
print(tuning_gains[["change", "positive_folds", "pooled_gain",
                    "pooled_ci_low", "pooled_ci_high",
                    "passes_success_rule"]].round(4).to_string(index=False))


# 14. Score the final model on the random split, as in the original baseline
split_name, train_idx, test_idx = random_split
random_results = {}
for model_name, set_name in [("Random Forest", "Composition only"),
                             ("Random Forest", BASE_SET)]:
    y_raw, _ = fit_untuned(split_name, train_idx, test_idx,
                           model_name, set_name)
    random_results[(model_name, set_name)] = score(y[test_idx], y_raw)
random_results[FINAL] = score(y[test_idx], fit_tuned(
    split_name, train_idx, test_idx, TUNED_THRESHOLD[split_name]))
random_table = pd.DataFrame([
    {"model": model_name, "feature_set": set_name,
     **{key: res[key] for key in ["mae", "rmse", "r2"]}}
    for (model_name, set_name), res in random_results.items()
])
random_table.to_csv(RESULTS_DIR / "improved_model_random_split.csv",
                    index=False)
print("\nRandom 80/20 split (eV):")
print(random_table.round(4).to_string(index=False))


# 15. Plot the top 20 features (fold 0), coloured by group
top = rankings[folds[0][0]].iloc[:20][::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([name.split("__", 1)[1] for name in top.index], top.values,
        color=[GROUP_COLORS[feature_group(name)] for name in top.index])
# Legend patches, one per feature group present in the pool.
handles = [Patch(color=color, label=group)
           for group, color in GROUP_COLORS.items()
           if any(feature_group(name) == group for name in X_pool.columns)]
ax.set_xlabel("MAE increase when shuffled (eV)")
ax.set_title("Top 20 features by permutation importance (grouped fold 0)")
ax.legend(handles=handles, title="Feature group", fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "improved_model_importance.png", dpi=200)
plt.close(fig)


# 16. Plot validation MAE against the number of features kept
fig, ax = plt.subplots(figsize=(7, 4))
for split_name, curve in curves.items():
    ax.plot(curve.index, curve.values, "o-", alpha=0.6,
            color=GOLD if split_name == "random" else BLUE)
    ax.plot(K_BEST[split_name], curve[K_BEST[split_name]], "s", color=RED,
            markersize=8)
ax.set_xscale("log")
ax.set_xticks(curve.index, [str(k) for k in curve.index])
ax.set_xlabel("Number of top-ranked features kept")
ax.set_ylabel("Inner validation MAE (eV)")
ax.set_title("How many features does XGBoost need? (one line per split)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "improved_model_feature_count.png", dpi=200)
plt.close(fig)


# 17. Plot the MAE reduction from each change with 95% intervals
for table, name, title in [
    (gains, "gains", "MAE reduction from each change"),
    (tuning_gains, "tuning_gains", "MAE reduction from nested tuning"),
]:
    fig, ax = plt.subplots(figsize=(10, 4))
    for x, (_, row) in enumerate(table.iterrows()):
        ax.errorbar(x, row["pooled_gain"],
                    yerr=[[row["pooled_gain"] - row["pooled_ci_low"]],
                          [row["pooled_ci_high"] - row["pooled_gain"]]],
                    fmt="o", capsize=4,
                    color=GREEN if row["passes_success_rule"] else BLUE)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(MIN_GAIN_EV, color=RED, linestyle="--", linewidth=1,
               label=f"Success threshold ({MIN_GAIN_EV} eV)")
    ax.set_xticks(range(len(table)), table["change"].str.wrap(18),
                  fontsize=9)
    ax.set_ylabel("MAE reduction on grouped folds (eV)")
    ax.set_title(f"{title} (green = passes the success rule)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"improved_model_{name}.png", dpi=200)
    plt.close(fig)


# 18. Plot MAE overall, on zero-gap rows, and on nonzero-gap rows
SHORT_LABELS = {
    ("Random Forest", "Composition only"): "RF\ncomposition",
    ("Random Forest", BASE_SET): "RF\n+ density",
    ("Random Forest", POOL_SET): "RF\n+ chemistry",
    ("XGBoost", BASE_SET): "XGBoost\n+ density",
    ("XGBoost", POOL_SET): "XGBoost\n+ chemistry",
    ("Two-stage XGBoost", POOL_SET): "Two-stage\n+ chemistry",
    ("Two-stage XGBoost", SELECTED_SET): "Two-stage\ntop-k",
    TUNED_05: "Tuned\nthreshold 0.5",
    FINAL: "Tuned\ntuned threshold",
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, column, title in [
    (axes[0], "mae", "All test rows"),
    (axes[1], "mae_zero_gap", "Zero-gap rows"),
    (axes[2], "mae_nonzero_gap", "Nonzero-gap rows"),
]:
    values = [[results[(name, *run)][column] for name in fold_names]
              for run in runs]
    ax.errorbar(range(len(runs)), np.mean(values, axis=1),
                yerr=np.std(values, axis=1, ddof=1), fmt="o", capsize=3,
                color=BLUE)
    ax.set_xticks(range(len(runs)), [SHORT_LABELS[run] for run in runs],
                  fontsize=7)
    ax.set_ylabel("MAE (eV)")
    ax.set_title(title)
fig.suptitle(f"Grouped folds (mean ± std over {N_FOLDS} folds)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "improved_model_mae.png", dpi=200)
plt.close(fig)


# 19. Plot how MAE fell with each change, from baseline to final model
fold_mae = [[results[(name, *run)]["mae"] for name in fold_names]
            for run in story_runs]
fig, ax = plt.subplots(figsize=(11, 4.5))
for x, values in enumerate(fold_mae):
    mean = np.mean(values)
    ax.errorbar(x, mean, yerr=np.std(values, ddof=1), fmt="o", capsize=4,
                color=GREEN if x == len(story_runs) - 1 else GRAY)
    ax.annotate(f"{mean:.3f}", (x, mean), textcoords="offset points",
                xytext=(12, -3), fontsize=9)
ax.axhline(np.mean(fold_mae[0]), color=RED, linestyle="--", linewidth=1,
           label="Original baseline")
ax.set_xticks(range(len(story_runs)),
              [SHORT_LABELS[run] for run in story_runs], fontsize=8)
ax.set_ylabel("MAE on grouped folds (eV)")
ax.set_title(f"From baseline to final model (mean ± std over {N_FOLDS} "
             "folds)")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "improved_model_progress.png", dpi=200)
plt.close(fig)


# 20. Parity plots: original baseline vs. final model (fold 0)
split_name, _, test_idx = folds[0]
lim = (0, max(y.max(), 1.0))
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, run, color, title in [
    (axes[0], ("Random Forest", "Composition only"), GOLD,
     "Original baseline: Random Forest, composition only"),
    (axes[1], FINAL, BLUE, "Final model: tuned two-stage XGBoost, top-k"),
]:
    res = results[(split_name, *run)]
    ax.scatter(y[test_idx], res["y_pred"], color=color, s=4, alpha=0.3,
               linewidths=0)
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("DFT (PBE) band gap (eV)")
    ax.set_ylabel("Predicted band gap (eV)")
    ax.set_title(f"{title}\nMAE = {res['mae']:.3f} eV | "
                 f"R² = {res['r2']:.3f}", fontsize=9)
fig.suptitle(f"{split_name} test rows")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "improved_model_parity.png", dpi=200)
plt.close(fig)


# 21. Report tables: every number in the report's Tables 2-4 comes from here
TABLE_DIR = RESULTS_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
columns = {"mae": "MAE (eV)", "rmse": "RMSE (eV)", "r2": "R²",
           "mae_zero_gap": "MAE zero-gap (eV)",
           "mae_nonzero_gap": "MAE nonzero-gap (eV)"}

# Table 2: every model on the five grouped folds (mean over folds).
table2 = mean_table(runs + [TUNED_05, FINAL]).rename(columns=columns)

# Table 3: MAE reduction from each change, with the success rule.
table3 = pd.concat([gains, tuning_gains], ignore_index=True)[[
    "change", "pooled_gain", "pooled_ci_low", "pooled_ci_high",
    "positive_folds", "passes_success_rule",
]].rename(columns={"pooled_gain": "MAE reduction (eV)",
                   "pooled_ci_low": "95% CI low (eV)",
                   "pooled_ci_high": "95% CI high (eV)",
                   "positive_folds": "folds improved (of 5)"})

# Table 4: our baseline and final model on both evaluation protocols.
table4 = pd.DataFrame(
    [{"model": f"{model_name}, {set_name}", "split": "random 80/20",
      **{columns[key]: res[key] for key in ["mae", "rmse", "r2"]}}
     for (model_name, set_name), res in random_results.items()]
    + [{"model": f"{model_name}, {set_name}", "split": "5 grouped folds",
        **{columns[key]: row[key] for key in ["mae", "rmse", "r2"]}}
       for (model_name, set_name), (_, row) in zip(
           [runs[0], FINAL], mean_table([runs[0], FINAL]).iterrows())]
)

for name, table in [("table2_grouped_folds", table2),
                    ("table3_mae_reduction", table3),
                    ("table4_baseline_vs_final", table4)]:
    table.round(4).to_csv(TABLE_DIR / f"{name}.csv", index=False)
    print(f"\n{name}.csv")
    print(table.round(4).to_string(index=False))

# Improved Model END

"""Model comparison for PBE band-gap prediction.

Run replicate_benchmark.py, structural_extension.py, and grouped_folds.py
first, from the repository root, with the same RF_BANDGAP_SMALL_RUN setting.
This script fits a Random Forest, XGBoost, a neural network, and a linear
control on the same feature sets and five formula-grouped folds, to test
whether the small gain from density features depends on the model.
"""

from pathlib import Path
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from evaluation_helpers import paired_bootstrap, same_formula_metrics


# Model Comparison START
# The density features changed MAE by about 0.001-0.003 eV with a Random
# Forest. Refit four model types on the same rows to see whether any model
# extracts more from structure, or whether the result holds across models.

# 1. Settings and cached data
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
N_FOLDS = 5
TARGET = "gap pbe"
MIN_GAIN_EV = 0.01      # Success rule: minimum meaningful MAE gain.
MIN_POSITIVE_FOLDS = 4  # Success rule: gain > 0 in at least 4 of 5 folds.
# Assumption: the local features from local_structure_extension.py are
# added as a third feature set only if their cache exists.
INCLUDE_LOCAL = True
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")
# Test predictions are saved per fit, so an interrupted run resumes.
PRED_DIR = RESULTS_DIR / "model_comparison_predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

# UofT colour palette (same as the labs)
BLUE = "#002A5C"
GOLD = "#E8A400"
GREEN = "#1a7a4a"
RED = "#c0392b"
GRAY = "#9E9E9E"

meta = pd.read_pickle(DATA_DIR / "meta.pkl").reset_index(drop=True)
X_magpie = pd.read_pickle(DATA_DIR / "magpie.pkl").reset_index(drop=True)
X_density = pd.read_pickle(DATA_DIR / "density.pkl").reset_index(drop=True)
baseline_record = json.loads(
    (RESULTS_DIR / "baseline_random.json").read_text()
)
SEED = baseline_record["seed"]
RF_PARAMS = baseline_record["params"]
y = meta[TARGET].to_numpy()
assert len(X_magpie) == len(X_density) == len(meta)

feature_sets = {
    "Composition only": X_magpie.add_prefix("composition__"),
    "Composition + density": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_density.add_prefix("structure__"),
    ], axis=1),
}
local_path = DATA_DIR / "local.pkl"
if INCLUDE_LOCAL and local_path.exists():
    X_local = pd.read_pickle(local_path).reset_index(drop=True)
    assert len(X_local) == len(meta)
    feature_sets["Composition + density + local"] = pd.concat([
        feature_sets["Composition + density"],
        X_local.add_prefix("local__"),
    ], axis=1)
print("Feature sets:", {name: X.shape[1] for name, X in feature_sets.items()})


# 2. Define the four models
# Every model gets the same median imputer, fitted on training rows only.
# Assumption: hyperparameters are fixed, common settings and are not tuned.
# Tuning would need GroupKFold inside the training rows; untuned models
# still show whether structure features help a given model type.
models = {
    # Same settings as the baseline in replicate_benchmark.py.
    "Random Forest": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(**RF_PARAMS),
    ),
    # Boosted trees: each tree corrects the errors of the previous ones.
    "XGBoost": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.5, tree_method="hist",
            random_state=SEED, n_jobs=-1,
        ),
    ),
    # Fully connected network on the same tabular features.
    # Assumption: early stopping holds out 10% of training rows at random,
    # not by formula. This only affects when training stops; the test
    # folds stay formula-grouped.
    "Neural network": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(256, 128), alpha=1e-4,
            learning_rate_init=1e-3, early_stopping=True,
            validation_fraction=0.1, max_iter=200, random_state=SEED,
        ),
    ),
    # Linear control. Ridge, not plain least squares: the 145 composition
    # features are strongly correlated, which makes least squares unstable.
    "Ridge (linear)": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=1.0),
    ),
}


# 3. Load the five grouped folds
folds = []
for fold in range(N_FOLDS):
    fold_split = json.loads(
        (SPLITS_DIR / f"grouped_fold{fold}_n{len(meta)}.json").read_text()
    )
    assert fold_split["name"] == f"grouped_fold{fold}"
    train_idx = np.asarray(fold_split["train"])
    test_idx = np.asarray(fold_split["test"])
    assert not set(meta.iloc[train_idx]["formula"]) & set(
        meta.iloc[test_idx]["formula"]
    )
    folds.append((f"grouped_fold{fold}", train_idx, test_idx))
    print(f"grouped_fold{fold} | train: {len(train_idx)} | "
          f"test: {len(test_idx)}")


# 4. Fit every model on every feature set and fold
results = {}
started = time.time()
for split_name, train_idx, test_idx in folds:
    y_test = y[test_idx]
    test_table = meta.iloc[test_idx][["formula", "is_polymorph"]].copy()
    test_table["y_true"] = y_test
    test_table["seen_in_train"] = False  # Grouped folds share no formula.

    for model_name, make_model in models.items():
        for set_name, X in feature_sets.items():
            pred_path = PRED_DIR / (
                f"{split_name}__{model_name}__{set_name}.npy"
                .replace(" ", "_").replace("+", "plus")
                .replace("(", "").replace(")", "")
            )
            if pred_path.exists():
                y_raw = np.load(pred_path)
            else:
                model = make_model()
                model.fit(X.iloc[train_idx], y[train_idx])
                y_raw = model.predict(X.iloc[test_idx])
                np.save(pred_path, y_raw)
            # Assumption: gaps cannot be negative, so predictions are
            # clipped at 0 before scoring. MAE before clipping is kept.
            y_pred = np.clip(y_raw, 0, None)
            if model_name == "Random Forest":
                # Theory check: forest predictions average training gaps.
                assert y_raw.min() >= 0

            test_table["y_pred"] = y_pred
            results[(split_name, model_name, set_name)] = {
                "y_pred": y_pred,
                "mae": mean_absolute_error(y_test, y_pred),
                "mae_unclipped": mean_absolute_error(y_test, y_raw),
                "fraction_negative": float((y_raw < 0).mean()),
                "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
                "r2": r2_score(y_test, y_pred),
                "mae_zero_gap": mean_absolute_error(
                    y_test[y_test == 0], y_pred[y_test == 0]),
                "mae_nonzero_gap": mean_absolute_error(
                    y_test[y_test != 0], y_pred[y_test != 0]),
                **same_formula_metrics(test_table),
            }
        print(f"Finished {split_name} {model_name} "
              f"({(time.time() - started) / 60:.1f} min)")

overall = pd.DataFrame([
    {"split": split_name, "model": model_name, "feature_set": set_name,
     **{key: value for key, value in res.items() if key != "y_pred"}}
    for (split_name, model_name, set_name), res in results.items()
])
overall.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

print("\nMean MAE over grouped folds (eV):")
print(overall.pivot_table(index="model", columns="feature_set",
                          values="mae", sort=False)[list(feature_sets)]
      .round(4).to_string())
# Theory check: the linear control should be the weakest model.
mean_mae = overall.groupby("model")["mae"].mean()
if mean_mae.idxmax() != "Ridge (linear)":
    print("Warning: Ridge is not the worst model; check the pipelines.")


# 5. Gain from each added feature group, per model
# The density gain is the main question; the local gain is added when the
# local features are available.
comparisons = [("Composition only", "Composition + density")]
if "Composition + density + local" in feature_sets:
    comparisons.append(
        ("Composition + density", "Composition + density + local")
    )

fold_names = [name for name, _, _ in folds]
pooled_test = np.concatenate([test_idx for _, _, test_idx in folds])
gain_rows = []
for model_name in models:
    for base_set, new_set in comparisons:
        fold_gains = np.array([
            results[(name, model_name, base_set)]["mae"]
            - results[(name, model_name, new_set)]["mae"]
            for name in fold_names
        ])
        pooled = paired_bootstrap(
            y[pooled_test],
            np.concatenate([results[(name, model_name, base_set)]["y_pred"]
                            for name in fold_names]),
            np.concatenate([results[(name, model_name, new_set)]["y_pred"]
                            for name in fold_names]),
        )
        gain_rows.append({
            "model": model_name,
            "added": new_set.replace(base_set + " + ", ""),
            **{f"fold{k}_gain": gain for k, gain in enumerate(fold_gains)},
            "positive_folds": int((fold_gains > 0).sum()),
            **{f"pooled_{key}": value for key, value in pooled.items()},
            "passes_success_rule": bool(
                pooled["gain"] >= MIN_GAIN_EV
                and (fold_gains > 0).sum() >= MIN_POSITIVE_FOLDS
                and pooled["ci_low"] > 0
            ),
        })
gains = pd.DataFrame(gain_rows)
gains.to_csv(RESULTS_DIR / "model_comparison_gains.csv", index=False)
print("\nGain from each added feature group (positive = it helps):")
print(gains[["model", "added", "positive_folds", "pooled_gain",
             "pooled_ci_low", "pooled_ci_high", "passes_success_rule"]]
      .round(4).to_string(index=False))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable result.")


# 6. Plot the gain per model with 95% intervals
fig, ax = plt.subplots(figsize=(9, 4))
positions = np.arange(len(models))
added_groups = list(gains["added"].unique())
for k, (added, color) in enumerate(zip(added_groups, [BLUE, GREEN])):
    rows = gains[gains["added"] == added].set_index("model").loc[list(models)]
    offset = (k - (len(added_groups) - 1) / 2) * 0.15
    ax.errorbar(
        positions + offset, rows["pooled_gain"],
        yerr=[rows["pooled_gain"] - rows["pooled_ci_low"],
              rows["pooled_ci_high"] - rows["pooled_gain"]],
        fmt="o", capsize=3, color=color, label=f"Adding {added} features",
    )
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(MIN_GAIN_EV, color=RED, linestyle="--", linewidth=1,
           label=f"Success threshold ({MIN_GAIN_EV} eV)")
ax.set_xticks(positions, list(models))
ax.set_ylabel("Pooled MAE gain on grouped folds (eV)")
ax.set_title("Does the structure-feature gain depend on the model?")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison_gains.png", dpi=200)
plt.close(fig)


# 7. MAE dashboard: all rows and nonzero-gap rows
# Points are the mean over the five grouped folds; error bars are the
# standard deviation across folds.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
set_colors = [GRAY, BLUE, GREEN]
for ax, column, label in [
    (axes[0], "mae", "MAE, all test rows (eV)"),
    (axes[1], "mae_nonzero_gap", "MAE, nonzero-gap rows (eV)"),
]:
    summary = overall.groupby(["model", "feature_set"])[column].agg(
        ["mean", "std"]
    )
    for k, set_name in enumerate(feature_sets):
        offset = (k - (len(feature_sets) - 1) / 2) * 0.15
        rows = summary.xs(set_name, level="feature_set").loc[list(models)]
        ax.errorbar(positions + offset, rows["mean"], yerr=rows["std"],
                    fmt="o", capsize=3, color=set_colors[k], label=set_name)
    ax.set_xticks(positions, list(models), fontsize=9)
    ax.set_ylabel(label)
axes[0].legend(fontsize=8)
fig.suptitle(f"Grouped folds (mean ± std over {N_FOLDS} folds)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison_mae.png", dpi=200)
plt.close(fig)


# 8. Parity-plot dashboard on the first grouped fold (as in Lab07)
split_name, _, test_idx = folds[0]
fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
model_colors = [GOLD, BLUE, GREEN, GRAY]
lim = (0, max(y.max(), 1.0))
for ax, model_name, color in zip(axes, models, model_colors):
    res = results[(split_name, model_name, "Composition + density")]
    ax.scatter(y[test_idx], res["y_pred"], color=color, s=4, alpha=0.3,
               linewidths=0)
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("DFT (PBE) band gap (eV)")
    ax.set_ylabel("Predicted band gap (eV)")
    ax.set_title(f"{model_name}\nMAE = {res['mae']:.3f} eV | "
                 f"R² = {res['r2']:.3f}", fontsize=10)
fig.suptitle(f"Composition + density, {split_name}")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison_parity.png", dpi=200)
plt.close(fig)

# Model Comparison END

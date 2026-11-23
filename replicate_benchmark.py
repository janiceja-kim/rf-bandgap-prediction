"""Course Magpie + Random Forest band-gap baseline.

Run from the repository root. Set RF_BANDGAP_SMALL_RUN=1 for a 2,000-row check.
This follows the course labs: load data, build features, split, fit, evaluate.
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
from matminer.datasets import load_dataset
from matminer.featurizers.base import MultipleFeaturizer
from matminer.featurizers.composition import (
    ElementProperty, IonProperty, Stoichiometry, ValenceOrbital,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


# Baseline Implementation START
# This adapts the course's composition-descriptor + Random Forest approach.
# It does not reproduce Ward et al.'s dataset, model, or cross-validation.
# The 145 descriptors include 13 features beyond the 132-feature Magpie preset.

# 1. Settings and data cache
SEED = 42
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
ROW_LIMIT = None if FULL_RUN else 2000
N_JOBS = 1
TARGET = "gap pbe"
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")
RF_PARAMS = {
    "n_estimators": 100,
    "max_features": 0.33,
    "min_samples_leaf": 1,
    "random_state": SEED,
    "n_jobs": -1,
}
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
SPLITS_DIR.mkdir(exist_ok=True)

meta_path = DATA_DIR / "meta.pkl"
magpie_path = DATA_DIR / "magpie.pkl"
if meta_path.exists() and magpie_path.exists():
    meta = pd.read_pickle(meta_path).reset_index(drop=True)
    X_magpie = pd.read_pickle(magpie_path).reset_index(drop=True)
else:
    started = time.time()
    df = load_dataset("matbench_mp_gap").reset_index(drop=True)
    if ROW_LIMIT is not None:
        df = df.iloc[:ROW_LIMIT].copy()
    df["composition"] = df["structure"].map(lambda s: s.composition)
    df["formula"] = df["composition"].map(lambda c: c.reduced_formula)
    df["n_polymorphs"] = df["formula"].map(df["formula"].value_counts())
    df["is_polymorph"] = df["n_polymorphs"] > 1
    df["is_metal"] = df[TARGET].eq(0)  # Existing label means zero PBE gap.
    meta = df[[TARGET, "formula", "n_polymorphs",
               "is_polymorph", "is_metal"]].copy()
    meta.to_pickle(meta_path)

    magpie_featurizer = MultipleFeaturizer([
        ElementProperty.from_preset("magpie"),  # 132 descriptors
        Stoichiometry(),                         # 6
        ValenceOrbital(props=["frac"]),          # 4
        IonProperty(fast=True),                  # 3
    ])
    magpie_featurizer.set_n_jobs(N_JOBS)
    feature_names = magpie_featurizer.feature_labels()
    df_features = magpie_featurizer.featurize_dataframe(
        df[["composition"]].copy(), "composition",
        ignore_errors=True, pbar=True,
    )
    X_magpie = df_features[feature_names].apply(
        pd.to_numeric, errors="coerce",
    ).astype(float).reset_index(drop=True)
    X_magpie.to_pickle(magpie_path)
    print(f"Featurization took {(time.time() - started) / 60:.1f} min")

assert len(meta) == len(X_magpie)
assert X_magpie.shape[1] == 145
if ROW_LIMIT is not None:
    assert len(meta) == ROW_LIMIT

print("Rows:", len(meta), "| unique formulas:", meta["formula"].nunique())
print("Zero-gap rows:", int(meta["is_metal"].sum()))
print("Same-formula rows:", int(meta["is_polymorph"].sum()))
print("All-missing feature rows:", int(X_magpie.isna().all(axis=1).sum()))
print("Missing feature values:", int(X_magpie.isna().sum().sum()))
print(meta[TARGET].describe().round(3))


# 2. Fixed random 80/20 train/test split
split_path = SPLITS_DIR / f"random_n{len(meta)}.json"
if split_path.exists():
    split = json.loads(split_path.read_text())
    assert split["name"] == "random" and split["n_rows"] == len(meta)
    train_idx, test_idx = split["train"], split["test"]
else:
    train_idx, test_idx = train_test_split(
        np.arange(len(meta)), test_size=0.2, random_state=SEED,
        stratify=meta["is_metal"].to_numpy(),
    )
    train_idx = sorted(map(int, train_idx))
    test_idx = sorted(map(int, test_idx))
    split_path.write_text(json.dumps({
        "name": "random", "seed": SEED, "n_rows": len(meta),
        "train": train_idx, "test": test_idx,
    }))

train_idx = np.asarray(train_idx)
test_idx = np.asarray(test_idx)
assert len(train_idx) + len(test_idx) == len(meta)
assert not set(train_idx) & set(test_idx)
formula_seen = meta.iloc[test_idx]["formula"].isin(
    set(meta.iloc[train_idx]["formula"])
)
print("Train:", len(train_idx), "| test:", len(test_idx))
print("Test rows whose formula appears in training:", int(formula_seen.sum()))
print("Test rows with unseen formulas:", int((~formula_seen).sum()))


# 3. Fit the composition-only Random Forest
y = meta[TARGET]
baseline_model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(**RF_PARAMS),
)
baseline_model.fit(X_magpie.iloc[train_idx], y.iloc[train_idx])
y_pred = baseline_model.predict(X_magpie.iloc[test_idx])


# 4. Evaluate the held-out test set
y_test = y.iloc[test_idx].to_numpy()
baseline_metrics = {
    "MAE": float(mean_absolute_error(y_test, y_pred)),
    "RMSE": float(mean_squared_error(y_test, y_pred) ** 0.5),
    "R2": float(r2_score(y_test, y_pred)),
}
print(pd.DataFrame([baseline_metrics], index=["Magpie baseline"]).round(3))
print("Course reference: approximately 0.45 eV MAE")
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable benchmark result.")

pd.DataFrame({
    "row": test_idx,
    "formula": meta.iloc[test_idx]["formula"].to_numpy(),
    "y_true": y_test,
    "y_pred": y_pred,
}).to_csv(RESULTS_DIR / "baseline_random_predictions.csv", index=False)
(RESULTS_DIR / "baseline_random.json").write_text(json.dumps({
    "dataset": "matbench_mp_gap",
    "features": "145 composition descriptors",
    "model": "RandomForestRegressor",
    "params": RF_PARAMS,
    "seed": SEED,
    "n_rows": len(meta),
    "n_train": len(train_idx),
    "n_test": len(test_idx),
    "split": "random",
    "metrics": baseline_metrics,
}, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(y, bins=40, color="#002A5C", edgecolor="white")
axes[0].set(xlabel="DFT PBE band gap (eV)", ylabel="Number of entries",
            title="Band-gap distribution (histogram)")

upper = max(y_test.max(), y_pred.max()) * 1.02
axes[1].hexbin(y_test, y_pred, gridsize=35, bins="log", mincnt=1,
               cmap="Blues")
axes[1].plot([0, upper], [0, upper], "k--", linewidth=1)
axes[1].set(xlim=(0, upper), ylim=(0, upper),
            xlabel="True band gap (eV)", ylabel="Predicted band gap (eV)",
            title="Composition baseline parity plot (hexbin)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "baseline_diagnostics.png", dpi=200)
plt.close(fig)

# Baseline Implementation END
# The composition-only model's test predictions and metrics are fixed.

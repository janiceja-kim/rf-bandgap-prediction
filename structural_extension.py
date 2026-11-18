"""Structural extension for PBE band-gap prediction.

Run replicate_benchmark.py first. This script uses its saved split and Random
Forest settings, then tests density, volume per atom, and packing fraction.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matminer.datasets import load_dataset
from matminer.featurizers.structure import DensityFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupShuffleSplit, KFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import make_pipeline


# 1. Load the baseline data and saved test predictions
FULL_RUN = False                  # Match replicate_benchmark.py
RUN_IMPORTANCE = False            # Optional feature interpretation
RUN_TUNING = False                # Optional Bayesian optimization
N_JOBS = 1
TARGET = "gap pbe"
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")

meta = pd.read_pickle(DATA_DIR / "meta.pkl").reset_index(drop=True)
X_magpie = pd.read_pickle(DATA_DIR / "magpie.pkl").reset_index(drop=True)
baseline_path = RESULTS_DIR / "baseline_random.json"
prediction_path = RESULTS_DIR / "baseline_random_predictions.csv"
if not baseline_path.exists() or not prediction_path.exists():
    raise FileNotFoundError("Run replicate_benchmark.py first with matching FULL_RUN.")

baseline_record = json.loads(baseline_path.read_text())
baseline_predictions = pd.read_csv(prediction_path)
if "params" not in baseline_record:
    raise RuntimeError("Rerun replicate_benchmark.py to save its model settings.")
assert baseline_record["n_rows"] == len(meta)
assert baseline_record["split"] == "random"
assert len(X_magpie) == len(meta)
SEED = baseline_record["seed"]
RF_PARAMS = baseline_record["params"]
y = meta[TARGET]


# 2. Compute the three structural features, or reuse their cache
density_path = DATA_DIR / "density.pkl"
if density_path.exists():
    X_density = pd.read_pickle(density_path).reset_index(drop=True)
else:
    df = load_dataset("matbench_mp_gap").reset_index(drop=True)
    if not FULL_RUN:
        df = df.iloc[:2000].copy()
    formulas = df["structure"].map(lambda s: s.composition.reduced_formula)
    assert formulas.reset_index(drop=True).equals(meta["formula"])

    density_featurizer = DensityFeatures()
    density_featurizer.set_n_jobs(N_JOBS)
    feature_names = density_featurizer.feature_labels()
    df_features = density_featurizer.featurize_dataframe(
        df[["structure"]].copy(), "structure",
        ignore_errors=True, pbar=True,
    )
    X_density = df_features[feature_names].apply(
        pd.to_numeric, errors="coerce",
    ).astype(float).reset_index(drop=True)
    X_density.to_pickle(density_path)

assert len(X_density) == len(meta) and X_density.shape[1] == 3
X_combined = pd.concat([
    X_magpie.add_prefix("magpie__"),
    X_density.add_prefix("density__"),
], axis=1)
print("Structural features:", list(X_density.columns))
print("All-missing structural rows:", int(X_density.isna().all(axis=1).sum()))


# 3. Use the same random split; add a formula-grouped split
random_split = json.loads(
    (SPLITS_DIR / f"random_n{len(meta)}.json").read_text()
)
assert random_split["name"] == "random"
random_train = np.asarray(random_split["train"])
random_test = np.asarray(random_split["test"])
assert np.array_equal(baseline_predictions["row"].to_numpy(), random_test)
assert np.allclose(baseline_predictions["y_true"], y.iloc[random_test])

grouped_path = SPLITS_DIR / f"grouped_n{len(meta)}.json"
if grouped_path.exists():
    grouped_split = json.loads(grouped_path.read_text())
    assert grouped_split["name"] == "grouped"
    assert grouped_split["n_rows"] == len(meta)
    grouped_train = np.asarray(grouped_split["train"])
    grouped_test = np.asarray(grouped_split["test"])
else:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=SEED,
    )
    grouped_train, grouped_test = next(splitter.split(
        np.arange(len(meta)), groups=meta["formula"].to_numpy(),
    ))
    grouped_train = np.sort(grouped_train)
    grouped_test = np.sort(grouped_test)
    grouped_path.write_text(json.dumps({
        "name": "grouped", "seed": SEED, "n_rows": len(meta),
        "train": grouped_train.tolist(), "test": grouped_test.tolist(),
    }))

assert len(grouped_train) + len(grouped_test) == len(meta)
assert not set(grouped_train) & set(grouped_test)
assert not set(meta.iloc[grouped_train]["formula"]) & set(
    meta.iloc[grouped_test]["formula"]
)
for split_name, train_idx, test_idx in [
    ("random", random_train, random_test),
    ("grouped", grouped_train, grouped_test),
]:
    seen = meta.iloc[test_idx]["formula"].isin(
        set(meta.iloc[train_idx]["formula"])
    )
    print(split_name, "| train:", len(train_idx), "| test:", len(test_idx),
          "| test formulas seen in training:", int(seen.sum()))


# 4. Fit models on each split and compare held-out predictions
feature_sets = {
    "Magpie baseline": X_magpie,
    "Density only": X_density,
    "Magpie + density": X_combined,
}
overall_rows = []
same_formula_rows = []
random_predictions = {}

for split_name, train_idx, test_idx in [
    ("random", random_train, random_test),
    ("grouped", grouped_train, grouped_test),
]:
    y_test = y.iloc[test_idx].to_numpy()
    train_formulas = set(meta.iloc[train_idx]["formula"])

    for model_name, X in feature_sets.items():
        if split_name == "random" and model_name == "Magpie baseline":
            y_pred = baseline_predictions["y_pred"].to_numpy()
            metrics = baseline_record["metrics"]
        else:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(**RF_PARAMS),
            )
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred = model.predict(X.iloc[test_idx])
            metrics = {
                "MAE": float(mean_absolute_error(y_test, y_pred)),
                "RMSE": float(mean_squared_error(y_test, y_pred) ** 0.5),
                "R2": float(r2_score(y_test, y_pred)),
            }

        overall_rows.append({
            "split": split_name, "model": model_name,
            "n_train": len(train_idx), "n_test": len(test_idx), **metrics,
        })
        if split_name == "random":
            random_predictions[model_name] = y_pred

        # Same-formula MAE, pairwise ranking, and within-formula spread.
        test_table = meta.iloc[test_idx][["formula", "is_polymorph"]].copy()
        test_table["y_true"] = y_test
        test_table["y_pred"] = y_pred
        test_table["seen_in_train"] = test_table["formula"].isin(train_formulas)
        poly = test_table[test_table["is_polymorph"]]
        single = test_table[~test_table["is_polymorph"]]
        seen_poly = poly[poly["seen_in_train"]]
        unseen_poly = poly[~poly["seen_in_train"]]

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
            pair_scores.extend(np.where(
                pred_sign == 0, 0.5, true_sign == pred_sign,
            ))

        spread = test_table.groupby("formula").filter(
            lambda group: len(group) > 1
        ).groupby("formula")
        same_formula_rows.append({
            "split": split_name,
            "model": model_name,
            "MAE_same_formula": mean_absolute_error(
                poly["y_true"], poly["y_pred"]
            ) if len(poly) else np.nan,
            "MAE_single_entry": mean_absolute_error(
                single["y_true"], single["y_pred"]
            ) if len(single) else np.nan,
            "MAE_poly_seen": mean_absolute_error(
                seen_poly["y_true"], seen_poly["y_pred"]
            ) if len(seen_poly) else np.nan,
            "MAE_poly_unseen": mean_absolute_error(
                unseen_poly["y_true"], unseen_poly["y_pred"]
            ) if len(unseen_poly) else np.nan,
            "rank_acc": float(np.mean(pair_scores)) if pair_scores else np.nan,
            "n_pairs": len(pair_scores),
            "n_rank_formulas": rank_formulas,
            "true_spread": float(spread["y_true"].std().mean()),
            "pred_spread": float(spread["y_pred"].std().mean()),
            "n_spread_formulas": spread.ngroups,
        })

overall = pd.DataFrame(overall_rows)
same_formula = pd.DataFrame(same_formula_rows)
overall.to_csv(RESULTS_DIR / "extension_overall.csv", index=False)
same_formula.to_csv(RESULTS_DIR / "extension_same_formula.csv", index=False)
print("\nOverall results (eV):")
print(overall.round(3).to_string(index=False))
print("\nSame-formula results:")
print(same_formula.round(3).to_string(index=False))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable result.")


# 5. Plot the baseline and structural model on the same random test rows
truth = y.iloc[random_test].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, model_name in zip(
    axes, ["Magpie baseline", "Magpie + density"],
):
    predicted = random_predictions[model_name]
    upper = max(truth.max(), predicted.max()) * 1.02
    ax.hexbin(truth, predicted, gridsize=45, bins="log",
              mincnt=1, cmap="Blues")
    ax.plot([0, upper], [0, upper], "--", color="gray")
    ax.set(xlim=(0, upper), ylim=(0, upper),
           xlabel="DFT PBE band gap (eV)",
           ylabel="Predicted band gap (eV)", title=model_name)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "random_split_parity.png", dpi=200)
plt.close(fig)


# 6. Optional: permutation importance on a validation slice of training data
if RUN_IMPORTANCE:
    fit_idx, val_idx = train_test_split(
        random_train, test_size=0.2, random_state=SEED,
    )
    rng = np.random.default_rng(SEED)
    val_idx = rng.choice(val_idx, size=min(5000, len(val_idx)), replace=False)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(**RF_PARAMS),
    )
    model.fit(X_combined.iloc[fit_idx], y.iloc[fit_idx])
    importance = permutation_importance(
        model, X_combined.iloc[val_idx], y.iloc[val_idx],
        scoring="neg_mean_absolute_error", n_repeats=5,
        random_state=SEED, n_jobs=1,
    )
    importance_table = pd.DataFrame({
        "feature": X_combined.columns,
        "MAE_increase_when_shuffled": importance.importances_mean,
        "std": importance.importances_std,
    }).sort_values("MAE_increase_when_shuffled", ascending=False)
    importance_table.to_csv(
        RESULTS_DIR / "feature_importance.csv", index=False,
    )
    print(importance_table[
        importance_table["feature"].str.startswith("density__")
    ].to_string(index=False))


# 7. Optional: tune both compared models using training-only cross-validation
if RUN_TUNING:
    import optuna

    tuned_rows = []
    for model_name, X in [
        ("Magpie baseline", X_magpie),
        ("Magpie + density", X_combined),
    ]:
        rng = np.random.default_rng(SEED)
        subset = rng.choice(
            random_train, size=min(20000, len(random_train)), replace=False,
        )
        X_sub = X.iloc[subset]
        y_sub = y.iloc[subset]
        cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 100, 500, step=50,
                ),
                "max_depth": trial.suggest_categorical(
                    "max_depth", [None, 20, 40, 60],
                ),
                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 1, 10,
                ),
                "max_features": trial.suggest_float(
                    "max_features", 0.1, 1.0,
                ),
            }
            forest = RandomForestRegressor(
                **params, random_state=SEED, n_jobs=-1,
            )
            pipeline = make_pipeline(SimpleImputer(strategy="median"), forest)
            scores = cross_val_score(
                pipeline, X_sub, y_sub, cv=cv,
                scoring="neg_mean_absolute_error", n_jobs=1,
            )
            return -scores.mean()

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )
        study.enqueue_trial({
            "n_estimators": 100, "max_depth": None,
            "min_samples_leaf": 1, "max_features": 0.33,
        })
        study.optimize(objective, n_trials=30)

        tuned_params = {**RF_PARAMS, **study.best_params}
        tuned_model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(**tuned_params),
        )
        tuned_model.fit(X.iloc[random_train], y.iloc[random_train])
        tuned_pred = tuned_model.predict(X.iloc[random_test])
        tuned_rows.append({
            "model": model_name,
            "MAE": mean_absolute_error(y.iloc[random_test], tuned_pred),
            "RMSE": mean_squared_error(
                y.iloc[random_test], tuned_pred,
            ) ** 0.5,
            "R2": r2_score(y.iloc[random_test], tuned_pred),
            "default_cv_mae": study.trials[0].value,
            "best_cv_mae": study.best_value,
        })
        label = "magpie" if model_name == "Magpie baseline" else "magpie_density"
        (RESULTS_DIR / f"tuning_{label}.json").write_text(json.dumps({
            "best_params": study.best_params,
            "default_cv_mae": study.trials[0].value,
            "best_cv_mae": study.best_value,
            "n_tuning_rows": len(subset),
            "folds": 5,
            "trials": 30,
        }, indent=2))

    tuned = pd.DataFrame(tuned_rows)
    tuned.to_csv(RESULTS_DIR / "tuned_overall.csv", index=False)
    print("\nTuned random-split results:")
    print(tuned.round(3).to_string(index=False))

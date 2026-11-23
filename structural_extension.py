"""Structural extension for PBE band-gap prediction.

Run replicate_benchmark.py first. This script uses its saved split and Random
Forest settings, then tests density, volume per atom, and packing fraction.
"""

from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matminer.datasets import load_dataset
from matminer.featurizers.structure import DensityFeatures
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, GroupShuffleSplit, KFold, train_test_split,
)
from sklearn.pipeline import make_pipeline


# Our Model Extension START
# Add density, volume per atom, and packing fraction to the course baseline.
# Compare feature sets on matched test rows and a formula-grouped split.

# 1. Load the baseline data and saved test predictions
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
RUN_IMPORTANCE = True
RUN_TUNING = True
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
    raise FileNotFoundError(
        "Run replicate_benchmark.py first with the same RF_BANDGAP_SMALL_RUN setting."
    )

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
    X_magpie.add_prefix("composition__"),
    X_density.add_prefix("structure__"),
], axis=1)
print("Structural features:", list(X_density.columns))
print("Missing structural values:", int(X_density.isna().sum().sum()))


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
          "| test rows with formulas seen in training:", int(seen.sum()))


# 4. Fit models on each split and compare held-out predictions
feature_sets = {
    "Composition only": X_magpie,
    "Density only": X_density,
    "Composition + density": X_combined,
}
overall_rows = []
same_formula_rows = []
random_predictions = {}
group_predictions = {}

for split_name, train_idx, test_idx in [
    ("random", random_train, random_test),
    ("grouped", grouped_train, grouped_test),
]:
    y_test = y.iloc[test_idx].to_numpy()
    train_formulas = set(meta.iloc[train_idx]["formula"])

    for model_name, X in feature_sets.items():
        if split_name == "random" and model_name == "Composition only":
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
        else:
            group_predictions[model_name] = y_pred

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
            "n_repeated_test": len(poly),
            "MAE_repeated": mean_absolute_error(
                poly["y_true"], poly["y_pred"]
            ) if len(poly) else np.nan,
            "MAE_single": mean_absolute_error(
                single["y_true"], single["y_pred"]
            ) if len(single) else np.nan,
            "n_seen_repeated": len(seen_poly),
            "MAE_seen_repeated": mean_absolute_error(
                seen_poly["y_true"], seen_poly["y_pred"]
            ) if len(seen_poly) else np.nan,
            "n_unseen_repeated": len(unseen_poly),
            "MAE_unseen_repeated": mean_absolute_error(
                unseen_poly["y_true"], unseen_poly["y_pred"]
            ) if len(unseen_poly) else np.nan,
            "pair_ranking_accuracy": float(np.mean(pair_scores)) if pair_scores else np.nan,
            "n_eligible_pairs": len(pair_scores),
            "n_pair_formulas": rank_formulas,
            "true_spread": float(spread["y_true"].std().mean()),
            "predicted_spread": float(spread["y_pred"].std().mean()),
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


# 5. Plot the notebook's model comparisons and error subsets.
truth = y.iloc[random_test].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, model_name in zip(
    axes, ["Composition only", "Composition + density"],
):
    predicted = random_predictions[model_name]
    upper = max(truth.max(), predicted.max()) * 1.02
    ax.hexbin(truth, predicted, gridsize=35, bins="log", mincnt=1,
              cmap="Blues")
    ax.plot([0, upper], [0, upper], "k--", linewidth=1)
    ax.set(xlim=(0, upper), ylim=(0, upper),
           xlabel="DFT PBE band gap (eV)",
           ylabel="Predicted band gap (eV)",
           title=f"{model_name} parity plot (hexbin)")
fig.suptitle("Random split — parity plots on the same test entries")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "random_split_parity.png", dpi=200)
plt.close(fig)

mae_table = overall.pivot(index="split", columns="model", values="MAE")
mae_table = mae_table.loc[
    ["grouped", "random"],
    ["Composition only", "Density only", "Composition + density"],
]
ax = mae_table.plot.bar(figsize=(9, 4),
                        color=["#002A5C", "#999999", "#E8A400"], rot=0)
ax.set(xlabel="", ylabel="Mean absolute error (eV)",
       title="Feature-set comparison on held-out test entries (grouped bar chart)")
ax.legend(title="Features")
fig = ax.get_figure()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "overall_mae_bar.png", dpi=200)
plt.close(fig)
print("MAE improvement from adding structural features:")
print((mae_table["Composition only"] -
       mae_table["Composition + density"]).round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, model_name, color in zip(
    axes, ["Composition only", "Composition + density"],
    ["#002A5C", "#E8A400"],
):
    absolute_error = np.abs(truth - random_predictions[model_name])
    ax.scatter(truth, absolute_error, s=18, alpha=0.45, color=color)
    ax.set(xlabel="True DFT PBE band gap (eV)",
           title=f"{model_name} absolute-error scatter plot")
    ax.grid(alpha=0.2)
axes[0].set_ylabel("Absolute prediction error (eV)")
fig.suptitle("Random split — absolute error versus true band gap")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "random_absolute_error.png", dpi=200)
plt.close(fig)

subset_rows = []
for model_name in ["Composition only", "Composition + density"]:
    predicted = random_predictions[model_name]
    for subset_name, mask in [
        ("Zero gap", truth == 0),
        ("Nonzero gap", truth != 0),
    ]:
        subset_rows.append({
            "model": model_name, "subset": subset_name,
            "n_test": int(mask.sum()),
            "MAE": float(mean_absolute_error(truth[mask], predicted[mask])),
        })
gap_subsets = pd.DataFrame(subset_rows)
gap_subsets.to_csv(RESULTS_DIR / "random_gap_subsets.csv", index=False)
ax = gap_subsets.pivot(index="subset", columns="model", values="MAE")[
    ["Composition only", "Composition + density"]
].plot.bar(figsize=(7, 4), color=["#002A5C", "#E8A400"], rot=0)
ax.set(xlabel="", ylabel="Mean absolute error (eV)",
       title="MAE by gap category (grouped bar chart)")
ax.legend(title="Model")
fig = ax.get_figure()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "random_gap_category_mae.png", dpi=200)
plt.close(fig)

repeated_mask = meta.iloc[random_test]["is_polymorph"].to_numpy()
subset_rows = []
for model_name in ["Composition only", "Composition + density"]:
    predicted = random_predictions[model_name]
    for subset_name, mask in [
        ("Repeated formula", repeated_mask),
        ("Single-entry formula", ~repeated_mask),
    ]:
        subset_rows.append({
            "model": model_name, "subset": subset_name,
            "n_test": int(mask.sum()),
            "MAE": float(mean_absolute_error(truth[mask], predicted[mask])),
        })
formula_subsets = pd.DataFrame(subset_rows)
formula_subsets.to_csv(RESULTS_DIR / "random_formula_subsets.csv", index=False)
ax = formula_subsets.pivot(index="subset", columns="model", values="MAE")[
    ["Composition only", "Composition + density"]
].plot.bar(figsize=(8, 4), color=["#002A5C", "#E8A400"], rot=0)
ax.set(xlabel="", ylabel="Mean absolute error (eV)",
       title="MAE by formula frequency (grouped bar chart)")
ax.legend(title="Model", loc="upper left")
fig = ax.get_figure()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "random_formula_frequency_mae.png", dpi=200)
plt.close(fig)


# 6. Permutation importance on a validation slice of training data.
if RUN_IMPORTANCE:
    fit_idx, val_idx = train_test_split(
        random_train, test_size=0.2, random_state=SEED,
        stratify=meta.iloc[random_train]["is_metal"],
    )
    rng = np.random.default_rng(SEED)
    fit_idx = np.sort(rng.choice(
        fit_idx, size=min(20000, len(fit_idx)), replace=False,
    ))
    val_idx = np.sort(rng.choice(
        val_idx, size=min(1000, len(val_idx)), replace=False,
    ))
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
        "MAE_increase_eV": importance.importances_mean,
        "std_eV": importance.importances_std,
    }).sort_values("MAE_increase_eV", ascending=False).reset_index(drop=True)
    importance_table["rank"] = np.arange(1, len(importance_table) + 1)
    importance_table.to_csv(
        RESULTS_DIR / "feature_importance.csv", index=False,
    )
    structural_importance = importance_table[
        importance_table["feature"].str.startswith("structure__")
    ]
    print("Structural-feature ranks among all 148 features:")
    print(structural_importance.round(4).to_string(index=False))

    plot_table = pd.concat([
        importance_table.head(12), structural_importance,
    ]).drop_duplicates("feature").sort_values("MAE_increase_eV")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(
        plot_table["feature"], plot_table["MAE_increase_eV"],
        xerr=plot_table["std_eV"],
        color=[
            "#E8A400" if name.startswith("structure__") else "#002A5C"
            for name in plot_table["feature"]
        ],
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="Increase in validation MAE when shuffled (eV)",
           title="Feature importance (permutation-importance bar chart)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)


# 7. Five-fold GridSearchCV on a training subset, as in the Colab notebook.
if RUN_TUNING:
    param_grid = {
        "randomforestregressor__n_estimators": [100, 200],
        "randomforestregressor__max_depth": [None, 30],
        "randomforestregressor__min_samples_leaf": [1, 3],
    }
    rng = np.random.default_rng(SEED)
    tune_idx = np.sort(rng.choice(
        random_train, size=min(20000, len(random_train)), replace=False,
    ))
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    tuned_rows = []
    tuned_predictions = pd.DataFrame({
        "row": random_test,
        "formula": meta.iloc[random_test]["formula"].to_numpy(),
        "y_true": y.iloc[random_test].to_numpy(),
    })
    tuning_details = {}

    for model_name, X in [
        ("Composition only", X_magpie),
        ("Composition + density", X_combined),
    ]:
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                max_features=RF_PARAMS["max_features"],
                random_state=SEED, n_jobs=1,
            ),
        )
        search = GridSearchCV(
            estimator=pipeline, param_grid=param_grid,
            scoring="neg_mean_absolute_error", cv=cv,
            n_jobs=2, refit=True,
        )
        search.fit(X.iloc[tune_idx], y.iloc[tune_idx])

        tuned_model = clone(search.best_estimator_)
        tuned_model.set_params(randomforestregressor__n_jobs=-1)
        tuned_model.fit(X.iloc[random_train], y.iloc[random_train])
        tuned_pred = tuned_model.predict(X.iloc[random_test])
        tuned_predictions[model_name] = tuned_pred
        tuned_rows.append({
            "model": model_name,
            "n_cv_rows": len(tune_idx),
            "best_CV_MAE": -search.best_score_,
            "test_MAE": mean_absolute_error(y.iloc[random_test], tuned_pred),
            "test_RMSE": mean_squared_error(
                y.iloc[random_test], tuned_pred,
            ) ** 0.5,
            "test_R2": r2_score(y.iloc[random_test], tuned_pred),
            "best_parameters": str(search.best_params_),
        })
        tuning_details[model_name] = {
            "best_parameters": search.best_params_,
            "best_CV_MAE": -search.best_score_,
            "n_cv_rows": len(tune_idx), "folds": 5,
            "n_candidates": len(search.cv_results_["params"]),
        }
        print(model_name, "best parameters:", search.best_params_)

    tuned = pd.DataFrame(tuned_rows)
    tuned.to_csv(RESULTS_DIR / "tuned_random.csv", index=False)
    tuned_predictions.to_csv(
        RESULTS_DIR / "tuned_random_predictions.csv", index=False,
    )
    (RESULTS_DIR / "tuning_details.json").write_text(
        json.dumps(tuning_details, indent=2),
    )
    print("\nTuned random-split results:")
    print(tuned.round(4).to_string(index=False))

# Our Model Extension END

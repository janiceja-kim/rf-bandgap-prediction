"""Geometry-feature extension for PBE band-gap prediction.

Not used in the final model or the report results. This was the team's
initial direction, and it showed that the geometry features gave almost
no improvement (report Section 1.3).

Run replicate_benchmark.py, structural_extension.py, and grouped_folds.py
first, from the repository root, with the same RF_BANDGAP_SMALL_RUN setting.
This script adds coordination, bond-length variation, and symmetry features
("geometry"), then compares feature sets with the same Random Forest on the
random split and the five formula-grouped folds.
"""

from pathlib import Path
import json
import multiprocessing
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matminer.datasets import load_dataset
from matminer.featurizers.base import MultipleFeaturizer
from matminer.featurizers.site import CoordinationNumber
from matminer.featurizers.structure import (
    GlobalSymmetryFeatures, SiteStatsFingerprint, StructuralHeterogeneity,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

from evaluation_helpers import (
    paired_bootstrap, same_formula_metrics, within_formula_headroom,
)


# Geometry Extension START
# Density, volume per atom, and packing fraction only describe cell volume.
# Test whether each atom's surroundings and the crystal's symmetry help.

# 1. Settings and cached data
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
N_JOBS = os.cpu_count()  # Cores for the structure featurizers.
# Assumption: featurizer workers start with "fork", as on Linux and Colab.
# macOS defaults to "spawn", which re-runs this whole script in each worker.
multiprocessing.set_start_method("fork", force=True)
CHUNK_SIZE = 5000        # Rows featurized between cache saves.
N_FOLDS = 5
TARGET = "gap pbe"
MIN_GAIN_EV = 0.01       # Success rule: minimum meaningful MAE gain.
MIN_POSITIVE_FOLDS = 4   # Success rule: gain > 0 in at least 4 of 5 folds.
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")
# Test predictions are shared with model_comparison.py, which reuses the
# Random Forest fits instead of refitting them.
PRED_DIR = DATA_DIR / "model_comparison_predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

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


# 2. Featurize structures in chunks, saving each chunk as it finishes
structures = None


def featurize_in_chunks(featurizer, cache_name):
    """Return one feature table for all rows, resuming from saved chunks."""
    global structures
    cache_path = DATA_DIR / f"{cache_name}.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path).reset_index(drop=True)
    if structures is None:
        structures = load_dataset("matbench_mp_gap").reset_index(
            drop=True
        )["structure"].iloc[:len(meta)]
        assert structures.map(
            lambda s: s.composition.reduced_formula
        ).reset_index(drop=True).equals(meta["formula"])

    featurizer.set_n_jobs(N_JOBS)
    names = featurizer.feature_labels()
    parts_dir = DATA_DIR / f"{cache_name}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for start in range(0, len(meta), CHUNK_SIZE):
        part_path = parts_dir / f"rows_{start:06d}.pkl"
        if part_path.exists():
            continue  # Finished in an earlier, interrupted run.
        part = featurizer.featurize_dataframe(
            structures.iloc[start:start + CHUNK_SIZE].to_frame(),
            "structure", ignore_errors=True, pbar=False,
        )
        part[names].to_pickle(part_path)
        print(f"{cache_name}: {min(start + CHUNK_SIZE, len(meta)):,} of "
              f"{len(meta):,} rows ({(time.time() - started) / 60:.1f} min)")

    table = pd.concat([
        pd.read_pickle(path) for path in sorted(parts_dir.glob("rows_*.pkl"))
    ]).sort_index()
    assert np.array_equal(table.index, np.arange(len(meta)))
    table = table.apply(pd.to_numeric, errors="coerce").astype(float)
    # Some heterogeneity statistics can be infinite; treat them as missing.
    table = table.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    table.to_pickle(cache_path)
    return table


# 3. Compute the local-environment features (13)
# Assumption: coordination numbers come from MinimumDistanceNN, which
# counts neighbors within 10% of the nearest-neighbor distance. VoronoiNN
# is more precise for distorted sites but took about 4 s per structure
# (over 100 h for 106k rows), against 0.02 s here.
# Assumption: MaximumPackingEfficiency is left out. It is another
# packing/volume measure, like the density features already used.
X_local = featurize_in_chunks(MultipleFeaturizer([
    SiteStatsFingerprint(
        CoordinationNumber.from_preset("MinimumDistanceNN"),
        stats=("mean", "std_dev", "minimum", "maximum"),
    ),                             # Coordination number per site, 4.
    StructuralHeterogeneity(),     # Bond-length variation, 9.
]), "local")
assert X_local.shape == (len(meta), 13)


# 4. Compute the symmetry features (4)
# Assumption: symmetry uses matminer's default tolerance. Space group and
# crystal system are integer codes; tree models split on them directly.
X_symmetry = featurize_in_chunks(GlobalSymmetryFeatures(desired_features=[
    "spacegroup_num", "crystal_system_int",
    "is_centrosymmetric", "n_symmetry_ops",
]), "symmetry")
assert X_symmetry.shape == (len(meta), 4)

X_geometry = pd.concat([X_local, X_symmetry], axis=1)
print("Geometry features:", list(X_geometry.columns))
print("Missing values per feature:")
print(X_geometry.isna().sum().to_string())


# 5. Check that geometry features tell same-formula entries apart
repeated = meta[meta["is_polymorph"]]
duplicate_geometry = X_geometry.loc[repeated.index].round(6).astype(str).assign(
    formula=repeated["formula"]
).duplicated(keep=False)
duplicate_vpa = X_density.loc[repeated.index, ["vpa"]].round(6).assign(
    formula=repeated["formula"]
).duplicated(keep=False)
print("Same-formula entries with a duplicate geometry vector:",
      f"{duplicate_geometry.mean():.3f}",
      "| duplicate volume per atom:", f"{duplicate_vpa.mean():.3f}")


# 6. Load the random split and the five grouped folds
evaluations = []
random_split = json.loads(
    (SPLITS_DIR / f"random_n{len(meta)}.json").read_text()
)
evaluations.append(("random", np.asarray(random_split["train"]),
                    np.asarray(random_split["test"])))
for fold in range(N_FOLDS):
    fold_split = json.loads(
        (SPLITS_DIR / f"grouped_fold{fold}_n{len(meta)}.json").read_text()
    )
    evaluations.append((f"grouped_fold{fold}",
                        np.asarray(fold_split["train"]),
                        np.asarray(fold_split["test"])))
for name, train_idx, test_idx in evaluations:
    assert not set(train_idx) & set(test_idx)
    if name.startswith("grouped"):
        assert not set(meta.iloc[train_idx]["formula"]) & set(
            meta.iloc[test_idx]["formula"]
        )
    print(name, "| train:", len(train_idx), "| test:", len(test_idx))


# 7. Fit the same Random Forest on each feature set
feature_sets = {
    "Composition only": X_magpie.add_prefix("composition__"),
    "Composition + density": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_density.add_prefix("structure__"),
    ], axis=1),
    "Composition + density + geometry": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_density.add_prefix("structure__"),
        X_geometry.add_prefix("geometry__"),
    ], axis=1),
}
REFERENCE = "Composition + density"   # Current best feature set.
NEW = "Composition + density + geometry"
BASELINE = "Composition only"


def prediction_path(split_name, model_name, set_name):
    """File name shared with model_comparison.py for one model's fit."""
    return PRED_DIR / (
        f"{split_name}__{model_name}__{set_name}.npy"
        .replace(" ", "_").replace("+", "plus")
        .replace("(", "").replace(")", "")
    )


results = {}
for split_name, train_idx, test_idx in evaluations:
    y_test = y[test_idx]
    train_formulas = set(meta.iloc[train_idx]["formula"])
    test_table = meta.iloc[test_idx][["formula", "is_polymorph"]].copy()
    test_table["y_true"] = y_test
    test_table["seen_in_train"] = test_table["formula"].isin(train_formulas)
    unseen = ~test_table["seen_in_train"].to_numpy()

    for set_name, X in feature_sets.items():
        pred_path = prediction_path(split_name, "Random Forest", set_name)
        if pred_path.exists():
            y_pred = np.load(pred_path)
        else:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(**RF_PARAMS),
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            y_pred = model.predict(X.iloc[test_idx])
            np.save(pred_path, y_pred)
        # Theory check: forest predictions average training gaps, so >= 0.
        assert y_pred.min() >= 0

        test_table["y_pred"] = y_pred
        results[(split_name, set_name)] = {
            "y_pred": y_pred,
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
            "r2": r2_score(y_test, y_pred),
            "mae_zero_gap": mean_absolute_error(
                y_test[y_test == 0], y_pred[y_test == 0]),
            "mae_nonzero_gap": mean_absolute_error(
                y_test[y_test != 0], y_pred[y_test != 0]),
            "mae_unseen_formula": mean_absolute_error(
                y_test[unseen], y_pred[unseen]) if unseen.any() else np.nan,
            **same_formula_metrics(test_table),
            **within_formula_headroom(
                test_table["formula"], y_test,
                results[(split_name, BASELINE)]["y_pred"], y_pred,
            ),
        }
    print("Finished", split_name)

overall = pd.DataFrame([
    {"split": split_name, "model": set_name,
     **{key: value for key, value in res.items() if key != "y_pred"}}
    for (split_name, set_name), res in results.items()
])
overall.to_csv(RESULTS_DIR / "geometry_extension.csv", index=False)
print("\nMAE by split and feature set (eV):")
print(overall.pivot(index="split", columns="model", values="mae")[
    list(feature_sets)
].round(4).to_string())


# 8. Paired gains and the success rule
gain_rows = []
for split_name, _, test_idx in evaluations:
    gain_rows.append({
        "split": split_name,
        **paired_bootstrap(y[test_idx],
                           results[(split_name, REFERENCE)]["y_pred"],
                           results[(split_name, NEW)]["y_pred"]),
    })
gains = pd.DataFrame(gain_rows)
gains.to_csv(RESULTS_DIR / "geometry_gains.csv", index=False)
print(f"\nGain of {NEW} over {REFERENCE} (positive = geometry helps):")
print(gains.round(4).to_string(index=False))

# Pool the five grouped folds: every row is tested exactly once.
grouped_names = [name for name, _, _ in evaluations
                 if name.startswith("grouped")]
pooled_test = np.concatenate([test_idx for name, _, test_idx in evaluations
                              if name.startswith("grouped")])
fold_gains = gains[gains["split"].isin(grouped_names)]["gain"]
pooled = paired_bootstrap(
    y[pooled_test],
    np.concatenate([results[(name, REFERENCE)]["y_pred"]
                    for name in grouped_names]),
    np.concatenate([results[(name, NEW)]["y_pred"]
                    for name in grouped_names]),
)
success = pd.DataFrame([{
    "mean_fold_gain": fold_gains.mean(),
    "positive_folds": int((fold_gains > 0).sum()),
    **{f"pooled_{key}": value for key, value in pooled.items()},
    "passes_success_rule": bool(
        pooled["gain"] >= MIN_GAIN_EV
        and (fold_gains > 0).sum() >= MIN_POSITIVE_FOLDS
        and pooled["ci_low"] > 0
    ),
}])
success.to_csv(RESULTS_DIR / "geometry_success.csv", index=False)
print(f"\nSuccess rule on grouped folds (gain >= {MIN_GAIN_EV} eV, "
      f">= {MIN_POSITIVE_FOLDS}/{N_FOLDS} positive folds, CI > 0):")
print(success.round(4).to_string(index=False))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable result.")


# 9. Plot the paired gain for each split
fig, ax = plt.subplots(figsize=(9, 4))
positions = np.arange(len(gains))
ax.errorbar(
    positions, gains["gain"],
    yerr=[gains["gain"] - gains["ci_low"], gains["ci_high"] - gains["gain"]],
    fmt="o", capsize=3, color=GREEN, label="Adding geometry features",
)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(MIN_GAIN_EV, color=RED, linestyle="--", linewidth=1,
           label=f"Success threshold ({MIN_GAIN_EV} eV)")
ax.set_xticks(positions, gains["split"], rotation=20)
ax.set_ylabel(f"MAE gain over {REFERENCE} (eV)")
ax.set_title("Geometry features: paired MAE gain with 95% CI")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "geometry_gains.png", dpi=200)
plt.close(fig)


# 10. Plot MAE, nonzero-gap MAE, and same-formula ranking on grouped folds
metric_columns = ["mae", "mae_nonzero_gap", "pair_ranking_accuracy"]
grouped_overall = overall[overall["split"].isin(grouped_names)]
fold_mean = grouped_overall.groupby("model")[metric_columns].mean().loc[
    list(feature_sets)
]
fold_std = grouped_overall.groupby("model")[metric_columns].std().loc[
    list(feature_sets)
]
print("\nGrouped-fold mean of the tracked metrics:")
print(fold_mean.round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
set_colors = [GRAY, BLUE, GREEN]
positions = np.arange(len(feature_sets))
for ax, column, label in [
    (axes[0], "mae", "MAE, all test rows (eV)"),
    (axes[1], "mae_nonzero_gap", "MAE, nonzero-gap rows (eV)"),
    (axes[2], "pair_ranking_accuracy", "Same-formula pair-ranking accuracy"),
]:
    # Points, not bars: the differences are small, so bars would
    # exaggerate them on a zoomed axis.
    for k, set_name in enumerate(feature_sets):
        ax.errorbar(positions[k], fold_mean.loc[set_name, column],
                    yerr=fold_std.loc[set_name, column], fmt="o",
                    capsize=3, color=set_colors[k])
    ax.set_xticks(positions,
                  [name.replace(" + ", "\n+ ") for name in feature_sets],
                  fontsize=8)
    ax.set_xlim(-0.5, len(feature_sets) - 0.5)
    ax.set_ylabel(label)
axes[2].axhline(0.5, color=RED, linestyle="--", linewidth=1,
                label="Coin flip (0.5)")
axes[2].legend(fontsize=8)
fig.suptitle(f"Grouped folds (mean ± std over {N_FOLDS} folds)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "geometry_metrics.png", dpi=200)
plt.close(fig)

# Geometry Extension END

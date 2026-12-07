"""Local-structure extension for PBE band-gap prediction.

Run replicate_benchmark.py, structural_extension.py, and grouped_folds.py
first, from the repository root, with the same RF_BANDGAP_SMALL_RUN setting.
This script adds local coordination and bond-length variation
descriptors, then compares feature sets with the same Random Forest on the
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
    SiteStatsFingerprint, StructuralHeterogeneity,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

from evaluation_helpers import (
    paired_bootstrap, same_formula_metrics, within_formula_headroom,
)


# Local Structure Extension START
# Density, volume per atom, and packing fraction only describe cell volume
# for entries that share a formula. Test whether descriptors of each atom's
# neighborhood separate polymorphs and help formulas unseen in training.

# 1. Settings and cached data
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
N_JOBS = os.cpu_count()  # Cores for the local featurizers.
# Assumption: featurizer workers start with "fork", as on Linux and Colab.
# macOS defaults to "spawn", which re-runs this whole script in each worker.
multiprocessing.set_start_method("fork", force=True)
CHUNK_SIZE = 5000        # Rows featurized between cache saves.
N_FOLDS = 5
TARGET = "gap pbe"
MIN_GAIN_EV = 0.01      # Success rule: minimum meaningful MAE gain.
MIN_POSITIVE_FOLDS = 4  # Success rule: gain > 0 in at least 4 of 5 folds.
# Assumption: all rows are featurized. Set SUBSET_SIZE (e.g. 20000) if the
# 2,000-row timing check shows that 106k structures are impractical; every
# feature set is then compared on the same subset rows.
SUBSET_SIZE = None
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")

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


# 2. Choose the rows to featurize
if SUBSET_SIZE is None or SUBSET_SIZE >= len(meta):
    use_row = np.ones(len(meta), dtype=bool)
else:
    # Assumption: the subset is stratified by zero gap and by repeated vs
    # single-entry formula, so both hard cases keep their proportions.
    strata = (meta["is_metal"].astype(int) * 2
              + meta["is_polymorph"].astype(int))
    rng = np.random.default_rng(SEED)
    chosen = []
    for _, rows in meta.groupby(strata).groups.items():
        n_take = round(SUBSET_SIZE * len(rows) / len(meta))
        chosen.extend(rng.choice(np.asarray(rows), size=n_take,
                                 replace=False))
    use_row = np.zeros(len(meta), dtype=bool)
    use_row[chosen] = True
print("Rows used:", int(use_row.sum()), "of", len(meta))


# 3. Compute the local structure features, or reuse their cache
local_path = DATA_DIR / (
    "local.pkl" if SUBSET_SIZE is None else f"local_n{SUBSET_SIZE}.pkl"
)
# Featurized chunks are saved as they finish, so an interrupted run resumes.
parts_dir = DATA_DIR / f"{local_path.stem}_parts"
if local_path.exists():
    X_local = pd.read_pickle(local_path).reset_index(drop=True)
else:
    df = load_dataset("matbench_mp_gap").reset_index(drop=True)
    if not FULL_RUN:
        df = df.iloc[:len(meta)].copy()
    formulas = df["structure"].map(lambda s: s.composition.reduced_formula)
    assert formulas.reset_index(drop=True).equals(meta["formula"])

    # Assumption: coordination numbers come from MinimumDistanceNN, which
    # counts neighbors within 10% of the nearest-neighbor distance.
    # VoronoiNN is more precise for distorted sites but took about 4 s per
    # structure (over 100 h for 106k rows), against 0.02 s here.
    # Assumption: MaximumPackingEfficiency is left out. It is another
    # packing/volume measure, like the density features already used, and
    # took about 0.75 s per structure.
    local_featurizer = MultipleFeaturizer([
        # Coordination number of each site from its nearest neighbors.
        SiteStatsFingerprint(
            CoordinationNumber.from_preset("MinimumDistanceNN"),
            stats=("mean", "std_dev", "minimum", "maximum"),
        ),
        StructuralHeterogeneity(),     # Bond-length variation, 9 features.
    ])
    local_featurizer.set_n_jobs(N_JOBS)
    feature_names = local_featurizer.feature_labels()

    rows_to_do = np.flatnonzero(use_row)
    parts_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for start in range(0, len(rows_to_do), CHUNK_SIZE):
        part_path = parts_dir / f"rows_{start:06d}.pkl"
        if part_path.exists():
            continue  # Finished in an earlier, interrupted run.
        chunk = rows_to_do[start:start + CHUNK_SIZE]
        part = local_featurizer.featurize_dataframe(
            df.loc[chunk, ["structure"]].copy(), "structure",
            ignore_errors=True, pbar=False,
        )
        part[feature_names].to_pickle(part_path)
        print(f"Featurized {start + len(chunk):,} of {len(rows_to_do):,} "
              f"rows ({(time.time() - started) / 60:.1f} min)")

    parts = pd.concat([
        pd.read_pickle(path) for path in sorted(parts_dir.glob("rows_*.pkl"))
    ]).sort_index()
    assert np.array_equal(parts.index, rows_to_do)

    # Rows outside the subset stay missing and are never used.
    X_local = pd.DataFrame(np.nan, index=meta.index, columns=feature_names)
    X_local.loc[rows_to_do] = parts[feature_names].apply(
        pd.to_numeric, errors="coerce",
    ).astype(float).to_numpy()
    # Some heterogeneity statistics can be infinite; treat them as missing.
    X_local = X_local.replace([np.inf, -np.inf], np.nan)
    X_local.to_pickle(local_path)

assert len(X_local) == len(meta) and X_local.shape[1] == 13
print("Local features:", list(X_local.columns))
print("Rows where every local feature failed:",
      int(X_local[use_row].isna().all(axis=1).sum()))
print("Missing local values per feature:")
print(X_local[use_row].isna().sum().to_string())


# 4. Check that local features separate same-formula entries
# Density features give one number per structure (cell volume). Count how
# often entries sharing a formula get identical local feature vectors.
repeated = meta[use_row & meta["is_polymorph"].to_numpy()]
local_rounded = X_local.loc[repeated.index].round(6).astype(str)
duplicate_local = local_rounded.assign(
    formula=repeated["formula"]
).duplicated(keep=False)
duplicate_vpa = X_density.loc[repeated.index, ["vpa"]].round(6).assign(
    formula=repeated["formula"]
).duplicated(keep=False)
print("Same-formula entries with a duplicate local vector:",
      f"{duplicate_local.mean():.3f}",
      "| duplicate volume per atom:", f"{duplicate_vpa.mean():.3f}")


# 5. Load the random split and the five grouped folds
evaluations = []
random_split = json.loads(
    (SPLITS_DIR / f"random_n{len(meta)}.json").read_text()
)
assert random_split["name"] == "random"
evaluations.append(("random", np.asarray(random_split["train"]),
                    np.asarray(random_split["test"])))
for fold in range(N_FOLDS):
    fold_split = json.loads(
        (SPLITS_DIR / f"grouped_fold{fold}_n{len(meta)}.json").read_text()
    )
    assert fold_split["name"] == f"grouped_fold{fold}"
    evaluations.append((f"grouped_fold{fold}",
                        np.asarray(fold_split["train"]),
                        np.asarray(fold_split["test"])))

# Keep only the featurized rows in every split.
evaluations = [(name, train_idx[use_row[train_idx]],
                test_idx[use_row[test_idx]])
               for name, train_idx, test_idx in evaluations]
for name, train_idx, test_idx in evaluations:
    assert not set(train_idx) & set(test_idx)
    if name.startswith("grouped"):
        assert not set(meta.iloc[train_idx]["formula"]) & set(
            meta.iloc[test_idx]["formula"]
        )
    print(name, "| train:", len(train_idx), "| test:", len(test_idx))


# 6. Fit the same Random Forest on each feature set
feature_sets = {
    "Composition only": X_magpie.add_prefix("composition__"),
    "Composition + density": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_density.add_prefix("structure__"),
    ], axis=1),
    "Composition + local": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_local.add_prefix("local__"),
    ], axis=1),
    "Composition + density + local": pd.concat([
        X_magpie.add_prefix("composition__"),
        X_density.add_prefix("structure__"),
        X_local.add_prefix("local__"),
    ], axis=1),
}
REFERENCE = "Composition + density"   # Current best feature set.
BASELINE = "Composition only"

overall_rows = []
predictions = {}
for split_name, train_idx, test_idx in evaluations:
    y_test = y[test_idx]
    train_formulas = set(meta.iloc[train_idx]["formula"])
    test_table = meta.iloc[test_idx][["formula", "is_polymorph"]].copy()
    test_table["y_true"] = y_test
    test_table["seen_in_train"] = test_table["formula"].isin(train_formulas)
    unseen = ~test_table["seen_in_train"].to_numpy()

    for model_name, X in feature_sets.items():
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(**RF_PARAMS),
        )
        model.fit(X.iloc[train_idx], y[train_idx])
        y_pred = model.predict(X.iloc[test_idx])
        # Theory check: forest predictions average training gaps, so >= 0.
        assert y_pred.min() >= 0
        predictions[(split_name, model_name)] = y_pred

        test_table["y_pred"] = y_pred
        overall_rows.append({
            "split": split_name, "model": model_name,
            "n_train": len(train_idx), "n_test": len(test_idx),
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
            "R2": r2_score(y_test, y_pred),
            "MAE_zero_gap": mean_absolute_error(
                y_test[y_test == 0], y_pred[y_test == 0]),
            "MAE_nonzero_gap": mean_absolute_error(
                y_test[y_test != 0], y_pred[y_test != 0]),
            "MAE_unseen_formula": mean_absolute_error(
                y_test[unseen], y_pred[unseen]) if unseen.any() else np.nan,
            **same_formula_metrics(test_table),
            **within_formula_headroom(
                test_table["formula"], y_test,
                predictions[(split_name, BASELINE)], y_pred,
            ),
        })
    print("Finished", split_name)

overall = pd.DataFrame(overall_rows)
overall.to_csv(RESULTS_DIR / "local_structure_extension.csv", index=False)
print("\nMAE by split and feature set (eV):")
print(overall.pivot(index="split", columns="model", values="MAE")[
    list(feature_sets)
].round(4).to_string())


# 7. Paired gains and the success rule
gain_rows = []
for split_name, train_idx, test_idx in evaluations:
    for model_name in ["Composition + local", "Composition + density + local"]:
        gain_rows.append({
            "split": split_name, "model": model_name,
            **paired_bootstrap(
                y[test_idx], predictions[(split_name, REFERENCE)],
                predictions[(split_name, model_name)],
            ),
        })
gains = pd.DataFrame(gain_rows)
gains.to_csv(RESULTS_DIR / "local_structure_gains.csv", index=False)
print(f"\nGain over {REFERENCE} (positive = local features help):")
print(gains.round(4).to_string(index=False))

# Pool the five grouped folds: every row is tested exactly once.
grouped_names = [name for name, _, _ in evaluations
                 if name.startswith("grouped")]
pooled_test = np.concatenate([test_idx for name, _, test_idx in evaluations
                              if name.startswith("grouped")])
success_rows = []
for model_name in ["Composition + local", "Composition + density + local"]:
    fold_gains = gains[gains["split"].isin(grouped_names)
                       & (gains["model"] == model_name)]["gain"]
    pooled = paired_bootstrap(
        y[pooled_test],
        np.concatenate([predictions[(name, REFERENCE)]
                        for name in grouped_names]),
        np.concatenate([predictions[(name, model_name)]
                        for name in grouped_names]),
    )
    success_rows.append({
        "model": model_name,
        "mean_fold_gain": fold_gains.mean(),
        "positive_folds": int((fold_gains > 0).sum()),
        **{f"pooled_{key}": value for key, value in pooled.items()},
        "passes_success_rule": bool(
            pooled["gain"] >= MIN_GAIN_EV
            and (fold_gains > 0).sum() >= MIN_POSITIVE_FOLDS
            and pooled["ci_low"] > 0
        ),
    })
success = pd.DataFrame(success_rows)
success.to_csv(RESULTS_DIR / "local_structure_success.csv", index=False)
print(f"\nSuccess rule on grouped folds (gain >= {MIN_GAIN_EV} eV, "
      f">= {MIN_POSITIVE_FOLDS}/{N_FOLDS} positive folds, CI > 0):")
print(success.round(4).to_string(index=False))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable result.")


# 8. Plot the paired gains with 95% intervals
fig, ax = plt.subplots(figsize=(9, 4))
split_order = [name for name, _, _ in evaluations]
positions = np.arange(len(split_order))
for offset, model_name, color in [
    (-0.12, "Composition + local", "#2E7D32"),
    (0.12, "Composition + density + local", "#E8A400"),
]:
    rows = gains[gains["model"] == model_name].set_index("split").loc[
        split_order
    ]
    ax.errorbar(
        positions + offset, rows["gain"],
        yerr=[rows["gain"] - rows["ci_low"], rows["ci_high"] - rows["gain"]],
        fmt="o", capsize=3, color=color, label=model_name,
    )
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(MIN_GAIN_EV, color="gray", linestyle="--", linewidth=0.8,
           label=f"Success threshold ({MIN_GAIN_EV} eV)")
ax.set_xticks(positions, split_order, rotation=20)
ax.set(ylabel=f"MAE gain over {REFERENCE} (eV)",
       title="Local-structure features: paired MAE gain with 95% CI")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "local_structure_gains.png", dpi=200)
plt.close(fig)


# 9. Plot the tracked metrics on the grouped folds
# The success test also tracks nonzero-gap MAE and same-formula ranking.
# Bars are the mean over the five grouped folds; error bars are the
# standard deviation across folds.
grouped_overall = overall[overall["split"].isin(grouped_names)]
fold_mean = grouped_overall.groupby("model")[
    ["MAE", "MAE_nonzero_gap", "pair_ranking_accuracy"]
].mean().loc[list(feature_sets)]
fold_std = grouped_overall.groupby("model")[
    ["MAE", "MAE_nonzero_gap", "pair_ranking_accuracy"]
].std().loc[list(feature_sets)]
print("\nGrouped-fold mean of the tracked metrics:")
print(fold_mean.round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
point_colors = ["#9E9E9E", "#1565C0", "#2E7D32", "#E8A400"]
positions = np.arange(len(feature_sets))
for ax, column, label in [
    (axes[0], "MAE", "MAE, all test rows (eV)"),
    (axes[1], "MAE_nonzero_gap", "MAE, nonzero-gap rows (eV)"),
    (axes[2], "pair_ranking_accuracy", "Same-formula pair-ranking accuracy"),
]:
    # Points, not bars: the differences are small, so the axis is zoomed
    # in and bars would exaggerate them.
    for k, model_name in enumerate(feature_sets):
        ax.errorbar(positions[k], fold_mean.loc[model_name, column],
                    yerr=fold_std.loc[model_name, column], fmt="o",
                    capsize=3, color=point_colors[k])
    ax.set_xticks(positions,
                  [name.replace(" + ", "\n+ ") for name in feature_sets],
                  fontsize=8)
    ax.set_xlim(-0.5, len(feature_sets) - 0.5)
    ax.set_ylabel(label)
axes[2].axhline(0.5, color="gray", linestyle="--", linewidth=0.8,
                label="Coin flip (0.5)")
axes[2].legend(fontsize=8)
fig.suptitle(f"Grouped folds (mean ± std over {N_FOLDS} folds)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "local_structure_metrics.png", dpi=200)
plt.close(fig)

# Local Structure Extension END

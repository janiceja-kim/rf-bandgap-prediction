"""Checks on the structural-extension result before new experiments.

Run replicate_benchmark.py and structural_extension.py first, from the
repository root, with the same RF_BANDGAP_SMALL_RUN setting. This script
measures seed noise, a headroom estimate for same-formula entries, and a
nearest-sibling lookup baseline on the existing random and grouped splits.
"""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

from evaluation_helpers import paired_bootstrap


# Extension Diagnostics START
# Test whether the 0.003 eV random-split gain is real, how large it could
# be, and whether a simple lookup of training siblings explains it.

# 1. Settings and cached data
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
RUN_SEED_NOISE = True
SEEDS = [42, 1, 2]
TARGET = "gap pbe"
DATA_DIR = Path("data" if FULL_RUN else "data_small")
RESULTS_DIR = Path("results" if FULL_RUN else "results_small")
SPLITS_DIR = Path("splits")

meta = pd.read_pickle(DATA_DIR / "meta.pkl").reset_index(drop=True)
X_magpie = pd.read_pickle(DATA_DIR / "magpie.pkl").reset_index(drop=True)
X_density = pd.read_pickle(DATA_DIR / "density.pkl").reset_index(drop=True)
X_combined = pd.concat([
    X_magpie.add_prefix("composition__"),
    X_density.add_prefix("structure__"),
], axis=1)
baseline_record = json.loads(
    (RESULTS_DIR / "baseline_random.json").read_text()
)
RF_PARAMS = baseline_record["params"]
y = meta[TARGET].to_numpy()
assert len(X_magpie) == len(X_density) == len(meta)

splits = {}
for split_name in ["random", "grouped"]:
    split = json.loads(
        (SPLITS_DIR / f"{split_name}_n{len(meta)}.json").read_text()
    )
    assert split["name"] == split_name and split["n_rows"] == len(meta)
    splits[split_name] = (np.asarray(split["train"]),
                          np.asarray(split["test"]))


# 2. Seed noise: refit both models with different forest seeds
seed_rows = []
predictions = {}
for split_name, (train_idx, test_idx) in splits.items():
    seeds = SEEDS if RUN_SEED_NOISE else SEEDS[:1]
    for seed in seeds:
        for model_name, X in [
            ("Composition only", X_magpie),
            ("Composition + density", X_combined),
        ]:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(**{**RF_PARAMS, "random_state": seed}),
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            predictions[(split_name, seed, model_name)] = model.predict(
                X.iloc[test_idx]
            )

        pred_comp = predictions[(split_name, seed, "Composition only")]
        pred_comb = predictions[(split_name, seed, "Composition + density")]
        # Theory check: forest predictions average training gaps, so >= 0.
        assert pred_comp.min() >= 0 and pred_comb.min() >= 0
        seed_rows.append({
            "split": split_name, "seed": seed,
            "MAE_composition": mean_absolute_error(y[test_idx], pred_comp),
            "MAE_combined": mean_absolute_error(y[test_idx], pred_comb),
            **paired_bootstrap(y[test_idx], pred_comp, pred_comb),
        })

seed_noise = pd.DataFrame(seed_rows)
seed_noise.to_csv(RESULTS_DIR / "diagnostics_seed_noise.csv", index=False)
print("\nGain from adding density features (positive = combined better):")
print(seed_noise.round(4).to_string(index=False))


# 3. Headroom: how much could separating same-formula entries help?
# Scored on test rows whose formula has 2+ test entries (the rows used
# for spread in structural_extension.py). Each prediction is split into
# the formula's mean prediction plus a within-formula deviation.
# Assumption: the oracle keeps the composition-only prediction and adds
# the true deviation from the formula's mean test gap. It uses true test
# gaps, so it is an estimate of the ceiling, not a model or strict bound.
# Assumption: the combined model's within-formula part is the
# composition-only prediction plus the combined model's own deviation
# from its formula mean. This isolates polymorph separation from any
# shift in the formula's mean prediction, which is reported separately.
headroom_rows = []
for split_name, (train_idx, test_idx) in splits.items():
    table = pd.DataFrame({
        "formula": meta.iloc[test_idx]["formula"].to_numpy(),
        "y_true": y[test_idx],
        "comp": predictions[(split_name, SEEDS[0], "Composition only")],
        "comb": predictions[(split_name, SEEDS[0], "Composition + density")],
    })
    table = table[table.groupby("formula")["formula"].transform("size") > 1]
    group = table.groupby("formula")
    true_dev = table["y_true"] - group["y_true"].transform("mean")
    comb_dev = table["comb"] - group["comb"].transform("mean")
    oracle = np.clip(table["comp"] + true_dev, 0, None)  # gaps are >= 0
    within = np.clip(table["comp"] + comb_dev, 0, None)

    mae_comp = mean_absolute_error(table["y_true"], table["comp"])
    mae_comb = mean_absolute_error(table["y_true"], table["comb"])
    mae_oracle = mean_absolute_error(table["y_true"], oracle)
    mae_within = mean_absolute_error(table["y_true"], within)
    # Sanity check: removing within-formula variation should lower MAE.
    # This is expected on average but not guaranteed, so it only warns.
    if mae_oracle > mae_comp:
        print(f"Warning: {split_name} oracle MAE exceeds composition MAE.")
    headroom_rows.append({
        "split": split_name, "n_test_rows": len(table),
        "n_formulas": group.ngroups,
        "MAE_composition": mae_comp,
        "MAE_oracle": mae_oracle,
        "max_within_gain": mae_comp - mae_oracle,
        "combined_within_gain": mae_comp - mae_within,
        "fraction_achieved": (mae_comp - mae_within) / (mae_comp - mae_oracle),
        "combined_total_gain": mae_comp - mae_comb,
    })

headroom = pd.DataFrame(headroom_rows)
headroom.to_csv(RESULTS_DIR / "diagnostics_headroom.csv", index=False)
print("\nHeadroom on formulas with 2+ test entries (eV):")
print(headroom.round(4).to_string(index=False))


# 4. Nearest sibling: copy the training entry with the closest volume
# Random split only; the grouped split has no training siblings.
train_idx, test_idx = splits["random"]
pred_comp = predictions[("random", SEEDS[0], "Composition only")]
pred_comb = predictions[("random", SEEDS[0], "Composition + density")]
vpa = X_density["vpa"].to_numpy()
train_table = pd.DataFrame({
    "row": train_idx, "formula": meta.iloc[train_idx]["formula"].to_numpy(),
})
train_rows_by_formula = train_table.groupby("formula")["row"].apply(np.asarray)

# Assumption: test entries whose formula is unseen in training keep the
# composition-only prediction, so the baseline differs only on seen rows.
pred_sibling = pred_comp.copy()
seen = np.zeros(len(test_idx), dtype=bool)
for k, row in enumerate(test_idx):
    siblings = train_rows_by_formula.get(meta.at[row, "formula"])
    if siblings is None:
        continue
    seen[k] = True
    nearest = siblings[np.argmin(np.abs(vpa[siblings] - vpa[row]))]
    pred_sibling[k] = y[nearest]

sibling_rows = []
for subset_name, mask in [("Seen formula", seen), ("All test rows", None)]:
    mask = np.ones(len(test_idx), dtype=bool) if mask is None else mask
    truth = y[test_idx][mask]
    sibling_rows.append({
        "subset": subset_name, "n_test": int(mask.sum()),
        "MAE_composition": mean_absolute_error(truth, pred_comp[mask]),
        "MAE_combined": mean_absolute_error(truth, pred_comb[mask]),
        "MAE_nearest_sibling": mean_absolute_error(truth, pred_sibling[mask]),
    })

sibling = pd.DataFrame(sibling_rows)
sibling.to_csv(RESULTS_DIR / "diagnostics_nearest_sibling.csv", index=False)
print("\nNearest-sibling lookup on the random split (eV):")
print(sibling.round(4).to_string(index=False))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable result.")

# Extension Diagnostics END

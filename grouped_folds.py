"""Five formula-grouped folds for the next-step experiments.

Run replicate_benchmark.py first, from the repository root, with the same
RF_BANDGAP_SMALL_RUN setting. The existing grouped_n*.json split is kept.
"""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


# Grouped Folds START
# Every reduced formula is tested exactly once across the five folds.

# 1. Settings and cached metadata
FULL_RUN = os.environ.get("RF_BANDGAP_SMALL_RUN") != "1"
N_FOLDS = 5
TARGET = "gap pbe"
DATA_DIR = Path("data" if FULL_RUN else "data_small")
SPLITS_DIR = Path("splits")
SPLITS_DIR.mkdir(exist_ok=True)

meta = pd.read_pickle(DATA_DIR / "meta.pkl").reset_index(drop=True)
print("Rows:", len(meta), "| unique formulas:", meta["formula"].nunique())


# 2. Build the folds
# Assumption: GroupKFold without shuffling is used on purpose. It assigns
# formulas to folds to balance fold sizes and does not depend on a seed or
# on the scikit-learn version's shuffle option, so Colab and local runs
# produce the same folds.
splitter = GroupKFold(n_splits=N_FOLDS)
fold_rows = []
tested = np.zeros(len(meta), dtype=int)

for fold, (train_idx, test_idx) in enumerate(splitter.split(
    np.arange(len(meta)), groups=meta["formula"].to_numpy(),
)):
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    # Checks: no shared rows and no shared formulas.
    assert len(train_idx) + len(test_idx) == len(meta)
    assert not set(train_idx) & set(test_idx)
    assert not set(meta.iloc[train_idx]["formula"]) & set(
        meta.iloc[test_idx]["formula"]
    )
    tested[test_idx] += 1

    fold_path = SPLITS_DIR / f"grouped_fold{fold}_n{len(meta)}.json"
    fold_path.write_text(json.dumps({
        "name": f"grouped_fold{fold}", "n_folds": N_FOLDS,
        "n_rows": len(meta),
        "train": train_idx.tolist(), "test": test_idx.tolist(),
    }))
    fold_rows.append({
        "fold": fold, "n_train": len(train_idx), "n_test": len(test_idx),
        "test_formulas": meta.iloc[test_idx]["formula"].nunique(),
        "test_zero_gap_fraction": meta.iloc[test_idx]["is_metal"].mean(),
        "test_repeated_fraction": meta.iloc[test_idx]["is_polymorph"].mean(),
    })


# 3. Audit the folds
assert (tested == 1).all(), "Every row must be tested exactly once."
folds = pd.DataFrame(fold_rows)
print(folds.round(3).to_string(index=False))
print("Overall zero-gap fraction:", round(meta["is_metal"].mean(), 3))
if not FULL_RUN:
    print("This is a 2,000-row code check, not a reportable split.")

# Grouped Folds END

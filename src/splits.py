"""Step 2: create the two shared train/test splits, then check them.

  python -m src.splits make     # ONCE, then commit the splits/ files
  python -m src.splits check    # prints overlap stats for the report

random  : 80/20 random split, stratified on metal vs non-metal. Polymorphs of the
          same formula CAN appear in both train and test, so this tests new
          structures of known compositions (comparable to the course benchmark).
grouped : 80/20 split grouped by reduced formula. All polymorphs of a formula stay
          on the same side, so this tests entirely new compositions.
"""
import json

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import SEED, SPLIT_NAMES, TEST_SIZE, common_args
from .data import load_meta, load_split, split_path


def make(meta, overwrite=False):
    n = len(meta)
    idx = np.arange(n)
    tr_r, te_r = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED,
                                  stratify=meta["is_metal"].values)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    tr_g, te_g = next(gss.split(idx, groups=meta["formula"].values))

    for name, tr, te in [("random", tr_r, te_r), ("grouped", tr_g, te_g)]:
        path = split_path(name, n)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists. Both of you must use the same split, "
                                  "so only pass --overwrite if you both agree.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"name": name, "seed": SEED, "n_rows": n,
                       "train": sorted(int(i) for i in tr),
                       "test": sorted(int(i) for i in te)}, f)
        print(f"wrote {path}  (train {len(tr)}, test {len(te)})")


def check(meta):
    for name in SPLIT_NAMES:
        tr, te = load_split(name, len(meta))
        m_tr, m_te = meta.iloc[tr], meta.iloc[te]
        train_formulas = set(m_tr["formula"])
        seen = m_te["formula"].isin(train_formulas)
        test_poly = m_te[m_te["is_polymorph"]]
        print(f"\n[{name}] train {len(tr)}, test {len(te)}")
        print(f"  metals: train {m_tr['is_metal'].mean():.1%}, test {m_te['is_metal'].mean():.1%}")
        print(f"  test entries that are polymorphs:            {len(test_poly)} "
              f"({len(test_poly) / len(te):.1%})")
        print(f"  test entries whose formula is also in train: {seen.sum()} ({seen.mean():.1%})")
        if name == "grouped" and seen.any():
            raise AssertionError("grouped split leaks formulas between train and test")


def main():
    p = common_args("Make or check the shared train/test splits")
    p.add_argument("action", choices=["make", "check"])
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    meta = load_meta(args.data_dir)
    if args.action == "make":
        make(meta, args.overwrite)
    check(meta)


if __name__ == "__main__":
    main()

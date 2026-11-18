"""Step 4: feature importance and feature selection.

  python -m src.importance --features magpie+density --split random
  python -m src.importance --features magpie --split random --topk 10 20 50

1. Holds out 20% of the TRAINING rows as a validation set (the test set is never
   used to rank features). For the grouped split the hold-out is grouped by formula too.
2. Fits the model on the rest and computes permutation importance on the validation
   set. Permutation importance is used instead of the built-in RF importance because
   the built-in version is biased and Magpie features are heavily correlated.
3. Optional --topk: retrains on only the top k features (full training set) and
   reports test MAE, to see how few features keep the accuracy.

Writes results/importance/<features>__<split>.csv and, with --topk,
results/importance/topk_<features>__<split>.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import SEED, SPLIT_NAMES, TARGET, common_args
from .data import load_features, load_meta, load_split
from .models import build_model, metrics


def main():
    p = common_args("Permutation importance and top-k feature selection")
    p.add_argument("--features", default="magpie+density")
    p.add_argument("--split", default="random", choices=SPLIT_NAMES)
    p.add_argument("--val-sample", type=int, default=5000,
                   help="validation rows used for permutation importance (speed)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--topk", type=int, nargs="*", default=[])
    args = p.parse_args()

    meta = load_meta(args.data_dir)
    X, y = load_features(args.data_dir, args.features), meta[TARGET]
    tr, te = map(np.array, load_split(args.split, len(meta)))

    if args.split == "grouped":
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        a, b = next(gss.split(tr, groups=meta["formula"].iloc[tr]))
        fit_idx, val_idx = tr[a], tr[b]
    else:
        fit_idx, val_idx = train_test_split(tr, test_size=0.2, random_state=SEED)

    model = build_model().fit(X.iloc[fit_idx], y.iloc[fit_idx])
    rng = np.random.default_rng(SEED)
    val_idx = rng.choice(val_idx, size=min(args.val_sample, len(val_idx)), replace=False)

    print(f"Permutation importance on {len(val_idx)} validation rows, "
          f"{X.shape[1]} features, {args.repeats} repeats ...")
    pi = permutation_importance(model, X.iloc[val_idx], y.iloc[val_idx],
                                scoring="neg_mean_absolute_error",
                                n_repeats=args.repeats, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns,
                        "importance_mae_increase": pi.importances_mean,
                        "std": pi.importances_std})
    imp["feature_set"] = imp["feature"].str.split("__").str[0]
    imp = imp.sort_values("importance_mae_increase", ascending=False).reset_index(drop=True)
    imp["rank"] = imp.index + 1

    out_dir = args.results_dir / "importance"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.features}__{args.split}"
    imp.to_csv(out_dir / f"{name}.csv", index=False)
    print(imp.head(20).to_string(index=False))
    struct = imp[imp["feature_set"] != "magpie"]
    if len(struct):
        print("\nRanks of structural features:\n" +
              struct[["rank", "feature", "importance_mae_increase"]].to_string(index=False))

    if args.topk:
        res = {}
        for k in sorted(set(args.topk)):
            cols = imp["feature"].head(k).tolist()
            m = build_model().fit(X.iloc[tr][cols], y.iloc[tr])
            res[k] = metrics(y.iloc[te], m.predict(X.iloc[te][cols]))
            print(f"top {k:4d} features: test MAE {res[k]['MAE']:.3f}")
        with open(out_dir / f"topk_{name}.json", "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

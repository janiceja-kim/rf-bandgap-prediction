"""Step 3: train and evaluate models on both splits.

  python -m src.run_experiments                                   # main grid (3 feature sets x 2 splits)
  python -m src.run_experiments --features magpie --splits random # just the baseline
  python -m src.run_experiments --features magpie+symmetry        # optional symmetry run
  python -m src.run_experiments --features magpie+density \
      --params results/best_params_magpie+density_random.json --tag tuned   # after tuning

For each (feature set, split) it writes:
  results/runs/<features>__<split>[__tag].json   overall + polymorph metrics
  results/preds/<features>__<split>[__tag].csv   test predictions (for plots/re-analysis)
"""
import json
import time

import pandas as pd

from . import polymorph
from .config import SPLIT_NAMES, TARGET, common_args
from .data import load_features, load_meta, load_split
from .models import build_model, load_params, metrics

DEFAULT_FEATURES = ["magpie", "density", "magpie+density"]


def run_one(meta, data_dir, results_dir, features, split, params=None, tag="",
            sample=None):
    X = load_features(data_dir, features)
    y = meta[TARGET]
    tr, te = load_split(split, len(meta))
    if sample and sample < len(tr):  # quick debugging only
        tr = pd.Series(tr).sample(sample, random_state=0).tolist()

    t0 = time.time()
    model = build_model(params)
    model.fit(X.iloc[tr], y.iloc[tr])
    train_time = time.time() - t0
    y_pred = model.predict(X.iloc[te])

    preds = meta.iloc[te][["formula", "is_polymorph", "is_metal"]].copy()
    preds["y_true"] = y.iloc[te].to_numpy()
    preds["y_pred"] = y_pred

    train_formulas = set(meta.iloc[tr]["formula"]) if split == "random" else None
    result = {
        "features": features, "split": split, "tag": tag,
        "n_features": X.shape[1], "n_train": len(tr), "n_test": len(te),
        "params": params or "default", "train_time_s": round(train_time, 1),
        "overall": metrics(preds["y_true"], preds["y_pred"]),
        **polymorph.evaluate(preds, train_formulas),
    }

    name = f"{features}__{split}" + (f"__{tag}" if tag else "")
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    (results_dir / "preds").mkdir(parents=True, exist_ok=True)
    with open(results_dir / "runs" / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    preds.to_csv(results_dir / "preds" / f"{name}.csv", index_label="row")

    o, r = result["overall"], result["ranking"]
    print(f"{name:40s} MAE {o['MAE']:.3f}  RMSE {o['RMSE']:.3f}  R2 {o['R2']:.3f}  "
          f"rank acc {r['ranking_accuracy']}  ({train_time:.0f}s)")
    return result


def main():
    p = common_args("Train Random Forests and evaluate them")
    p.add_argument("--features", nargs="+", default=DEFAULT_FEATURES,
                   help='feature sets, joined with "+", e.g. magpie magpie+density')
    p.add_argument("--splits", nargs="+", default=SPLIT_NAMES, choices=SPLIT_NAMES)
    p.add_argument("--params", default=None, help="JSON from src.tune with best_params")
    p.add_argument("--tag", default="", help="suffix for output names, e.g. tuned")
    p.add_argument("--sample", type=int, default=None,
                   help="train on a random subset of N training rows (debugging only)")
    args = p.parse_args()

    meta = load_meta(args.data_dir)
    params = load_params(args.params)
    for split in args.splits:
        for features in args.features:
            run_one(meta, args.data_dir, args.results_dir, features, split,
                    params, args.tag, args.sample)


if __name__ == "__main__":
    main()

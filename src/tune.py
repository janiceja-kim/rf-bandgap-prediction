"""Step 5 (reach goal): Bayesian optimization of Random Forest hyperparameters with Optuna.

  python -m src.tune --features magpie --split random --trials 30
  python -m src.tune --features magpie+density --split random --trials 30

Tuning only ever sees the TRAINING rows (5-fold CV inside them). For the grouped
split, CV folds are grouped by formula too, otherwise tuning would leak.
To save time it tunes on a random subsample of the training set (--sample).

Writes results/best_params_<features>_<split>.json. Then evaluate on the test set with:
  python -m src.run_experiments --features magpie --splits random \
      --params results/best_params_magpie_random.json --tag tuned

Tune every feature set you compare, so the comparison stays fair.
"""
import json

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

from .config import SEED, SPLIT_NAMES, TARGET, common_args
from .data import load_features, load_meta, load_split
from .models import build_model


def main():
    import optuna

    p = common_args("Bayesian optimization of RF hyperparameters")
    p.add_argument("--features", default="magpie")
    p.add_argument("--split", default="random", choices=SPLIT_NAMES)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--sample", type=int, default=20000,
                   help="training rows used during tuning (speed)")
    args = p.parse_args()

    meta = load_meta(args.data_dir)
    X, y = load_features(args.data_dir, args.features), meta[TARGET]
    tr, _ = load_split(args.split, len(meta))
    rng = np.random.default_rng(SEED)
    sub = rng.choice(tr, size=min(args.sample, len(tr)), replace=False)
    X_s, y_s, groups = X.iloc[sub], y.iloc[sub], meta["formula"].iloc[sub]

    if args.split == "grouped":
        cv, cv_groups = GroupKFold(n_splits=args.folds), groups
    else:
        cv, cv_groups = KFold(n_splits=args.folds, shuffle=True, random_state=SEED), None

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
            max_depth=trial.suggest_categorical("max_depth", [None, 20, 40, 60]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_float("max_features", 0.1, 1.0),
        )
        scores = cross_val_score(build_model(params), X_s, y_s, groups=cv_groups, cv=cv,
                                 scoring="neg_mean_absolute_error")
        return -scores.mean()

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    # a trial with the default settings first, so we can see whether tuning beat it
    study.enqueue_trial(dict(n_estimators=100, max_depth=None, min_samples_leaf=1,
                             max_features=0.33))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    default_mae = study.trials[0].value
    print(f"default CV MAE {default_mae:.3f} -> best CV MAE {study.best_value:.3f}")
    print("best params:", study.best_params)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / f"best_params_{args.features}_{args.split}.json"
    with open(out, "w") as f:
        json.dump({"features": args.features, "split": args.split,
                   "n_tuning_rows": len(sub), "folds": args.folds, "trials": args.trials,
                   "default_cv_mae": default_mae, "best_cv_mae": study.best_value,
                   "best_params": study.best_params}, f, indent=2)
    study.trials_dataframe().to_csv(out.with_suffix(".trials.csv"), index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

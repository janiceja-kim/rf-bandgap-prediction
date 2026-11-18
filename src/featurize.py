"""Step 1: download matbench_mp_gap, flag polymorphs, compute and cache features.

Run once (it is slow), then every other script reads the cached files.

  python -m src.featurize --limit 2000 --data-dir data_small   # quick test
  python -m src.featurize                                      # full dataset
  python -m src.featurize --symmetry                           # also compute optional symmetry features

Writes to --data-dir:
  meta.pkl      band gap, formula, polymorph flags (one row per compound)
  magpie.pkl    145 Magpie composition features
  density.pkl   3 structural features: density, volume per atom, packing fraction
  symmetry.pkl  (optional) space group number, crystal system, centrosymmetry, n symmetry ops
"""
import time

import pandas as pd

from .config import TARGET, common_args


def load_raw(limit=None):
    from matminer.datasets import load_dataset

    df = load_dataset("matbench_mp_gap").reset_index(drop=True)
    if limit:
        df = df.iloc[:limit].copy()
    df["composition"] = df["structure"].apply(lambda s: s.composition)
    df["formula"] = df["composition"].apply(lambda c: c.reduced_formula)
    df["n_polymorphs"] = df["formula"].map(df["formula"].value_counts())
    df["is_polymorph"] = df["n_polymorphs"] > 1
    df["is_metal"] = df[TARGET] == 0
    return df


def magpie_featurizer():
    from matminer.featurizers.base import MultipleFeaturizer
    from matminer.featurizers.composition import (ElementProperty, IonProperty,
                                                  Stoichiometry, ValenceOrbital)
    return MultipleFeaturizer([
        ElementProperty.from_preset("magpie"),  # 132 features (22 properties x 6 stats)
        Stoichiometry(),                        # 6
        ValenceOrbital(props=["frac"]),         # 4
        IonProperty(fast=True),                 # 3   -> 145 total, matching Ward et al.
    ])


def density_featurizer():
    from matminer.featurizers.structure import DensityFeatures
    return DensityFeatures()  # density, vpa, packing fraction


def symmetry_featurizer():
    from matminer.featurizers.structure import GlobalSymmetryFeatures
    return GlobalSymmetryFeatures(desired_features=[
        "spacegroup_num", "crystal_system_int", "is_centrosymmetric", "n_symmetry_ops"])


def featurize(df, featurizer, column, n_jobs):
    """Return only the new feature columns, as floats, same row order as df."""
    featurizer.set_n_jobs(n_jobs)
    labels = featurizer.feature_labels()
    out = featurizer.featurize_dataframe(df[[column]].copy(), column,
                                         ignore_errors=True, pbar=True)
    feats = out[labels].apply(pd.to_numeric, errors="coerce").astype(float)
    n_failed = feats.isna().all(axis=1).sum()
    print(f"  {len(labels)} features, {n_failed} rows failed (left as NaN, imputed later)")
    return feats.reset_index(drop=True)


def main():
    p = common_args("Download data and compute features")
    p.add_argument("--limit", type=int, default=None, help="only use the first N rows (testing)")
    p.add_argument("--symmetry", action="store_true", help="also compute symmetry features")
    p.add_argument("--n-jobs", type=int, default=None, help="CPU cores to use (default: all)")
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("Loading matbench_mp_gap ...")
    df = load_raw(args.limit)
    meta = df[[TARGET, "formula", "n_polymorphs", "is_polymorph", "is_metal"]]
    meta.to_pickle(args.data_dir / "meta.pkl")
    print(f"  {len(df)} rows, {df['formula'].nunique()} unique formulas, "
          f"{df['is_polymorph'].mean():.1%} of entries are polymorphs, "
          f"{df['is_metal'].mean():.1%} are metals (gap = 0)")

    jobs = [("magpie", magpie_featurizer, "composition"),
            ("density", density_featurizer, "structure")]
    if args.symmetry:
        jobs.append(("symmetry", symmetry_featurizer, "structure"))

    for name, make, column in jobs:
        print(f"Featurizing {name} ...")
        featurize(df, make(), column, args.n_jobs).to_pickle(args.data_dir / f"{name}.pkl")

    print(f"Done in {(time.time() - t0) / 60:.1f} min. Files are in {args.data_dir}")


if __name__ == "__main__":
    main()

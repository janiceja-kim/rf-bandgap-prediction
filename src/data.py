"""Loading cached data and the shared split files."""
import json

import pandas as pd

from .config import SPLITS_DIR


def load_meta(data_dir):
    return pd.read_pickle(data_dir / "meta.pkl")


def load_features(data_dir, feature_sets):
    """feature_sets like "magpie+density" -> one DataFrame with those columns side by side."""
    parts = []
    for name in feature_sets.split("+"):
        path = data_dir / f"{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run python -m src.featurize first"
                                    + (" with --symmetry" if name == "symmetry" else ""))
        parts.append(pd.read_pickle(path).add_prefix(f"{name}__"))
    X = pd.concat(parts, axis=1)
    return X


def split_path(name, n_rows):
    return SPLITS_DIR / f"{name}_n{n_rows}.json"


def load_split(name, n_rows):
    path = split_path(name, n_rows)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.splits make "
                                "(only once, then commit the file).")
    with open(path) as f:
        s = json.load(f)
    return s["train"], s["test"]

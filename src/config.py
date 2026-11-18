"""Shared settings and helpers. Every script imports from here so nothing drifts."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"        # big cached features, NOT committed to git
SPLITS_DIR = ROOT / "splits"            # split files, committed so both of you use the same split
DEFAULT_RESULTS_DIR = ROOT / "results"  # small JSON/CSV results and figures, committed

SEED = 42
TEST_SIZE = 0.2
TARGET = "gap pbe"                      # band gap column in matbench_mp_gap (eV)

SPLIT_NAMES = ["random", "grouped"]
# random  = known compositions: polymorphs of one formula can sit in both train and test
# grouped = new compositions:   every polymorph of a formula stays on the same side


def common_args(description):
    """Argument parser with the options every script shares."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="folder holding meta.pkl and the feature .pkl files")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                   help="folder where results and figures are written")
    return p

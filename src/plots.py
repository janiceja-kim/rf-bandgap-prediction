"""Step 7: figures for the report, saved to results/figures/.

  python -m src.plots

  parity_<run>.png           predicted vs true band gap, one per run in results/preds
  mae_by_subset_<split>.png  MAE on single vs polymorph entries, per feature set
  importance_<run>.png       top 20 permutation importances (if src.importance was run)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import common_args  # noqa: E402

SET_COLORS = {"magpie": "#4C72B0", "density": "#DD8452", "symmetry": "#55A868"}


def parity(csv, out):
    d = pd.read_csv(csv)
    lim = max(d["y_true"].max(), d["y_pred"].max()) * 1.02
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.hexbin(d["y_true"], d["y_pred"], gridsize=60, bins="log", cmap="Blues", mincnt=1)
    ax.plot([0, lim], [0, lim], color="0.3", lw=1, ls="--")
    mae = (d["y_true"] - d["y_pred"]).abs().mean()
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="DFT band gap (eV)",
           ylabel="Predicted band gap (eV)", title=f"{csv.stem}\nMAE {mae:.3f} eV")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def mae_by_subset(runs, split, out):
    rows = []
    for r in runs:
        if r["split"] != split or r["tag"]:
            continue
        s = r["subsets"]
        rows.append({"features": r["features"], "Single structure": s["single"]["MAE"],
                     "Polymorph": s["polymorph"]["MAE"]})
    if not rows:
        return
    df = pd.DataFrame(rows).set_index("features").sort_index()
    ax = df.plot.bar(figsize=(6, 4), rot=0, color=["#8C8C8C", "#C44E52"])
    ax.set(ylabel="Test MAE (eV)", xlabel="", title=f"MAE by subset ({split} split)")
    ax.figure.tight_layout(); ax.figure.savefig(out, dpi=200); plt.close(ax.figure)


def importance(csv, out, top=20):
    d = pd.read_csv(csv).head(top).iloc[::-1]
    colors = [SET_COLORS.get(s, "0.5") for s in d["feature_set"]]
    labels = d["feature"].str.split("__").str[1]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(d) + 1))
    ax.barh(labels, d["importance_mae_increase"], xerr=d["std"], color=colors)
    ax.set(xlabel="MAE increase when shuffled (eV)", title=f"Top {top} features: {csv.stem}")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def main():
    args = common_args("Make report figures").parse_args()
    out_dir = args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv in sorted((args.results_dir / "preds").glob("*.csv")):
        parity(csv, out_dir / f"parity_{csv.stem}.png")
    runs = [json.loads(f.read_text()) for f in (args.results_dir / "runs").glob("*.json")]
    for split in {r["split"] for r in runs}:
        mae_by_subset(runs, split, out_dir / f"mae_by_subset_{split}.png")
    for csv in sorted((args.results_dir / "importance").glob("*.csv")):
        importance(csv, out_dir / f"importance_{csv.stem}.png")
    print(f"figures saved to {out_dir}")


if __name__ == "__main__":
    main()

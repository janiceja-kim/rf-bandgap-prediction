"""Step 6: collect every run into the two tables for the report.

  python -m src.summarize

Writes results/summary_main.csv      (overall MAE/RMSE/R2 per feature set and split)
       results/summary_polymorph.csv (subset MAE, ranking accuracy, spread)
"""
import json

import pandas as pd

from .config import common_args


def main():
    args = common_args("Summarize all runs").parse_args()
    files = sorted((args.results_dir / "runs").glob("*.json"))
    if not files:
        raise SystemExit("No runs found. Run python -m src.run_experiments first.")

    main_rows, poly_rows = [], []
    for fp in files:
        r = json.loads(fp.read_text())
        key = {"features": r["features"], "split": r["split"], "tag": r["tag"]}
        o = r["overall"]
        main_rows.append({**key, "n_features": r["n_features"], "MAE": o["MAE"],
                          "RMSE": o["RMSE"], "R2": o["R2"], "train_time_s": r["train_time_s"]})
        s = r["subsets"]
        row = {**key,
               "MAE_single": s["single"]["MAE"], "MAE_polymorph": s["polymorph"]["MAE"],
               "MAE_metal": s["metal"]["MAE"], "MAE_nonmetal": s["nonmetal"]["MAE"],
               "rank_acc": r["ranking"]["ranking_accuracy"], "n_pairs": r["ranking"]["n_pairs"],
               "true_spread": r["spread"]["true_spread"], "pred_spread": r["spread"]["pred_spread"]}
        if "polymorph_formula_seen_in_train" in s:
            row["MAE_poly_seen"] = s["polymorph_formula_seen_in_train"]["MAE"]
            row["MAE_poly_unseen"] = s["polymorph_formula_unseen"]["MAE"]
        poly_rows.append(row)

    main_df = pd.DataFrame(main_rows).sort_values(["split", "tag", "MAE"])
    poly_df = pd.DataFrame(poly_rows).sort_values(["split", "tag", "features"])
    main_df.to_csv(args.results_dir / "summary_main.csv", index=False)
    poly_df.to_csv(args.results_dir / "summary_polymorph.csv", index=False)

    pd.set_option("display.width", 200)
    print("MAIN RESULTS (eV)\n" + main_df.round(3).to_string(index=False))
    print("\nPOLYMORPH RESULTS\n" + poly_df.round(3).to_string(index=False))
    print("\nReminder: composition-only (magpie) should show rank_acc 0.5 and pred_spread ~0. "
          "If not, something is wrong.")


if __name__ == "__main__":
    main()

"""
Results table: mean ± SD over seeds, per method and d, from results/metrics/*.json.

    python scripts/make_results_table.py --split val     # while tuning
    python scripts/make_results_table.py --split test    # final table only

Writes results/summary_{split}.csv and prints it.
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["knn_preservation", "trustworthiness", "distance_spearman",
           "triplet_accuracy", "celltype_accuracy"]


def load(results_dir, split):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "metrics", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        m = r["metrics"].get(split)
        if m is None:
            continue
        rows.append({"method": r["method"], "d": r["d"], "seed": r["seed"],
                     **{k: m.get(k) for k in METRICS}})
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (method, d), g in df.groupby(["method", "d"], sort=True):
        row = {"method": method, "d": d, "n_seeds": g["seed"].nunique()}
        for k in METRICS:
            v = g[k].dropna()
            if len(v) == 0:
                row[k] = ""
            elif len(v) == 1:
                row[k] = f"{v.iloc[0]:.4f}"
            else:
                row[k] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    df = load(args.results_dir, args.split)
    if df.empty:
        raise SystemExit(f"No metrics for split '{args.split}'. Run scripts/run_metrics.py first.")
    table = summarise(df)
    path = os.path.join(args.results_dir, f"summary_{args.split}.csv")
    table.to_csv(path, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

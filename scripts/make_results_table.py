"""
Results table: mean ± SD over seeds, per method and d, from results/metrics/*.json.

    python scripts/make_results_table.py --split val     # while tuning
    python scripts/make_results_table.py --split test    # final table only
    python scripts/make_results_table.py --split val --subdir search/full   # weight search

Autoencoder runs are grouped by their loss weights (lambda_local, lambda_global), so
different weight settings are never averaged together.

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


def load(results_dir, split, subdir=""):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "metrics", subdir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        m = r["metrics"].get(split)
        if m is None:
            continue
        rows.append({"method": r["method"], "d": r["d"], "seed": r["seed"],
                     "lambda_local": r.get("lambda_local"), "lambda_global": r.get("lambda_global"),
                     **{k: m.get(k) for k in METRICS}})
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    keys = ["method", "d", "lambda_local", "lambda_global"]
    for key, g in df.groupby(keys, sort=True, dropna=False):
        row = dict(zip(keys, key))
        for lam in ("lambda_local", "lambda_global"):
            row[lam] = "" if pd.isna(row[lam]) else row[lam]
        row["n_seeds"] = g["seed"].nunique()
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
    ap.add_argument("--subdir", default="", help="e.g. search/full for the weight search")
    args = ap.parse_args()
    df = load(args.results_dir, args.split, args.subdir)
    if df.empty:
        raise SystemExit(f"No metrics for split '{args.split}'. Run scripts/run_metrics.py first.")
    table = summarise(df)
    tag = "_" + args.subdir.replace("/", "_") if args.subdir else ""
    path = os.path.join(args.results_dir, f"summary_{args.split}{tag}.csv")
    table.to_csv(path, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

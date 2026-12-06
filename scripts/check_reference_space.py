"""
Robustness check: do the global-structure results depend on using the 50 PCs as reference?

All main metrics compare each embedding with the 50 PCs. The PCA baseline *is* the first
2 or 10 of those PCs, so PCA could look better than it is. This script re-scores the two
global metrics (distance correlation, triplet accuracy) against the 2,000 scaled genes
instead, on the validation cells, for seed 0 of every method, and reports both side by side.

    python scripts/run_metrics.py --set full          # main metrics first
    python scripts/check_reference_space.py           # writes results/robustness_reference_val.csv

Validation only; the test split is not touched.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from metrics import distance_spearman, triplet_accuracy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    z = np.load(os.path.join(args.data_dir, "full.npz"), allow_pickle=False)
    val = z["split"] == 1
    pcs = z["pcs"][val].astype(np.float64)
    genes = z["X"][val].astype(np.float64)          # 2,000 scaled genes, validation cells only
    print(f"validation cells: {val.sum()}", flush=True)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, f"*_s{args.seed}.json"))):
        rec = json.load(open(path))
        emb_path = os.path.join(args.emb_dir, rec.get("embedding_file", os.path.basename(path)[:-5] + ".npz"))
        if not os.path.exists(emb_path):
            print(f"skip {os.path.basename(path)}: no embedding", flush=True)
            continue
        e = np.load(emb_path)["emb_val"].astype(np.float64)
        rows.append({
            "method": rec["method"], "d": rec["d"], "seed": rec["seed"],
            "distance_spearman_vs_pcs": distance_spearman(pcs, e),
            "distance_spearman_vs_genes": distance_spearman(genes, e),
            "triplet_accuracy_vs_pcs": triplet_accuracy(pcs, e),
            "triplet_accuracy_vs_genes": triplet_accuracy(genes, e),
        })
        print(f"scored {os.path.basename(path)}", flush=True)

    df = pd.DataFrame(rows).sort_values(["d", "method"]).reset_index(drop=True)
    for d, g in df.groupby("d"):
        a = g["distance_spearman_vs_pcs"].rank(ascending=False)
        b = g["distance_spearman_vs_genes"].rank(ascending=False)
        print(f"d={d}: rank correlation of methods (PCs vs genes): {a.corr(b, method='spearman'):.3f}")
    out = os.path.join(args.results_dir, "robustness_reference_val.csv")
    df.round(4).to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

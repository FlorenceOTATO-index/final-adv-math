"""
Generalization check: how much does each method lose on cells it was not fitted on?

Every method was fitted on training cells only. Test cells were then placed afterwards:
PCA and the autoencoders map them through the same learned function; UMAP, Parametric
UMAP, PaCMAP and t-SNE use their own transform / approximate placement.

For each run this compares the structure scores on training cells with the scores on
test cells, then averages the change over seeds. Both splits are scored on fixed
10,000-cell samples, so the local metrics (which depend on how many cells are in the
sample) are comparable between them. Validation (5,483 cells) is left out of the
comparison for that reason. Cell-type accuracy is left out too: on training cells it is
leave-one-out, on test cells the classifier is fitted on all training cells, so the two
numbers are not measured the same way.

    python scripts/run_metrics.py --set full --include-test
    python scripts/generalization_table.py        # writes results/generalization_test.csv
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["knn_preservation", "trustworthiness", "distance_spearman", "triplet_accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "metrics", "*.json"))):
        r = json.load(open(path))
        m = r["metrics"]
        if "test" not in m:
            continue
        if m["train"]["n_eval_cells"] != m["test"]["n_eval_cells"]:
            raise SystemExit(f"{path}: train and test samples differ in size; gap not comparable")
        row = {"method": r["method"], "d": r["d"], "seed": r["seed"]}
        for k in METRICS:
            row[f"{k}_train"] = m["train"][k]
            row[f"{k}_test"] = m["test"][k]
            row[f"{k}_change"] = m["test"][k] - m["train"][k]
        rows.append(row)
    if not rows:
        raise SystemExit("No test scores yet. Run scripts/run_metrics.py --include-test first.")
    df = pd.DataFrame(rows)

    out = []
    for (method, d), g in df.groupby(["method", "d"], sort=True):
        row = {"method": method, "d": d, "n_seeds": g["seed"].nunique()}
        for k in METRICS:
            row[f"{k}_train"] = round(g[f"{k}_train"].mean(), 4)
            row[f"{k}_test"] = round(g[f"{k}_test"].mean(), 4)
            row[f"{k}_change"] = round(g[f"{k}_change"].mean(), 4)
        row["mean_abs_change"] = round(sum(abs(row[f"{k}_change"]) for k in METRICS) / len(METRICS), 4)
        out.append(row)
    table = pd.DataFrame(out).sort_values(["d", "mean_abs_change"])
    path = os.path.join(args.results_dir, "generalization_test.csv")
    table.to_csv(path, index=False)
    show = ["method", "d", "n_seeds"] + [f"{k}_change" for k in METRICS] + ["mean_abs_change"]
    print(table[show].to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

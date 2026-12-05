"""
Sanity plot: 2-D embedding of the held-out TEST cells, colored by cell type.

    python scripts/plot_embedding.py --method pacmap --seed 0
    python scripts/plot_embedding.py --method umap --seed 0

Reads EMB_DIR/{method}_d2_s{seed}.npz and saves DATA_ROOT/figures/{method}_d2_s{seed}_test.png
(the shared Drive folder). 11 cell types -> a 20-color qualitative map so no two types share
a color.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from data import load_set  # noqa: E402

# 11 clearly different colors (tab20 dark shades first, then extras), one per cell type
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000000"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="pacmap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--out-dir", default=os.path.join(config.DATA_ROOT, "figures"))
    a = ap.parse_args()

    name = f"{a.method}_d2_s{a.seed}"
    e = np.load(os.path.join(a.emb_dir, name + ".npz"))["emb_test"]
    d = load_set("full", data_dir=a.data_dir)
    assert len(e) == len(d["y_test"]), "embedding and labels have different lengths"

    os.makedirs(a.out_dir, exist_ok=True)
    plt.figure(figsize=(7, 6))
    for i, cname in enumerate(d["class_names"]):
        m = d["y_test"] == i
        plt.scatter(e[m, 0], e[m, 1], s=1, color=COLORS[i % len(COLORS)], label=cname)
    plt.legend(markerscale=8, fontsize=7, loc="best", frameon=False)
    plt.title(f"{a.method.upper()} 2-D, held-out test cells ({len(e):,}), seed {a.seed}")
    plt.axis("off")
    plt.tight_layout()
    out = os.path.join(a.out_dir, name + "_test.png")
    plt.savefig(out, dpi=150, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()

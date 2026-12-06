"""
Generalization: how much each method's structure scores change from training cells to new cells
(validation cells by default, held-out test cells with --split test).

For every method and seed, computes (split - train) for trustworthiness (local structure) and
distance_spearman (global structure), then mean ± SD across seeds. Values near 0 mean the
embedding of new cells keeps the structure as well as the embedding of the training cells.

Team rule: the default split is val. Use --split test only for the final pass.

Caveat (val only): train is scored on a 10,000-cell sample and val on all 5,483 cells, and these
metrics depend somewhat on the number of cells scored, so part of each val gap may come from the
sample size; the comparison between methods is still fair (same for every method). Train and
test are both scored on 10,000-cell samples, so the test version does not have this caveat.

Reads only the top-level files results/metrics/{method}_d{d}_s{seed}.json (same rules as
plot_tradeoff.py); the autoencoder versions appear automatically once their metrics exist.

Run from the repo root:
    python scripts/plot_generalization.py                          # d=2, val
    python scripts/plot_generalization.py --d 10 --pdf
    python scripts/plot_generalization.py --split test --pdf       # final pass

Saves config.FIG_DIR/generalization_d{d}_{split}.png (and .pdf with --pdf).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import config  # noqa: E402
from plot_style import METHOD_COLORS, METHOD_LABELS  # noqa: E402
from plot_tradeoff import load_metrics  # noqa: E402

METRICS = [("trustworthiness", "Local: trustworthiness"),
           ("distance_spearman", "Global: distance correlation")]


SPLIT_WORDS = {"val": "validation", "test": "test"}


def summarise(train, val, split="val"):
    """Ordered list of (method, n_seeds, {metric: (mean, sd or None)}) of split - train.
    `val` holds the scores of the chosen split (val or test)."""
    rows = []
    for method in METHOD_LABELS:
        if method not in train or method not in val:
            continue
        seeds = sorted(set(train[method]) & set(val[method]))
        missing = sorted(set(train[method]) ^ set(val[method]))
        if missing:
            print(f"warning: {method}: seeds {missing} have only one of train/{split}, left out")
        if not seeds:
            continue
        stats = {}
        for k, _ in METRICS:
            diff = np.array([val[method][s][k] - train[method][s][k] for s in seeds])
            stats[k] = (diff.mean(), diff.std(ddof=1) if len(diff) > 1 else None)
        rows.append((method, len(seeds), stats))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="new cells to compare with training cells (test: final pass only)")
    ap.add_argument("--pdf", action="store_true", help="also save a PDF")
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--fig-dir", default=config.FIG_DIR)
    args = ap.parse_args()

    keys = [k for k, _ in METRICS]
    train = load_metrics(args.results_dir, args.d, "train", keys)
    val = load_metrics(args.results_dir, args.d, args.split, keys)
    rows = summarise(train, val, args.split)
    word = SPLIT_WORDS[args.split]
    if not rows:
        raise SystemExit(f"No methods with both train and {args.split} metrics for d={args.d}. "
                         "Run scripts/run_metrics.py first.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    xs = np.arange(n)
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * n + 2.5), 5.2), constrained_layout=True)
    for j, (k, label) in enumerate(METRICS):
        means = [s[k][0] for _, _, s in rows]
        sds = [s[k][1] if s[k][1] is not None else 0 for _, _, s in rows]
        colors = [METHOD_COLORS[m] for m, _, _ in rows]
        bars = ax.bar(xs + (j - 0.5) * width, means, width, color=colors, edgecolor="0.25",
                      linewidth=0.6, hatch=None if j == 0 else "///", label=label, zorder=2)
        # error bars only where there is more than one seed
        for x, (m, nseed, s), b in zip(xs, rows, bars):
            if s[k][1] is not None:
                ax.errorbar(b.get_x() + b.get_width() / 2, s[k][0], yerr=s[k][1],
                            color="0.15", capsize=3, lw=1, zorder=3)
    ax.axhline(0, color="0.2", lw=0.9, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([METHOD_LABELS[m] + ("\n(1 seed)" if nseed == 1 else "")
                        for m, nseed, _ in rows], fontsize=9)
    ax.set_ylabel(f"Change from training to {word} cells\n(closer to 0 = generalizes better)")
    ax.set_title(f"Generalization to {word} cells, d = {args.d}\n"
                 f"({word} minus training; mean ± SD over seeds)", fontsize=11)
    # legend shows bar style (solid = local, hatched = global), not method color
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="0.25", label=METRICS[0][1]),
                       Patch(facecolor="white", edgecolor="0.25", hatch="///", label=METRICS[1][1])],
              frameon=False, fontsize=9, loc="best")
    ax.grid(axis="y", alpha=0.25, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    os.makedirs(args.fig_dir, exist_ok=True)
    stem = os.path.join(args.fig_dir, f"generalization_d{args.d}_{args.split}")
    fig.savefig(stem + ".png", dpi=200)
    if args.pdf:
        fig.savefig(stem + ".pdf")
    plt.close(fig)

    def fmt(st):
        return f"{st[0]:+.4f}" if st[1] is None else f"{st[0]:+.4f} ± {st[1]:.4f}"

    w = max(len(METHOD_LABELS[m]) for m, _, _ in rows)
    print(f"\nd = {args.d}: {word} minus training (mean ± SD over seeds)")
    print(f"{'method':<{w}}  n_seeds  {'trustworthiness':<20}  {'distance_spearman':<20}")
    for m, nseed, s in rows:
        print(f"{METHOD_LABELS[m]:<{w}}  {nseed:>7}  {fmt(s['trustworthiness']):<20}  "
              f"{fmt(s['distance_spearman']):<20}")
    print(f"\nsaved {stem}.png" + (f"\nsaved {stem}.pdf" if args.pdf else ""))


if __name__ == "__main__":
    main()

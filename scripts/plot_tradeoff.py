"""
Local vs global structure trade-off: one point per method (mean over seeds, SD error bars).

Reads only the top-level files results/metrics/{method}_d{d}_s{seed}.json (subfolders such as
search/ and results/dev_smoke/ are ignored). Methods are picked up automatically, so the
autoencoder versions (ae, ae_local, ae_global, spae) appear as soon as their metrics exist;
then thin gray lines show the ablation paths ae -> ae_local -> spae and ae -> ae_global -> spae.

Team rule: the default split is val. Use --split test only for the final figure.

Run from the repo root:
    python scripts/plot_tradeoff.py                                   # d=2, val
    python scripts/plot_tradeoff.py --x knn_preservation --y triplet_accuracy
    python scripts/plot_tradeoff.py --d 10 --pdf

Saves config.FIG_DIR/tradeoff_d{d}_{split}_{x}_vs_{y}.png (and .pdf with --pdf).
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import config  # noqa: E402
from plot_style import METHOD_COLORS, METHOD_LABELS  # noqa: E402

METRIC_LABELS = {
    "knn_preservation": "Local structure: k-NN preservation (higher is better)",
    "trustworthiness": "Local structure: trustworthiness (higher is better)",
    "distance_spearman": "Global structure: distance correlation (higher is better)",
    "triplet_accuracy": "Global structure: triplet accuracy (higher is better)",
    "celltype_accuracy": "Cell-type k-NN accuracy (higher is better)",
}
SPLIT_NAMES = {"train": "training cells", "val": "validation cells", "test": "held-out test cells"}
ABLATION_PATHS = [("ae", "ae_local", "spae"), ("ae", "ae_global", "spae")]
NAME_RE = re.compile(r"^(?P<method>[a-z0-9_]+)_d(?P<d>\d+)_s(?P<seed>\d+)\.json$")


def load_metrics(results_dir, d, split, metrics):
    """{method: {seed: {metric: value}}} from top-level results/metrics/*.json only."""
    out, skipped = {}, []
    for path in sorted(glob.glob(os.path.join(results_dir, "metrics", "*.json"))):
        if not os.path.isfile(path):
            continue
        fname = os.path.basename(path)
        m = NAME_RE.match(fname)
        if not m:
            continue  # e.g. *_dev5k.json
        if int(m["d"]) != d:
            continue
        with open(path) as f:
            r = json.load(f)
        if (r.get("method"), r.get("d"), r.get("seed")) != (m["method"], int(m["d"]), int(m["seed"])):
            skipped.append(f"{fname}: method/d/seed inside the file do not match its name")
            continue
        if r["method"] not in METHOD_LABELS:
            skipped.append(f"{fname}: unknown method '{r['method']}' (add it to plot_style.py)")
            continue
        vals = r.get("metrics", {}).get(split)
        if vals is None:
            skipped.append(f"{fname}: no '{split}' split")
            continue
        missing = [k for k in metrics if k not in vals]
        if missing:
            skipped.append(f"{fname}: missing {missing}")
            continue
        out.setdefault(r["method"], {})[r["seed"]] = {k: float(vals[k]) for k in metrics}
    for s in skipped:
        print(f"warning: skipped {s}", flush=True)
    return out


def summarise(data, metrics):
    """Ordered list of (method, n_seeds, {metric: (mean, sd or None)})."""
    rows = []
    for method in METHOD_LABELS:  # fixed plot order
        if method not in data:
            continue
        seeds = data[method]
        stats = {}
        for k in metrics:
            v = np.array([seeds[s][k] for s in sorted(seeds)])
            stats[k] = (v.mean(), v.std(ddof=1) if len(v) > 1 else None)
        rows.append((method, len(seeds), stats))
    return rows


def _segments(rows, x, y, means):
    """Error bars (weight 1) and thin ablation lines (weight 0.5) as
    (x0, y0, x1, y1, weight) in data coordinates."""
    segs = []
    for _, _, s in rows:
        (mx, sx), (my, sy) = s[x], s[y]
        if sx:
            segs.append((mx - sx, my, mx + sx, my, 1.0))
        if sy:
            segs.append((mx, my - sy, mx, my + sy, 1.0))
    for path in ABLATION_PATHS:
        for a, b in zip(path, path[1:]):
            if a in means and b in means:
                segs.append((*means[a], *means[b], 0.5))
    return segs


def place_labels(ax, fig, rows, x, y, segs=()):
    """Greedy label placement: for each point try several offsets and keep the one whose text
    box overlaps the fewest markers, already placed labels, error bars and ablation lines."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform([(s[x][0], s[y][0]) for _, _, s in rows])
    # each error bar / line sampled as points in display coordinates
    seg_pts = [(ax.transData.transform(np.linspace((x0, y0), (x1, y1), 40)), w)
               for x0, y0, x1, y1, w in segs]
    point_r = 7  # px: keep labels this far from any marker
    offsets = [(10, 8), (10, -8), (-10, 8), (-10, -8), (0, 14), (0, -14), (14, 0), (-14, 0),
               (18, 14), (18, -14), (-18, 14), (-18, -14), (0, 22), (0, -22)]
    align = {1: "left", -1: "right", 0: "center"}
    placed = []
    axbox = ax.get_window_extent(renderer)
    for i, (method, _, s) in enumerate(rows):
        best = None
        for dx, dy in offsets:
            t = ax.annotate(METHOD_LABELS[method], (s[x][0], s[y][0]), xytext=(dx, dy),
                            textcoords="offset points", fontsize=9,
                            ha=align[int(np.sign(dx))],
                            va="bottom" if dy > 0 else "top" if dy < 0 else "center")
            bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
            cost = 3 * sum(bb.x0 - point_r < px < bb.x1 + point_r and
                           bb.y0 - point_r < py < bb.y1 + point_r for px, py in pts)
            cost += sum(bb.overlaps(o) for o in placed) * 2
            cost += sum(w for sp, w in seg_pts
                        if ((sp[:, 0] > bb.x0) & (sp[:, 0] < bb.x1) &
                            (sp[:, 1] > bb.y0) & (sp[:, 1] < bb.y1)).any())
            # ambiguity: the label's nearest marker must be its own point
            cx = min(max(pts[i][0], bb.x0), bb.x1)
            cy = min(max(pts[i][1], bb.y0), bb.y1)
            own = np.hypot(cx - pts[i][0], cy - pts[i][1])
            for j, (px, py) in enumerate(pts):
                if j != i:
                    nx, ny = min(max(px, bb.x0), bb.x1), min(max(py, bb.y0), bb.y1)
                    if np.hypot(nx - px, ny - py) < own + 4:
                        cost += 2
            cost += 0 if (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and
                          axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1) else 3
            t.remove()
            if best is None or cost < best[0]:
                best = (cost, dx, dy, bb)
            if cost == 0:
                break
        _, dx, dy, bb = best
        ax.annotate(METHOD_LABELS[method], (s[x][0], s[y][0]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, ha=align[int(np.sign(dx))],
                    va="bottom" if dy > 0 else "top" if dy < 0 else "center")
        placed.append(bb)


def fmt(stat):
    mean, sd = stat
    return f"{mean:.4f}" if sd is None else f"{mean:.4f} ± {sd:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--x", default="trustworthiness", choices=list(METRIC_LABELS))
    ap.add_argument("--y", default="distance_spearman", choices=list(METRIC_LABELS))
    ap.add_argument("--pdf", action="store_true", help="also save a PDF")
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--fig-dir", default=config.FIG_DIR)
    args = ap.parse_args()
    if args.x == args.y:
        ap.error("--x and --y must be different metrics")

    data = load_metrics(args.results_dir, args.d, args.split, [args.x, args.y])
    if not data:
        raise SystemExit(f"No metrics files for d={args.d}, split={args.split}. "
                         "Run scripts/run_metrics.py first.")
    rows = summarise(data, [args.x, args.y])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    means = {m: (s[args.x][0], s[args.y][0]) for m, _, s in rows}
    for path in ABLATION_PATHS:
        for a, b in zip(path, path[1:]):
            if a in means and b in means:
                ax.plot(*zip(means[a], means[b]), color="0.65", lw=0.9, zorder=1)
    for method, n, s in rows:
        (mx, sx), (my, sy) = s[args.x], s[args.y]
        ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="o", ms=8, color=METHOD_COLORS[method],
                    mec="0.2", mew=0.6, ecolor=METHOD_COLORS[method], elinewidth=1.2,
                    capsize=3, zorder=3)
    ax.margins(0.12)
    ax.set_xlabel(METRIC_LABELS[args.x])
    ax.set_ylabel(METRIC_LABELS[args.y])
    ax.set_title(f"Local vs global structure: {SPLIT_NAMES[args.split]}, d = {args.d}\n"
                 f"(mean ± SD over seeds; no error bar = 1 seed)", fontsize=11)
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    place_labels(ax, fig, rows, args.x, args.y, _segments(rows, args.x, args.y, means))

    os.makedirs(args.fig_dir, exist_ok=True)
    stem = os.path.join(args.fig_dir, f"tradeoff_d{args.d}_{args.split}_{args.x}_vs_{args.y}")
    fig.savefig(stem + ".png", dpi=200)
    if args.pdf:
        fig.savefig(stem + ".pdf")
    plt.close(fig)

    w = max(len(METHOD_LABELS[m]) for m, _, _ in rows)
    print(f"\nd = {args.d}, split = {args.split}")
    print(f"{'method':<{w}}  n_seeds  {args.x:<20}  {args.y:<20}")
    for method, n, s in rows:
        print(f"{METHOD_LABELS[method]:<{w}}  {n:>7}  {fmt(s[args.x]):<20}  {fmt(s[args.y]):<20}")
    print(f"\nsaved {stem}.png" + (f"\nsaved {stem}.pdf" if args.pdf else ""))


if __name__ == "__main__":
    main()

"""
Plot a 2-D embedding: training cells next to validation cells (default) or held-out test
cells (--split test), colored by cell type.

Each cell type has one fixed color (CELLTYPE_COLORS below), so figures from different methods
can be compared directly. Both panels share the same axis limits.

Team rule: the default split is val. Use --split test only for the final pass.

Reads EMB_DIR/{method}_d2_s{seed}{suffix}.npz (keys emb_train, emb_val, emb_test) and writes
FIG_DIR/{method}_d2_s{seed}{suffix}_{split}.png (and .pdf with --pdf), so val and test figures
never overwrite each other. With --split test, a file without emb_test (autoencoder runs before
the final pass) falls back to the validation cells, saved with _val, and a note is printed.
Method names come from plot_style.METHOD_LABELS.

Run from the repo root:
    python scripts/plot_embeddings.py --methods pacmap
    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap
    python scripts/plot_embeddings.py --methods pumap --set dev5k
    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap --split test   # final
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
from data import load_set  # noqa: E402
from plot_style import METHOD_LABELS  # noqa: E402

# One fixed color per cell type, used in every figure. Keyed by name, not label index,
# so the mapping cannot shift if the label order ever changes.
CELLTYPE_COLORS = {
    "CD14+ Monocyte": "#E15759",
    "CD19+ B": "#4E79A7",
    "CD34+": "#9C755F",
    "CD4+ T Helper2": "#B07AA1",
    "CD4+/CD25 T Reg": "#FF9DA7",
    "CD4+/CD45RA+/CD25- Naive T": "#59A14F",
    "CD4+/CD45RO+ Memory": "#8CD17D",
    "CD56+ NK": "#F28E2B",
    "CD8+ Cytotoxic T": "#76B7B2",
    "CD8+/CD45RA+ Naive Cytotoxic": "#EDC948",
    "Dendritic": "#3B3B3B",
}



def scatter(ax, emb, y, colors, title, rng):
    order = rng.permutation(len(emb))  # random draw order: no cell type always sits on top
    size = 1.5 if len(emb) > 20000 else 4
    ax.scatter(emb[order, 0], emb[order, 1], c=colors[y[order]], s=size, linewidths=0,
               alpha=0.8, rasterized=True)
    ax.set_title(f"{title} (n = {len(emb):,})", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_one(name, d, emb_dir, fig_dir, pdf, split="val"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path = os.path.join(emb_dir, name + ".npz")
    if not os.path.exists(path):
        print(f"missing {path}, skipped", flush=True)
        return
    z = np.load(path)
    emb_tr = z["emb_train"]
    if split == "test" and "emb_test" not in z.files:
        # e.g. autoencoder runs made without --export-test: show validation cells instead
        print(f"note: {name} has no emb_test; plotting validation cells instead", flush=True)
        split = "val"
    if split == "test":
        emb_te, y_te, right_title = z["emb_test"], d["y_test"], "Test cells"
    else:
        emb_te, y_te, right_title = z["emb_val"], d["y_val"], "Validation cells"
    if emb_tr.shape[1] != 2:
        print(f"{name} is {emb_tr.shape[1]}-D, not 2-D, skipped", flush=True)
        return
    if len(emb_tr) != len(d["y_train"]) or len(emb_te) != len(y_te):
        raise ValueError(f"{name}: embedding sizes do not match the loaded data set "
                         f"(check --set)")

    names = d["class_names"]
    missing = [c for c in names if c not in CELLTYPE_COLORS]
    if missing:
        raise KeyError(f"no fixed color for cell types: {missing}")
    colors = np.array([CELLTYPE_COLORS[c] for c in names])

    allpts = np.vstack([emb_tr, emb_te])
    lo, hi = np.percentile(allpts, [0.1, 99.9], axis=0)  # ignore a few far outliers
    pad = 0.05 * (hi - lo)

    method = name.split("_d")[0]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    scatter(axes[0], emb_tr, d["y_train"], colors, "Training cells", rng)
    scatter(axes[1], emb_te, y_te, colors, right_title, rng)
    for ax in axes:
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    handles = [Line2D([], [], marker="o", ls="", color=CELLTYPE_COLORS[c], markersize=6, label=c)
               for c in names]
    fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize=9,
               title="Cell type", title_fontsize=10)
    fig.suptitle(f"{METHOD_LABELS.get(method, method)}: {name}", fontsize=12)

    os.makedirs(fig_dir, exist_ok=True)
    out = os.path.join(fig_dir, f"{name}_{split}.png")
    fig.savefig(out, dpi=200)
    if pdf:
        fig.savefig(os.path.join(fig_dir, f"{name}_{split}.pdf"), dpi=300)
    plt.close(fig)
    print(f"saved {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True, help="comma-separated, e.g. pacmap,umap,pumap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", default="full", choices=["full", "dev5k", "sub20k"])
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="right panel: validation cells (default) or test cells (final pass only)")
    ap.add_argument("--pdf", action="store_true", help="also save a PDF")
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--fig-dir", default=config.FIG_DIR)
    args = ap.parse_args()

    d = load_set(args.set, data_dir=args.data_dir)
    suffix = "" if args.set == "full" else f"_{args.set}"
    for method in args.methods.split(","):
        plot_one(f"{method.strip()}_d2_s{args.seed}{suffix}", d, args.emb_dir, args.fig_dir,
                 args.pdf, args.split)


if __name__ == "__main__":
    main()

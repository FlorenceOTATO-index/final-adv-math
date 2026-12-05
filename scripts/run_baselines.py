"""
PCA, UMAP and t-SNE baselines on the processed Zheng68k data (same output format as run_pacmap.py).

Protocol (identical for every method, so the held-out comparison is fair):
  - fit on the TRAINING cells only; validation and test cells are embedded afterwards
  - PCA: fit on the 2,000 scaled genes (X_train), d components; val/test via pca.transform
         (exact, deterministic -> one run, saved as seed 0)
  - UMAP (umap-learn): fit on the 50 PCs; val/test via umap.transform (approximate)
  - t-SNE (openTSNE, FFT method): 2-D only; fit on the 50 PCs; val/test via
         embedding.transform (approximate; openTSNE places new points against the fixed
         training embedding)
Outputs: EMB_DIR/{method}_d{d}_s{seed}.npz with emb_train / emb_val / emb_test, and
         results/{method}_d{d}_s{seed}.json with config, timings and machine info.
Runs that already have both files are skipped, so the script can be restarted.

Run from the repo root (DATA220_DRIVE set, or pass --data-dir / --emb-dir):
    caffeinate -i python scripts/run_baselines.py --methods pca,umap,tsne
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from data import load_set  # noqa: E402

UMAP_N_NEIGHBORS = 15     # umap-learn defaults
UMAP_MIN_DIST = 0.1
TSNE_PERPLEXITY = 30      # openTSNE defaults


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def run_pca(d, dim, seed):
    from sklearn.decomposition import PCA
    m = PCA(n_components=dim, svd_solver="full")
    t0 = time.time()
    tr = m.fit_transform(d["X_train"])
    t_fit = time.time() - t0
    t0 = time.time()
    va, te = m.transform(d["X_val"]), m.transform(d["X_test"])
    cfg = {"input": "2,000 scaled HVGs (X_*)", "svd_solver": "full",
           "new_cells": "pca.transform (exact)"}
    return tr, va, te, t_fit, time.time() - t0, cfg


def run_umap(d, dim, seed):
    import umap
    m = umap.UMAP(n_components=dim, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
                  random_state=seed)
    t0 = time.time()
    tr = m.fit_transform(d["pcs_train"])
    t_fit = time.time() - t0
    t0 = time.time()
    va, te = m.transform(d["pcs_val"]), m.transform(d["pcs_test"])
    cfg = {"input": "50 PCs (pcs_*)", "n_neighbors": UMAP_N_NEIGHBORS, "min_dist": UMAP_MIN_DIST,
           "new_cells": "umap.transform (approximate)",
           "note": "random_state set for reproducibility, which disables UMAP's parallelism"}
    return tr, va, te, t_fit, time.time() - t0, cfg


def run_tsne(d, dim, seed):
    from openTSNE import TSNE
    if dim != 2:
        raise ValueError("t-SNE is run in 2-D only (openTSNE's FFT method supports up to 2-D)")
    m = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, random_state=seed, n_jobs=-1)
    t0 = time.time()
    emb = m.fit(d["pcs_train"])
    t_fit = time.time() - t0
    t0 = time.time()
    va, te = emb.transform(d["pcs_val"]), emb.transform(d["pcs_test"])
    cfg = {"input": "50 PCs (pcs_*)", "perplexity": TSNE_PERPLEXITY, "initialization": "pca",
           "negative_gradient_method": "fft (auto)",
           "new_cells": "openTSNE TSNEEmbedding.transform (approximate)"}
    return np.asarray(emb), np.asarray(va), np.asarray(te), t_fit, time.time() - t0, cfg


RUNNERS = {"pca": run_pca, "umap": run_umap, "tsne": run_tsne}
DEFAULT_DIMS = {"pca": [2, 10], "umap": [2, 10], "tsne": [2]}
DEFAULT_SEEDS = {"pca": [0], "umap": [0, 1, 2, 3, 4], "tsne": [0, 1, 2, 3, 4]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="full", choices=["full", "dev5k", "sub20k"])
    ap.add_argument("--methods", default="pca,umap,tsne")
    ap.add_argument("--seeds", default=None, help="override, e.g. 0,1 (PCA always uses seed 0)")
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"))
    args = ap.parse_args()

    os.makedirs(args.emb_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    d = load_set(args.set, data_dir=args.data_dir)
    print(f"Loaded {args.set}: train {d['X_train'].shape[0]:,}, val {d['X_val'].shape[0]:,}, "
          f"test {d['X_test'].shape[0]:,}", flush=True)
    suffix = "" if args.set == "full" else f"_{args.set}"

    for method in [m.strip() for m in args.methods.split(",")]:
        seeds = DEFAULT_SEEDS[method]
        if args.seeds and method != "pca":
            seeds = [int(s) for s in args.seeds.split(",")]
        for dim in DEFAULT_DIMS[method]:
            for seed in seeds:
                name = f"{method}_d{dim}_s{seed}{suffix}"
                emb_path = os.path.join(args.emb_dir, name + ".npz")
                json_path = os.path.join(args.results_dir, name + ".json")
                if os.path.exists(emb_path) and os.path.exists(json_path):
                    print(f"skip {name} (done)", flush=True)
                    continue
                print(f"run {name} ...", flush=True)
                tr, va, te, t_fit, t_new, cfg = RUNNERS[method](d, dim, seed)
                np.savez(emb_path, emb_train=np.asarray(tr, np.float32),
                         emb_val=np.asarray(va, np.float32), emb_test=np.asarray(te, np.float32))
                rec = {"method": method, "dataset": args.set, "d": dim, "seed": seed,
                       "fit_on": "training cells only", "config": cfg,
                       "fit_time_s": round(t_fit, 2), "embed_val_test_time_s": round(t_new, 2),
                       "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                       "embedding_file": os.path.basename(emb_path), "git_commit": git_commit(),
                       "machine": f"{platform.platform()} | {platform.processor() or platform.machine()} | CPU"}
                with open(json_path, "w") as f:
                    json.dump(rec, f, indent=2)
                print(f"done {name}: fit {t_fit:.1f}s, embed val+test {t_new:.1f}s", flush=True)


if __name__ == "__main__":
    main()

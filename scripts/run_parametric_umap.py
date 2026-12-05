"""
Parametric UMAP baseline on the processed Zheng68k data.

For each dimension d (default: 2) and seed (default: 0-4):
  - fit ParametricUMAP on the training cells' 50 PCs (same input space as the other baselines),
  - embed validation and held-out test cells with transform(). The encoder is a neural network,
    so this is a direct mapping of new cells, not an approximation,
  - save the embeddings to EMB_DIR/pumap_d{d}_s{seed}.npz and a small JSON record with
    config, timings and machine info to results/pumap_d{d}_s{seed}.json.
Runs that already have both files are skipped, so the script can be restarted after a crash.

TensorFlow training is not bit-for-bit reproducible, even with a fixed seed (thread scheduling,
GPU kernels), so reruns of the same seed can differ slightly.

Run from the repo root:
    caffeinate -i python scripts/run_parametric_umap.py --set full
    # debug run:
    python scripts/run_parametric_umap.py --set dev5k --seeds 0
    # data elsewhere / outputs elsewhere:
    caffeinate -i python scripts/run_parametric_umap.py --set full --data-dir PATH --emb-dir PATH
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


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty():
    """True if any .py file is modified or uncommitted, so git_commit may not be the code that ran."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all",
                                       "--", "*.py"], stderr=subprocess.DEVNULL, text=True)
        return bool(out.strip())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="full", choices=["full", "dev5k", "sub20k"])
    ap.add_argument("--dims", default="2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"))
    args = ap.parse_args()

    import tensorflow as tf
    import umap
    from umap.parametric_umap import ParametricUMAP

    gpus = tf.config.list_physical_devices("GPU")
    device = f"GPU ({len(gpus)})" if gpus else "CPU"

    os.makedirs(args.emb_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    d = load_set(args.set, data_dir=args.data_dir)
    Xtr, Xva, Xte = d["pcs_train"], d["pcs_val"], d["pcs_test"]
    print(f"Loaded {args.set}: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}; "
          f"device {device}", flush=True)

    suffix = "" if args.set == "full" else f"_{args.set}"
    for dim in [int(x) for x in args.dims.split(",")]:
        for seed in [int(x) for x in args.seeds.split(",")]:
            name = f"pumap_d{dim}_s{seed}{suffix}"
            emb_path = os.path.join(args.emb_dir, name + ".npz")
            json_path = os.path.join(args.results_dir, name + ".json")
            if os.path.exists(emb_path) and os.path.exists(json_path):
                print(f"skip {name} (done)", flush=True)
                continue
            print(f"run {name} ...", flush=True)
            tf.keras.utils.set_random_seed(seed)  # seeds Python, NumPy and TensorFlow
            model = ParametricUMAP(n_components=dim, random_state=seed, verbose=False,
                                   keras_fit_kwargs={"verbose": 0})
            t0 = time.time()
            emb_tr = model.fit_transform(Xtr)
            t_fit = time.time() - t0
            t0 = time.time()
            emb_va = model.transform(Xva)
            emb_te = model.transform(Xte)
            t_embed_new = time.time() - t0
            np.savez(emb_path, emb_train=np.asarray(emb_tr, dtype=np.float32),
                     emb_val=np.asarray(emb_va, dtype=np.float32),
                     emb_test=np.asarray(emb_te, dtype=np.float32))
            rec = {
                "method": "pumap", "dataset": args.set, "d": dim, "seed": seed,
                "input": "50 PCs (pcs_train / pcs_val / pcs_test)",
                "config": {"n_neighbors": model.n_neighbors, "min_dist": model.min_dist,
                           "metric": model.metric, "n_epochs": model.n_epochs,
                           "encoder": "umap-learn default (3 x 100-unit dense ReLU)",
                           "new_cells": "ParametricUMAP.transform(X): direct encoder mapping"},
                "reproducibility_note": "TensorFlow training is not bit-for-bit deterministic; "
                                        "results can vary slightly between reruns even with a "
                                        "fixed seed (random_state + tf.keras.utils.set_random_seed).",
                "fit_time_s": round(t_fit, 2),
                "embed_val_test_time_s": round(t_embed_new, 2),
                "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_test": int(len(Xte)),
                "embedding_file": os.path.basename(emb_path),
                "git_commit": git_commit(),
                "git_dirty": git_dirty(),
                "machine": f"{platform.platform()} | {platform.processor() or platform.machine()} "
                           f"| {device}",
                "umap_version": getattr(umap, "__version__", "unknown"),
                "tensorflow_version": tf.__version__,
            }
            with open(json_path, "w") as f:
                json.dump(rec, f, indent=2)
            print(f"done {name}: fit {t_fit:.1f}s, embed val+test {t_embed_new:.1f}s", flush=True)


if __name__ == "__main__":
    main()

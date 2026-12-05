"""
PaCMAP baseline on the processed Zheng68k data.

For each dimension d in {2, 10} and seed in 0-4:
  - fit PaCMAP on the training cells' 50 PCs (same input space as the other baselines),
  - embed validation and held-out test cells with PaCMAP's transform() (approximate:
    PaCMAP is nonparametric, so new cells are placed relative to the training embedding),
  - save the embeddings to EMB_DIR/pacmap_d{d}_s{seed}.npz and a small JSON record with
    config, timings and machine info to results/pacmap_d{d}_s{seed}.json.
Runs that already have both files are skipped, so the script can be restarted after a crash.

Run from the repo root:
    caffeinate -i python scripts/run_pacmap.py --set full
    # data elsewhere / outputs elsewhere:
    caffeinate -i python scripts/run_pacmap.py --set full --data-dir PATH --emb-dir PATH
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

N_NEIGHBORS = 10      # PaCMAP defaults (Wang et al., 2021)
MN_RATIO = 0.5
FP_RATIO = 2.0


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="full", choices=["full", "dev5k", "sub20k"])
    ap.add_argument("--dims", default="2,10")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"))
    args = ap.parse_args()

    import pacmap

    os.makedirs(args.emb_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    d = load_set(args.set, data_dir=args.data_dir)
    Xtr, Xva, Xte = d["pcs_train"], d["pcs_val"], d["pcs_test"]
    print(f"Loaded {args.set}: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}", flush=True)

    suffix = "" if args.set == "full" else f"_{args.set}"
    for dim in [int(x) for x in args.dims.split(",")]:
        for seed in [int(x) for x in args.seeds.split(",")]:
            name = f"pacmap_d{dim}_s{seed}{suffix}"
            emb_path = os.path.join(args.emb_dir, name + ".npz")
            json_path = os.path.join(args.results_dir, name + ".json")
            if os.path.exists(emb_path) and os.path.exists(json_path):
                print(f"skip {name} (done)", flush=True)
                continue
            print(f"run {name} ...", flush=True)
            model = pacmap.PaCMAP(n_components=dim, n_neighbors=N_NEIGHBORS, MN_ratio=MN_RATIO,
                                  FP_ratio=FP_RATIO, random_state=seed, save_tree=True)
            t0 = time.time()
            emb_tr = model.fit_transform(Xtr, init="pca")
            t_fit = time.time() - t0
            t0 = time.time()
            emb_va = model.transform(Xva, basis=Xtr)
            emb_te = model.transform(Xte, basis=Xtr)
            t_embed_new = time.time() - t0
            np.savez(emb_path, emb_train=emb_tr.astype(np.float32), emb_val=emb_va.astype(np.float32),
                     emb_test=emb_te.astype(np.float32))
            rec = {
                "method": "pacmap", "dataset": args.set, "d": dim, "seed": seed,
                "input": "50 PCs (pcs_train / pcs_val / pcs_test)",
                "config": {"n_neighbors": N_NEIGHBORS, "MN_ratio": MN_RATIO, "FP_ratio": FP_RATIO,
                           "init": "pca", "save_tree": True,
                           "new_cells": "PaCMAP.transform(X, basis=train PCs), approximate"},
                "fit_time_s": round(t_fit, 2),
                "embed_val_test_time_s": round(t_embed_new, 2),
                "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_test": int(len(Xte)),
                "embedding_file": os.path.basename(emb_path),
                "git_commit": git_commit(),
                "machine": f"{platform.platform()} | {platform.processor() or platform.machine()} | CPU",
                "pacmap_version": getattr(pacmap, "__version__", "unknown"),
            }
            with open(json_path, "w") as f:
                json.dump(rec, f, indent=2)
            print(f"done {name}: fit {t_fit:.1f}s, embed val+test {t_embed_new:.1f}s", flush=True)


if __name__ == "__main__":
    main()

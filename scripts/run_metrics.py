"""
Score saved embeddings with metrics.evaluate_embedding (one function for every method).

For each run record results/{method}_d{d}_s{seed}.json whose embedding file
EMB_DIR/{embedding_file} exists, it compares the embedding with the 50 PCs
(the shared "original" space) and writes results/metrics/{same name}.json.
Run records are never modified. Finished metrics files are skipped.

Splits: by default train and val only. The held-out test split is scored only with
--include-test, for the final table (team rule: no peeking at test results earlier).
Cell-type accuracy on val/test uses a k-NN classifier fitted on the training cells'
embedding (the held-out setting); on train it is leave-one-out.

Run from the repo root:
    python scripts/run_metrics.py --set full                  # all runs, train + val
    python scripts/run_metrics.py --set full --method pacmap  # one method
    python scripts/run_metrics.py --set full --include-test   # final table only
    python scripts/run_metrics.py --set full --subdir search/full   # Melody's weight-search runs
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config  # noqa: E402
from metrics import evaluate_embedding  # noqa: E402


def load_pcs(name, data_dir):
    """Light version of data.load_set: reads only the 50 PCs, labels and split
    (np.load on an .npz reads arrays lazily, so the 2,000-gene matrix is never loaded).
    Row order matches load_set."""
    z = np.load(os.path.join(data_dir, f"{name}.npz"), allow_pickle=False)
    pcs, y, split = z["pcs"], z["y"], z["split"]
    out = {}
    for code, part in ((0, "train"), (1, "val"), (2, "test")):
        m = split == code
        out[f"pcs_{part}"], out[f"y_{part}"] = pcs[m], y[m]
    return out


def score_run(record, emb, d, include_test, splits=None):
    out = {}
    z_tr, y_tr = emb["emb_train"], d["y_train"]
    if splits is None:
        splits = ["train", "val"] + (["test"] if include_test else [])
    for split in splits:
        z = emb[f"emb_{split}"]
        x, y = d[f"pcs_{split}"], d[f"y_{split}"]
        if z.shape[0] != x.shape[0]:
            raise ValueError(f"{record['method']} {split}: embedding has {z.shape[0]} rows, "
                             f"data has {x.shape[0]}")
        t0 = time.time()
        if split == "train":
            m = evaluate_embedding(x, z, y)
        else:
            m = evaluate_embedding(x, z, y, train_embedding=z_tr, train_labels=y_tr)
        m["metrics_time_s"] = round(time.time() - t0, 2)
        out[split] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="full", choices=["full", "dev5k", "sub20k"])
    ap.add_argument("--method", default=None, help="only runs whose name starts with this")
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--emb-dir", default=config.EMB_DIR)
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--redo", action="store_true", help="recompute finished metrics files")
    ap.add_argument("--subdir", default="", help="run records in results/<subdir>, e.g. search/full "
                    "for the autoencoder weight search; scores go to results/metrics/<subdir>")
    args = ap.parse_args()

    out_dir = os.path.join(args.results_dir, "metrics", args.subdir)
    os.makedirs(out_dir, exist_ok=True)
    d = load_pcs(args.set, args.data_dir)
    suffix = "" if args.set == "full" else f"_{args.set}"

    pattern = os.path.join(args.results_dir, args.subdir, f"{args.method or ''}*.json")
    for path in sorted(glob.glob(pattern)):
        name = os.path.splitext(os.path.basename(path))[0]
        if suffix and not name.endswith(suffix):
            continue
        if not suffix and name.endswith(("_dev5k", "_sub20k")):
            continue
        with open(path) as f:
            record = json.load(f)
        emb_path = os.path.join(args.emb_dir, record.get("embedding_file", name + ".npz"))
        out_path = os.path.join(out_dir, name + ".json")
        if args.include_test and record.get("test_exported") is False:
            print(f"skip {name}: run was made without --export-test (no test embedding)", flush=True)
            continue
        if not os.path.exists(emb_path):
            print(f"skip {name}: no embedding at {emb_path}", flush=True)
            continue
        done = None
        if os.path.exists(out_path) and not args.redo:
            with open(out_path) as f:
                done = json.load(f)
            if not args.include_test or "test" in done["metrics"]:
                print(f"skip {name} (done)", flush=True)
                continue
        emb = np.load(emb_path)
        if done is not None:
            # Train/val already scored: add only the test split, leaving the earlier scores untouched.
            print(f"add test {name} ...", flush=True)
            done["metrics"].update(score_run(record, emb, d, True, splits=["test"]))
            with open(out_path, "w") as f:
                json.dump(done, f, indent=2)
            print(f"  wrote {out_path}", flush=True)
            continue
        print(f"score {name} ...", flush=True)
        result = {
            "method": record["method"], "d": record["d"], "seed": record["seed"],
            "dataset": args.set, "original_space": "50 PCs",
            "lambda_local": record.get("config", {}).get("lambda_local"),
            "lambda_global": record.get("config", {}).get("lambda_global"),
            "metrics": score_run(record, emb, d, args.include_test),
            "run_record": os.path.basename(path),
        }
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

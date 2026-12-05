"""Train the team's four AE versions; grid trials never embed the test split.

Development (all four versions, seed 0):
    python scripts/run_autoencoder.py --set dev5k --seeds 0 --device cpu

Melody's validation grid (2-D, seed 0; no automatic winner):
    python scripts/run_autoencoder.py --set full --grid --seeds 0 --device cuda

After the team selects weights using Jue's validation metrics, run each version
with those explicit weights and --export-test. See docs/AUTOENCODER_HANDOFF.md.
"""
import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from autoencoder import encode, train_autoencoder  # noqa: E402
from data import load_set  # noqa: E402

VERSIONS = {"ae": (False, False), "ae_local": (True, False),
            "ae_global": (False, True), "spae": (True, True)}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_value(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, obj):
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2, allow_nan=False).encode("utf-8")))


def trial_weights(version, grid, local_weight, global_weight):
    use_local, use_global = VERSIONS[version]
    locals_ = config.AE_WEIGHT_GRID if use_local and grid else (local_weight if use_local else 0.0,)
    globals_ = config.AE_WEIGHT_GRID if use_global and grid else (global_weight if use_global else 0.0,)
    return itertools.product(locals_, globals_)


def main(argv=None):
    defaults = config.AEConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=("dev5k", "sub20k", "full"), default="dev5k")
    ap.add_argument("--versions", default=",".join(VERSIONS))
    ap.add_argument("--dims", default="2", help="Comma-separated 2 and/or 10")
    ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    ap.add_argument("--lambda-local", type=float, choices=config.AE_WEIGHT_GRID, default=1.0)
    ap.add_argument("--lambda-global", type=float, choices=config.AE_WEIGHT_GRID, default=1.0)
    ap.add_argument("--grid", action="store_true", help="Save every weight trial, without selecting a winner")
    ap.add_argument("--export-test", action="store_true", help="Only after validation-based weight selection")
    ap.add_argument("--epochs", type=int, default=defaults.max_epochs)
    ap.add_argument("--patience", type=int, default=defaults.patience)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--threads", type=int, default=4, help="CPU intra-op threads; record the value with every run")
    ap.add_argument("--data-dir", type=Path, default=Path(config.DATA_DIR))
    ap.add_argument("--emb-dir", type=Path, default=Path(config.EMB_DIR))
    ap.add_argument("--model-dir", type=Path, default=Path(config.MODEL_DIR))
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--overwrite", action="store_true", help="Replace this exact run's existing files")
    args = ap.parse_args(argv)
    versions = args.versions.split(",")
    try:
        dims = [int(x) for x in args.dims.split(",")]
        seeds = [int(x) for x in args.seeds.split(",")]
    except ValueError:
        ap.error("dims and seeds must be comma-separated integers")
    if not versions or any(v not in VERSIONS for v in versions) or len(set(versions)) != len(versions):
        ap.error("versions must be distinct entries from " + ", ".join(VERSIONS))
    if not dims or any(d not in (2, 10) for d in dims) or len(set(dims)) != len(dims):
        ap.error("dims must be distinct entries from 2,10")
    if not seeds or any(s not in config.SEEDS for s in seeds) or len(set(seeds)) != len(seeds):
        ap.error("seeds must be distinct entries from 0,1,2,3,4")
    if not 1 <= args.epochs <= defaults.max_epochs or args.patience < 1 or args.threads < 1:
        ap.error("epochs must be 1-200; patience and threads must be positive")
    if args.grid and args.export_test:
        ap.error("grid trials cannot export test embeddings")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is not available; install the CUDA PyTorch build on Melody's machine")
    if device == "mps" and not torch.backends.mps.is_available():
        ap.error("MPS is not available")
    torch.set_num_threads(args.threads)
    data = load_set(args.set, data_dir=str(args.data_dir))
    if data["X_train"].shape[1] != 2000:
        ap.error("Expected the shared 2,000-HVG data; do not regenerate preprocessing")
    data_hashes = {name: file_sha256(args.data_dir / name) for name in (args.set + ".npz", "meta.json")}
    source_hashes = {name: file_sha256(ROOT / name) for name in
                     ("autoencoder.py", "config.py", "data.py", "scripts/run_autoencoder.py")}
    source_commit = git_value("rev-parse", "HEAD") or "unknown"
    source_dirty = git_value("status", "--porcelain", "--untracked-files=all", "--", "*.py")
    print(f"Loaded {args.set}: train={len(data['X_train'])}, val={len(data['X_val'])}; device={device}", flush=True)
    if args.grid:
        print("Validation grid: no test embeddings and no automatic weight selection.", flush=True)
    summary = []
    for dim, seed, version in itertools.product(dims, seeds, versions):
        for local_weight, global_weight in trial_weights(version, args.grid, args.lambda_local, args.lambda_global):
            cfg = replace(defaults, latent_dim=dim, seed=seed, device=device,
                          max_epochs=args.epochs, patience=args.patience,
                          lambda_local=local_weight, lambda_global=global_weight)
            name = f"{version}_d{dim}_s{seed}" + ("" if args.set == "full" else "_" + args.set)
            subdir = Path("search") / args.set if args.grid else Path()
            if args.grid:
                name += f"_ll{local_weight:g}_lg{global_weight:g}".replace(".", "p")
            emb_path = args.emb_dir / subdir / (name + ".npz")
            model_path = args.model_dir / subdir / (name + ".pt")
            json_path = args.results_dir / subdir / (name + ".json")
            signature = {"dataset": args.set, "method": version, "config": asdict(cfg),
                         "data_sha256": data_hashes, "source_sha256": source_hashes,
                         "test_exported": args.export_test, "threads": args.threads,
                         "phase": "validation_grid" if args.grid else "explicit_weights"}
            # Normalize tuples before comparing with a JSON record.
            signature = json.loads(json.dumps(signature))
            paths = (emb_path, model_path, json_path)
            if any(p.exists() for p in paths) and not args.overwrite:
                if all(p.exists() for p in paths):
                    previous = json.loads(json_path.read_text())
                    if previous.get("run_signature") == signature:
                        print(f"skip {name} (matching completed run)", flush=True)
                        summary.append({"run": name, "status": "skipped"})
                        continue
                raise FileExistsError(f"Existing/partial or incompatible output: {name}. "
                                      "Use a separate output directory, or --overwrite for your own files.")
            print(f"run {name}: lambda_local={local_weight:g}, lambda_global={global_weight:g}", flush=True)

            def progress(epoch, train, val):
                if epoch == 1 or epoch % 10 == 0:
                    print(f"  epoch {epoch}: train={train['total']:.6f}, val={val['total']:.6f}", flush=True)

            result = train_autoencoder(data, cfg, progress=progress)
            t0 = time.perf_counter()
            embedding = {"emb_train": encode(result.model, data["X_train"], cfg.batch_size)}
            embed_train_time = time.perf_counter() - t0
            t0 = time.perf_counter()
            embedding["emb_val"] = encode(result.model, data["X_val"], cfg.batch_size)
            embed_val_time = time.perf_counter() - t0
            embed_test_time = None
            if args.export_test:
                t0 = time.perf_counter()
                embedding["emb_test"] = encode(result.model, data["X_test"], cfg.batch_size)
                embed_test_time = time.perf_counter() - t0
            checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in result.model.state_dict().items()},
                          "input_dim": int(data["X_train"].shape[1]), "config": asdict(cfg),
                          "best_epoch": result.best_epoch, "run_signature": signature}
            atomic_write(model_path, lambda f: torch.save(checkpoint, f))
            atomic_write(emb_path, lambda f: np.savez(f, **embedding))
            record = {"method": version, "dataset": args.set, "d": dim, "seed": seed,
                      "input": "2,000 scaled HVGs; local/global reference: 50 PCs",
                      "config": asdict(cfg), "phase": signature["phase"],
                      "run_signature": signature, "git_commit": source_commit,
                      "git_dirty": bool(source_dirty) if source_dirty is not None else None,
                      "machine": f"{platform.platform()} | {platform.machine()} | " +
                                 (torch.cuda.get_device_name() if device == "cuda" else device.upper()),
                      "torch_version": torch.__version__, "numpy_version": np.__version__,
                      "cpu_threads": args.threads,
                      "n_train": len(data["X_train"]), "n_val": len(data["X_val"]),
                      "n_test": len(data["X_test"]), "test_exported": args.export_test,
                      "fit_time_s": result.fit_time_s,
                      "embed_train_time_s": embed_train_time,
                      "embed_val_time_s": embed_val_time,
                      "embed_test_time_s": embed_test_time,
                      "embed_val_test_time_s": embed_val_time + embed_test_time if args.export_test else None,
                      "best_epoch": result.best_epoch, "epochs_run": result.epochs_run,
                      "initial_validation": result.initial_validation,
                      "best_validation": result.best_validation, "history": result.history,
                      "parameter_count": sum(p.numel() for p in result.model.parameters()),
                      "embedding_file": str(emb_path.relative_to(args.emb_dir)),
                      "model_file": str(model_path.relative_to(args.model_dir)),
                      "selection_note": "No cross-weight winner selected. Use the team's validation metrics; "
                                        "weighted losses from different weights are not comparable."}
            # Completion marker is written last, after both binary artifacts succeed.
            write_json(json_path, record)
            summary.append({"run": name, "status": "completed", "best_epoch": result.best_epoch,
                            "initial_val_loss": result.initial_validation["total"],
                            "best_val_loss": result.best_validation["total"]})
            print(f"done {name}: best epoch {result.best_epoch}, "
                  f"val {result.initial_validation['total']:.6f} -> {result.best_validation['total']:.6f}, "
                  f"fit {result.fit_time_s:.1f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()

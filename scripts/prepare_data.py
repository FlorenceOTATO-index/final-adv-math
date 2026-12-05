"""
Prepare Zheng68k (10x PBMC 68k) for the DATA 220 Group 4 project.

What this script does, in order:
  1. Load the original 10x Zheng68k counts (raw/filtered_matrices_mex/hg19) and the authors'
     cell-type labels (raw/68k_pbmc_barcodes_annotation.tsv); 11 cell types.
     Falls back to scvelo.datasets.pbmc68k() (spliced + unspliced) if the raw files are missing.
  2. Per-cell quality filter (does not use other cells, so it is applied to all cells).
  3. Split FIRST: stratified 80/20 train/test by cell type, then 10% of train as validation.
  4. Fit every data-dependent step on the training+validation cells only, then apply it to
     the held-out test cells (no leakage into the held-out evaluation):
       - gene filter (expressed in >= 3 fitting cells)
       - normalize to 10,000 counts per cell, log1p (per cell, nothing to fit)
       - top 2,000 highly variable genes (HVGs)
       - z-score scaling with the fitting cells' mean/std, clipped at 10
       - PCA with 50 components
  5. Build the 15-nearest-neighbor table on the 50 PCs of the training cells.
  6. Build a 5K development sample and a 20K backup subsample, stratified by cell type
     inside each split, with their own neighbor tables.
  7. Save everything to DATA_DIR (shared Google Drive folder) as .npz files + meta.json.

Run:
    conda activate sc
    python scripts/prepare_data.py
Output folder: $DATA220_DRIVE/data  (falls back to ./data_out if the variable is not set)
"""
import json
import os
import time

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

# ----------------------------------------------------------------------------- settings
SEED = 42
TEST_FRAC = 0.20          # held-out cells, never used for fitting or tuning
VAL_FRAC = 0.10           # fraction of the training cells used as the validation slice
MIN_GENES = 100           # per-cell QC: at least this many detected genes (light; authors already filtered)
MAX_PCT_MT = 10.0         # per-cell QC: mitochondrial fraction (%) at most this
MAX_QC_DROP = 0.10        # stop if QC would remove more than this fraction of cells
MIN_CELLS_PER_GENE = 3    # gene filter, counted on fitting cells only
TARGET_SUM = 1e4
N_HVG = 2000
SCALE_CLIP = 10.0
N_PCS = 50
K_NEIGHBORS = 15
DEV_SIZE = 5_000
BACKUP_SIZE = 20_000

if "DATA220_DRIVE" in os.environ:
    DATA_DIR = os.path.join(os.environ["DATA220_DRIVE"], "data")
else:
    DATA_DIR = os.path.abspath("data_out")   # local fallback; copy to Drive afterwards
os.makedirs(DATA_DIR, exist_ok=True)

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}

RAW_DIR = os.path.abspath("raw")
MTX_DIR = os.path.join(RAW_DIR, "filtered_matrices_mex", "hg19")
LABEL_FILE = os.path.join(RAW_DIR, "68k_pbmc_barcodes_annotation.tsv")


def load_raw():
    """Original 10x Zheng68k counts + the authors' published cell-type labels.
    Falls back to scvelo.datasets.pbmc68k() (spliced + unspliced counts) if the raw files are missing."""
    import pandas as pd
    if os.path.isdir(MTX_DIR) and os.path.isfile(LABEL_FILE):
        log(f"Loading 10x matrix from {MTX_DIR}")
        adata = sc.read_10x_mtx(MTX_DIR, var_names="gene_symbols", cache=False)
        adata.var_names_make_unique()
        ann = pd.read_csv(LABEL_FILE, sep="\t")
        ann = ann[["barcodes", "celltype"]].set_index("barcodes")   # drop the authors' TSNE columns
        common = adata.obs_names.intersection(ann.index)
        log(f"Cells with a published label: {len(common):,} / {adata.n_obs:,}")
        adata = adata[common].copy()
        adata.obs["celltype"] = pd.Categorical(ann.loc[common, "celltype"].values)
        adata.uns["source"] = "10x Genomics fresh_68k_pbmc_donor_a filtered matrix + Zheng et al. labels"
    else:
        import scvelo as scv
        log("Raw 10x files not found; falling back to scvelo.datasets.pbmc68k() (spliced + unspliced)")
        adata = scv.datasets.pbmc68k()
        adata.X = sp.csr_matrix(adata.layers["spliced"]) + sp.csr_matrix(adata.layers["unspliced"])
        adata.uns["source"] = "scvelo.datasets.pbmc68k(), X = spliced + unspliced"
    adata.layers.clear()
    adata.obsm.clear()
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    return adata



def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stratified_split(labels, seed):
    """Return an int array: 0 = train, 1 = val, 2 = test, stratified by label."""
    idx = np.arange(len(labels))
    fit_idx, test_idx = train_test_split(idx, test_size=TEST_FRAC, stratify=labels, random_state=seed)
    train_idx, val_idx = train_test_split(fit_idx, test_size=VAL_FRAC, stratify=labels[fit_idx],
                                          random_state=seed)
    split = np.empty(len(labels), dtype=np.int8)
    split[train_idx], split[val_idx], split[test_idx] = 0, 1, 2
    return split


def stratified_subsample(labels, split, n_total, seed):
    """Pick about n_total cells, stratified by (split, label), so each split keeps its share
    and every cell type keeps its proportion inside each split. Returns sorted indices."""
    rng = np.random.default_rng(seed)
    frac = n_total / len(labels)
    chosen = []
    for s in (0, 1, 2):
        for lab in np.unique(labels):
            pool = np.where((split == s) & (labels == lab))[0]
            if len(pool) == 0:
                continue
            k = max(1, int(round(len(pool) * frac)))   # keep at least one cell of rare types
            chosen.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return np.sort(np.concatenate(chosen))


def knn_table(pcs, k):
    """Indices of the k nearest neighbors (excluding the cell itself), within the given rows."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pcs)
    _, ind = nn.kneighbors(pcs)
    return ind[:, 1:].astype(np.int32)


def save_set(name, X, pcs, y, split, cell_ids):
    """Save one dataset (full / dev5k / sub20k) plus its training-cell neighbor table.
    neighbors[i] are row positions *within the training cells of this set* (split == 0),
    in the same order as X[split == 0]."""
    train_rows = np.where(split == 0)[0]
    log(f"{name}: building {K_NEIGHBORS}-NN table on {len(train_rows):,} training cells")
    neighbors = knn_table(pcs[train_rows], K_NEIGHBORS)
    path = os.path.join(DATA_DIR, f"{name}.npz")
    np.savez(path, X=X.astype(np.float32), pcs=pcs.astype(np.float32), y=y.astype(np.int16),
             split=split, cell_ids=cell_ids, neighbors_train=neighbors)
    counts = {k: int((split == v).sum()) for k, v in SPLIT_CODES.items()}
    log(f"{name}: saved {path}  cells={len(y):,} {counts}")
    return counts


def main():
    t0 = time.time()
    adata = load_raw()
    log(f"Loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    # sanity check: raw counts should be non-negative integers
    sample = adata.X[:2000].toarray()
    is_int = np.allclose(sample, np.round(sample))
    log(f"Raw counts look like integers: {is_int}; max = {adata.X.max():.0f}")
    if not is_int:
        raise SystemExit("X does not look like raw counts; stop and check before preprocessing.")

    # ---- 2. per-cell QC (per-cell rule, no fitting -> safe to apply to all cells)
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    keep = (adata.obs["n_genes_by_counts"] >= MIN_GENES) & (adata.obs["pct_counts_mt"] <= MAX_PCT_MT)
    log(f"QC: keeping {int(keep.sum()):,} / {adata.n_obs:,} cells "
        f"(min_genes={MIN_GENES}, pct_mt<={MAX_PCT_MT}); median genes/cell = "
        f"{int(adata.obs['n_genes_by_counts'].median())}")
    drop_frac = 1 - keep.mean()
    if drop_frac > MAX_QC_DROP:
        raise SystemExit(f"QC would remove {drop_frac:.1%} of cells (> {MAX_QC_DROP:.0%}). "
                         "Check the thresholds before continuing.")
    adata = adata[keep.values].copy()

    labels_str = adata.obs["celltype"].astype(str).values
    class_names = sorted(np.unique(labels_str))
    y = np.array([class_names.index(s) for s in labels_str], dtype=np.int16)

    # ---- 3. split first
    split = stratified_split(y, SEED)
    fit_mask = split != 2                       # train + val are used to fit preprocessing
    log("Split: " + ", ".join(f"{k}={int((split == v).sum()):,}" for k, v in SPLIT_CODES.items()))

    # ---- 4. preprocessing fitted on train+val only
    gene_cells = np.asarray((adata.X[fit_mask] > 0).sum(axis=0)).ravel()
    adata = adata[:, gene_cells >= MIN_CELLS_PER_GENE].copy()
    log(f"Gene filter (fit cells): {adata.n_vars:,} genes kept")

    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)   # per cell, nothing learned
    sc.pp.log1p(adata)

    fit = adata[fit_mask].copy()
    sc.pp.highly_variable_genes(fit, n_top_genes=N_HVG, flavor="seurat")
    hvg = fit.var_names[fit.var["highly_variable"].values]
    adata = adata[:, hvg].copy()
    log(f"Selected {len(hvg):,} HVGs on fit cells")

    X = adata.X.toarray().astype(np.float32)
    mu = X[fit_mask].mean(axis=0)
    sd = X[fit_mask].std(axis=0)
    sd[sd == 0] = 1.0
    X = np.clip((X - mu) / sd, -SCALE_CLIP, SCALE_CLIP).astype(np.float32)

    pca = PCA(n_components=N_PCS, svd_solver="randomized", random_state=SEED).fit(X[fit_mask])
    pcs = pca.transform(X).astype(np.float32)
    log(f"PCA: {N_PCS} PCs explain {pca.explained_variance_ratio_.sum():.1%} of variance (fit cells)")

    cell_ids = np.asarray(adata.obs_names).astype(str)

    # ---- 5-7. save full set, dev sample, backup subsample
    sets = {}
    sets["full"] = save_set("full", X, pcs, y, split, cell_ids)
    for name, size in (("dev5k", DEV_SIZE), ("sub20k", BACKUP_SIZE)):
        idx = stratified_subsample(y, split, size, SEED)
        sets[name] = save_set(name, X[idx], pcs[idx], y[idx], split[idx], cell_ids[idx])

    meta = {
        "dataset": str(adata.uns.get("source", "Zheng68k")),
        "n_cells_after_qc": int(len(y)),
        "class_names": class_names,
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(class_names)},
        "split_codes": SPLIT_CODES,
        "sets": sets,
        "hvg_genes": list(map(str, hvg)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.round(5).tolist(),
        "settings": dict(SEED=SEED, TEST_FRAC=TEST_FRAC, VAL_FRAC=VAL_FRAC, MIN_GENES=MIN_GENES,
                         MAX_PCT_MT=MAX_PCT_MT, MIN_CELLS_PER_GENE=MIN_CELLS_PER_GENE,
                         TARGET_SUM=TARGET_SUM, N_HVG=N_HVG, HVG_FLAVOR="seurat",
                         SCALE_CLIP=SCALE_CLIP, N_PCS=N_PCS, K_NEIGHBORS=K_NEIGHBORS,
                         DEV_SIZE=DEV_SIZE, BACKUP_SIZE=BACKUP_SIZE),
        "notes": [
            "All data-dependent steps (gene filter, HVGs, scaling mean/std, PCA) were fit on "
            "train+val cells only and applied to test cells.",
            "neighbors_train[i] lists row positions within the training cells (split == 0) of "
            "the same file, in the order of X[split == 0]; the cell itself is excluded.",
            "The authors' precomputed X_tsne was dropped and must not be used.",
        ],
    }
    with open(os.path.join(DATA_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"Done in {time.time() - t0:.0f}s. Files are in {DATA_DIR}")


if __name__ == "__main__":
    main()

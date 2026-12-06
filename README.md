# Structure-Preserving Autoencoders for Single-Cell Dimensionality Reduction

DATA 220 (Fall 2026), Group 4: Tzu-Yang Huang, Natnicha Piriyawatana, Amy Tan, Haozhe Wang, Jue Wang.

We compare a structure-preserving autoencoder (reconstruction + local + global loss terms, with
ablations) against PCA, t-SNE, UMAP and PaCMAP on the Zheng68k PBMC dataset, measuring local and
global structure preservation on held-out cells.

## Setup

    conda create -n sc python=3.11 -y
    conda activate sc
    pip install -r requirements.txt

Code lives in this repo. Data, embeddings and models live in the shared Google Drive folder
(`data/`, `embeddings/`, `models/`). Set `DATA220_DRIVE` to your local path of that folder
(Colab: mount Drive and the default in `config.py` works):

    # Mac (zsh), once:
    echo 'export DATA220_DRIVE="$HOME/Library/CloudStorage/GoogleDrive-<email>/My Drive/DATA220-zheng68k"' >> ~/.zshrc
    # Windows, once (then reopen the terminal):
    setx DATA220_DRIVE "G:\My Drive\DATA220-zheng68k"

## Data

Processed files on Drive under `data/`: `full.npz`, `dev5k.npz`, `sub20k.npz`, `meta.json`.
Load with one call:

    from data import load_set
    d = load_set("dev5k")   # or "sub20k" / "full"

**Source:** original 10x Genomics Zheng68k matrix (fresh_68k_pbmc_donor_a, filtered) with the
authors' published cell-type labels (10XGenomics/single-cell-3prime-paper). We do not use
scvelo's copy, which contains only spliced counts (median 148 genes/cell vs. 525).

**Summary:** 68,579 labeled cells x 32,738 genes; light per-cell QC (at least 100 detected
genes, at most 10% mitochondrial counts) removed 42 cells, leaving 68,537 cells. Labels come from
the `celltype` column of the authors' annotation file; 11 cell types: CD14+ Monocyte, CD19+ B,
CD34+, CD4+ T Helper2, CD4+/CD25 T Reg, CD4+/CD45RA+/CD25- Naive T, CD4+/CD45RO+ Memory,
CD56+ NK, CD8+ Cytotoxic T, CD8+/CD45RA+ Naive Cytotoxic, Dendritic. Stratified split (seed 42): train 49,346 / validation 5,483 / test 13,708.
All data-dependent preprocessing (gene filter, 2,000 HVGs, scaling clipped at 10, 50 PCs) is
fitted on train+validation cells only and applied to test cells. `neighbors_train` holds the
15 nearest neighbors of each training cell among training cells only (validation excluded),
on the 50 PCs; `load_set` also returns `neighbors_val`, built the same way within validation cells. `dev5k` (5,001 cells) and `sub20k`
(19,999 cells) keep the same split, stratified by cell type. All settings are in `meta.json`.

**To reproduce** (not needed; the processed data is already on Drive):

    mkdir -p raw && cd raw
    curl -L -O https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz
    curl -L -O https://raw.githubusercontent.com/10XGenomics/single-cell-3prime-paper/master/pbmc68k_analysis/68k_pbmc_barcodes_annotation.tsv
    tar -xzf fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz && cd ..
    python scripts/prepare_data.py      # writes to data_out/ unless DATA220_DRIVE is set

## Baselines

`scripts/run_pacmap.py`: PaCMAP (n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0, PCA init) fit on the
training cells' 50 PCs only; validation and test cells are embedded afterwards with
`PaCMAP.transform(X, basis=train)` (approximate, since PaCMAP is nonparametric). Each run's JSON in
`results/` records this, plus timing and machine.

`scripts/run_parametric_umap.py`: Parametric UMAP (umap-learn defaults: n_neighbors=15,
min_dist=0.1, default 3 x 100-unit encoder) fit on the training cells' 50 PCs only; validation and
test cells go through the trained encoder with `ParametricUMAP.transform(X)`, a direct mapping (not
an approximation). Run at 2-D with seeds 0-4 (`pumap_d2_s{seed}`); median fit time 340 s on an
Apple-silicon Mac CPU. TensorFlow training is not fully deterministic, so a rerun with the same seed
can differ slightly. Note: these five runs were made before the script was committed, so their JSON
`git_commit` fields (`6b6d48b`, `0975a83`) predate the script; the code that produced all five is
exactly the version in commit `4ed77c5`.

## Autoencoder

Tzu-Yang's four versions (`ae`, `ae_local`, `ae_global`, `spae`) share the
network and settings in `config.AEConfig`. Both structure terms use the supplied
50 PCs; reconstruction uses the 2,000 scaled genes.

    python scripts/run_autoencoder.py --set dev5k --seeds 0 --device cpu
    python -m unittest discover -s tests -v

See [the AE handoff](docs/AUTOENCODER_HANDOFF.md) for the validation grid, final
GPU commands, and output format; [methods slide content](docs/METHODS_SLIDES.md)
for the architecture and ablations. Grid trials do not select a winning weight
or export test embeddings. The team's common validation metrics select weights
before final held-out evaluation.

## Team rules

- One codebase: run the same commit; fixes go into the repo, then everyone pulls.
- Data files are written once and only read; nobody regenerates them.
- Save each run to `{method}_d{d}_s{seed}` (JSON metrics in `results/`, embeddings on Drive).
- Choose settings on the validation split only; look at test results only for the final table.

## Metrics

`metrics.py`: `evaluate_embedding(original, embedding, labels, train_embedding=None, train_labels=None)`,
used for every method. `original` is always the 50 PCs (`pcs_*` from `load_set`). Each split
is scored on a fixed sample of at most 10,000 cells, the same for every method.

| Metric | Measures | 1.0 means |
|---|---|---|
| `knn_preservation` (k = 10) | local structure | every cell keeps all 10 original neighbours |
| `trustworthiness` (k = 10) | local structure | no false neighbours in the embedding |
| `distance_spearman` | global structure | pairwise distances keep their rank order |
| `triplet_accuracy` | global structure | "which of two cells is farther" is always kept |
| `celltype_accuracy` | biological usefulness | k-NN (fitted on training cells) predicts every cell type |

    python scripts/run_metrics.py --set full                 # train + val for every run with an embedding
    python scripts/make_results_table.py --split val
    python scripts/run_metrics.py --set full --include-test  # final table only
    python scripts/make_results_table.py --split test
    python -m pytest -q                                      # metrics tests

Metrics files go to `results/metrics/{run name}.json`; run records are never edited.
On 10,000 cells one evaluation takes about 4 s and peaks around 2.5 GB of RAM.

## Figures

All figure scripts save to `config.FIG_DIR` (the `figures/` folder on Drive) and take names
and colors from `scripts/plot_style.py`. Add `--pdf` to any of them for a PDF copy.
`plot_tradeoff.py` and `plot_embeddings.py` show the validation split by default (`--split`,
default `val`); use `--split test` only for the final pass. `plot_generalization.py` always
compares train with val.

`scripts/plot_tradeoff.py`: local vs global structure, one point per method (mean ± SD over
seeds), with gray lines along the autoencoder ablation once those runs are scored.

    python scripts/plot_tradeoff.py                                          # d=2, val
    python scripts/plot_tradeoff.py --x knn_preservation --y triplet_accuracy
    python scripts/plot_tradeoff.py --d 10
    # -> tradeoff_d{d}_{split}_{x}_vs_{y}.png

`scripts/plot_generalization.py`: change in trustworthiness and distance correlation from
training to validation cells per method (mean ± SD over seeds; closer to 0 = generalizes
better). Caveat: train is currently scored on a 10,000-cell sample and val on all 5,483 cells,
and these metrics depend somewhat on the number of cells scored, so part of each gap may come
from sample size; the comparison between methods is still fair.

    python scripts/plot_generalization.py                                    # d=2
    # -> generalization_d{d}_val.png

`scripts/plot_embeddings.py`: 2-D embedding of training cells next to validation cells
(default) or test cells (`--split test`), with one fixed color per cell type across all
methods. With `--split test`, runs without test embeddings (autoencoder runs before the final
pass) fall back to validation cells.

    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap                # seed 0, val
    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap --split test   # final pass
    # -> {method}_d2_s{seed}_{split}.png

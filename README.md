# Structure-Preserving Autoencoders for Single-Cell Dimensionality Reduction

DATA 220 (Fall 2026), Group 4: Tzu-Yang Huang, Natnicha Piriyawatana, Amy Tan, Haozhe Wang, Jue Wang.

We compare a structure-preserving autoencoder (reconstruction + local + global loss terms, with
ablations) against PCA, t-SNE, UMAP and PaCMAP on the Zheng68k PBMC dataset, measuring local and
global structure preservation on held-out cells.

The term distance correlation below denotes Spearman rank correlation between
sampled reference and embedded pairwise distances (`distance_spearman`).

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

### Weight selection and final runs

All autoencoder runs (grid and final) ran on one NVIDIA RTX 4070 (12 GB; PyTorch 2.11 + CUDA 12.8,
Windows 11), so hardware is the same for every version. A dev5k GPU smoke test matched the CPU
development runs: identical initial losses, best validation loss within 0.1% for 7 of 8 runs
(ae_local 2-D about 6%, from GPU/CPU rounding differences).

**Validation grid** (2-D, seed 0, 16 trials, 10.4 min of training):

    python scripts/run_autoencoder.py --set full --grid --dims 2 --seeds 0 --device cuda
    python scripts/run_metrics.py --set full --results-dir results/search/full

Scores (validation only) are in `results/search/full/metrics/`, one row per trial in
`results/summary_val_search_full.csv`. Leave `--emb-dir` at its default: the grid records
already store the `search/full/` path.

**Selection rule** (agreed before the scores were viewed): for each version, take the weight
setting with the highest mean of validation trustworthiness and validation distance Spearman;
if two settings are within 0.005, take the smaller weights. 10-D reuses the 2-D weights (no
separate search).

| Version | λ_local | λ_global | Val score |
|---|---|---|---|
| `ae` | 0 | 0 | 0.8099 (no weights) |
| `ae_local` | 0.1 | 0 | 0.7830 |
| `ae_global` | 0 | 0.1 | 0.8584 |
| `spae` | 0.1 | 10 | 0.8535 |

**Final runs** (seeds 0-4, 2-D and 10-D, test embeddings exported):

    python scripts/run_autoencoder.py --set full --versions ae --dims 2,10 --seeds 0,1,2,3,4 --device cuda --export-test
    python scripts/run_autoencoder.py --set full --versions ae_local --dims 2,10 --seeds 0,1,2,3,4 --device cuda --lambda-local 0.1 --export-test
    python scripts/run_autoencoder.py --set full --versions ae_global --dims 2,10 --seeds 0,1,2,3,4 --device cuda --lambda-global 0.1 --export-test
    python scripts/run_autoencoder.py --set full --versions spae --dims 2,10 --seeds 0,1,2,3,4 --device cuda --lambda-local 0.1 --lambda-global 10 --export-test

40 runs, 21.2 min of training in total (10.5-69.1 s per run); no run reached the 200-epoch
limit. Seed 0 of every version reproduced its grid trial exactly, so GPU runs repeat with the
same seed.

## Validation results (all 72 runs, before the test split)

Full table: `results/summary_val.csv` (mean ± SD over 5 seeds; validation cells only).
Seed 0 of every autoencoder version reproduces its grid trial to within 5e-7.

| Method | d | Trustworthiness | Distance Spearman | Triplet acc. | k-NN pres. | Cell-type acc. |
|---|---|---|---|---|---|---|
| t-SNE | 2 | **0.905** | 0.571 | 0.696 | **0.137** | 0.657 |
| UMAP | 2 | 0.889 | 0.785 | 0.735 | 0.109 | 0.636 |
| PaCMAP | 2 | 0.871 | 0.799 | 0.751 | 0.097 | 0.624 |
| Parametric UMAP | 2 | 0.862 | 0.794 | 0.726 | 0.084 | 0.637 |
| PCA | 2 | 0.780 | **0.896** | 0.783 | 0.030 | 0.634 |
| AE | 2 | 0.845 | 0.717 ± 0.119 | 0.739 | 0.057 | **0.663** |
| AE + local | 2 | 0.844 | 0.708 | 0.718 | 0.064 | 0.646 |
| AE + global | 2 | 0.849 | 0.860 | 0.777 | 0.058 | 0.662 |
| SP-AE | 2 | 0.832 | 0.877 | **0.792** | 0.047 | 0.650 |
| UMAP | 10 | 0.935 | 0.823 | 0.749 | 0.163 | 0.658 |
| PaCMAP | 10 | 0.914 | 0.821 | 0.760 | 0.128 | 0.641 |
| PCA | 10 | 0.880 | 0.948 | 0.845 | 0.093 | 0.688 |
| AE | 10 | 0.908 | 0.885 | 0.791 | 0.113 | 0.675 |
| AE + local | 10 | 0.935 | 0.806 | 0.731 | 0.166 | 0.675 |
| AE + global | 10 | 0.929 | 0.941 | 0.824 | 0.140 | 0.684 |
| SP-AE | 10 | **0.949** | **0.960** | **0.860** | **0.209** | **0.689** |

Reading:
- **10-D:** SP-AE is best on every metric, including both local (trustworthiness, k-NN)
  and global (distance Spearman, triplet) structure.
- **2-D:** the autoencoders keep global structure close to PCA while keeping local
  structure far better than PCA, but stay below t-SNE/UMAP/PaCMAP on local structure.
- **At 2-D, the local term alone does not improve trustworthiness** (AE + local ≈ plain AE
  on that metric, at every weight in the grid). Other metrics, including k-NN
  preservation, need separate interpretation. At 10-D it raises trustworthiness (0.908 → 0.935).
- Plain AE at 2-D is unstable across seeds (distance Spearman SD 0.12).
- Cell-type accuracy is 0.62–0.69 for every method (overlapping T-cell labels), so it
  separates methods less than the structure metrics.

Robustness: on validation cells, seed 0, `scripts/check_reference_space.py` re-scores
distance Spearman and triplet accuracy against the 2,000 genes instead of the 50 PCs.
The distance-Spearman method rankings are largely preserved (rank correlation 0.95 at 2-D,
0.93 at 10-D). This check covers only these two global metrics, this seed and the
validation split; it does not establish robustness of local metrics, other seeds,
test cells or new donors.

## Final test results (held-out cells)

Scored once, after all 72 runs were final. Full table: `results/summary_test.csv`
(mean ± SD over 5 seeds; fixed 10,000-cell test sample). Weights were chosen on validation.

| Method | d | Trustworthiness | Distance Spearman | Triplet acc. | k-NN pres. | Cell-type acc. |
|---|---|---|---|---|---|---|
| t-SNE | 2 | **0.907** | 0.592 | 0.704 | **0.106** | 0.653 |
| UMAP | 2 | 0.889 | 0.792 | 0.737 | 0.073 | 0.633 |
| PaCMAP | 2 | 0.877 | 0.808 | 0.752 | 0.074 | 0.629 |
| Parametric UMAP | 2 | 0.867 | 0.798 | 0.726 | 0.060 | 0.640 |
| PCA | 2 | 0.789 | **0.901** | 0.785 | 0.021 | 0.642 |
| AE | 2 | 0.851 | 0.721 ± 0.118 | 0.738 | 0.038 | **0.664** |
| AE + local | 2 | 0.849 | 0.717 | 0.720 | 0.043 | 0.648 |
| AE + global | 2 | 0.853 | 0.865 | 0.779 | 0.039 | 0.662 |
| SP-AE | 2 | 0.837 | 0.880 | **0.795** | 0.032 | 0.651 |
| UMAP | 10 | 0.941 | 0.827 | 0.751 | 0.122 | 0.654 |
| PaCMAP | 10 | 0.924 | 0.828 | 0.760 | 0.105 | 0.641 |
| PCA | 10 | 0.888 | 0.954 | 0.851 | 0.075 | **0.700** |
| AE | 10 | 0.918 | 0.886 | 0.791 | 0.088 | 0.674 |
| AE + local | 10 | 0.944 | 0.812 | 0.730 | 0.135 | 0.675 |
| AE + global | 10 | 0.937 | 0.943 | 0.827 | 0.112 | 0.679 |
| SP-AE | 10 | **0.953** | **0.962** | **0.861** | **0.173** | 0.688 |

- **10-D:** SP-AE is best on all four structure metrics, local and global, on held-out
  cells. PCA keeps the best cell-type accuracy (0.700 vs 0.688).
- **2-D:** no method wins both sides. t-SNE leads on local structure, PCA on distance
  Spearman, SP-AE on triplet accuracy. The autoencoders sit between PCA and the
  neighbour methods.
- The broad local/global pattern from validation remains on the fixed test split.
  This single split does not establish an absence of overfitting or generalization
  to new donors.

**Generalization** (`results/generalization_test.csv`; change from training to test cells,
averaged over seeds; both on 10,000-cell samples):

- t-SNE loses the most on new cells at 2-D (k-NN preservation −0.070, trustworthiness −0.019).
- At 10-D, UMAP (−0.046), AE + local (−0.044) and PaCMAP (−0.037) lose the most k-NN
  preservation; SP-AE loses −0.021, plain AE and AE + global about −0.01.
- At 2-D, SP-AE has the smallest overall change of any method (mean absolute change 0.002).
- New-cell placement differs across methods: PCA uses a linear transform; the AEs and
  Parametric UMAP use trained encoders; t-SNE, UMAP and PaCMAP use approximate placement.
  These descriptive gaps do not isolate a causal effect of the placement procedure.
  A small gap can occur at low embedding quality, so interpret it alongside absolute
  held-out scores.

## Final analysis and documentation

The additional analysis describes the existing scores without training models or
choosing new settings on the test split. It uses only Python's standard library
and the score tables already in this repository; Drive access and embeddings are
not required.

    python3 scripts/analyze_final_results.py --source-ref 06cf94833a30faba0323841acdd3307674df5b1b
    python3 -m unittest discover -s tests -p test_analyze_final_results.py -v

Derived tables and the report are written to `results/analysis/`, with source
SHA-256 checksums recorded. The four original score tables are never rewritten.
The analysis covers matched-weight validation comparisons, dimension-specific
Pareto frontiers, 10-D differences against non-AE baselines and all other recorded
configurations, the existing reference-space check, and signed train/test gaps.
Final coefficients differ between versions; their comparison does not isolate
causal synergy between loss terms.

- [Derived analysis report](results/analysis/final_results_analysis.md)
- [Analysis source](scripts/analyze_final_results.py) and [tests](tests/test_analyze_final_results.py)
- [Experimental design and evidence boundaries](docs/EXPERIMENT_DESIGN.md)
- [Mathematical supplement](docs/MATHEMATICAL_SUPPLEMENT.md)
- [Research synthesis and prior-work comparison](docs/RESEARCH_SYNTHESIS.md)
- [Independent Claude Code review](docs/CLAUDE_CODE_REVIEW.md)
- [Pinned source snapshot](docs/SOURCE_SNAPSHOT.json)
- [Cross-review and verification record](docs/CROSS_REVIEW_LOG.md)
- [Editable final slide draft](https://docs.google.com/presentation/d/1e4OzDpW3J8Vh7kJp_FmQXgWnjMILZMHoVioKCpN-oLo/edit)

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
All three show the validation split by default (`--split`, default `val`); use `--split test`
only for the final pass.

`scripts/plot_tradeoff.py`: local vs global structure, one point per method (mean ± SD over
seeds), with gray lines along the autoencoder ablation once those runs are scored.

    python scripts/plot_tradeoff.py                                          # d=2, val
    python scripts/plot_tradeoff.py --x knn_preservation --y triplet_accuracy
    python scripts/plot_tradeoff.py --d 10
    # -> tradeoff_d{d}_{split}_{x}_vs_{y}.png

`scripts/plot_generalization.py`: change in trustworthiness and distance Spearman from
training cells to validation cells (default) or test cells (`--split test`) per method
(mean ± SD over seeds; closer to 0 means a smaller score change, not necessarily better
absolute embedding quality). The test numbers match the
`*_change` columns of `results/generalization_test.csv`. Caveat for the val version only:
train is scored on a 10,000-cell sample and val on all 5,483 cells, and these metrics depend
somewhat on the number of cells scored, so part of each val gap may come from sample size (the
comparison between methods is still fair). Train and test are both scored on 10,000-cell
samples, so the test version does not have this caveat.

    python scripts/plot_generalization.py                                    # d=2, val
    python scripts/plot_generalization.py --split test                       # final pass
    # -> generalization_d{d}_{split}.png

`scripts/plot_embeddings.py`: 2-D embedding of training cells next to validation cells
(default) or test cells (`--split test`), with one fixed color per cell type across all
methods. With `--split test`, runs without test embeddings (autoencoder runs before the final
pass) fall back to validation cells.

    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap                # seed 0, val
    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap --split test   # final pass
    # -> {method}_d2_s{seed}_{split}.png

**Final figures** (held-out test cells; all in `figures/` on Drive as .png and .pdf):

    python scripts/plot_tradeoff.py --split test --d 2 --pdf
    python scripts/plot_tradeoff.py --split test --d 10 --pdf
    python scripts/plot_tradeoff.py --split test --d 2 --x knn_preservation --y triplet_accuracy --pdf
    python scripts/plot_generalization.py --split test --d 2 --pdf
    python scripts/plot_generalization.py --split test --d 10 --pdf
    python scripts/plot_embeddings.py --methods pca,tsne,umap,pacmap,pumap,ae,ae_local,ae_global,spae --split test --pdf

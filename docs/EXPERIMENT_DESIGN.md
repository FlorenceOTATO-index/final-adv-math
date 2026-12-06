# Experimental design and analysis boundaries

Source snapshot: `06cf94833a30faba0323841acdd3307674df5b1b`.

## Research question

How do local-neighbor and relative-distance penalties affect an autoencoder's
representation of held-out Zheng68k cells? The study evaluates 2D as the primary
setting and 10D as a secondary setting. Its scope is a fixed split of cells from
one donor, rather than generalization to new donors or datasets.

The evidence has two parts: comparisons of validation-selected configurations on
test cells, and a post-hoc analysis of existing validation trials at matched
global weights. The latter adds no model fitting or test-based selection.

## Data and preprocessing

The original 10x Zheng68k counts and published cell-type annotations yield
68,537 cells after the recorded QC, with 11 cell types. A stratified split with
seed 42 contains 49,346 training, 5,483 validation and 13,708 test cells.

Gene filtering, 2,000 highly variable genes, scaling/clipping and the 50-PC
reference were fitted using training plus validation cells. Model fitting uses
training cells. Test cells remain outside those fitting steps. Validation is
therefore available for model selection but is not independent of unsupervised
preprocessing. This boundary must appear in the report.

| Method | Fitting input | Output dimensions | Repeats per dimension | New-cell placement |
|---|---|---|---|---|
| PCA | 2,000 scaled genes | 2, 10 | One deterministic run | Exact linear transform |
| t-SNE | 50 PCs | 2 | Seeds 0–4 | openTSNE transform |
| UMAP | 50 PCs | 2, 10 | Seeds 0–4 | UMAP transform |
| PaCMAP | 50 PCs | 2, 10 | Seeds 0–4 | PaCMAP transform |
| Parametric UMAP | 50 PCs | 2 | Seeds 0–4 | Trained neural encoder |
| Four AE versions | 2,000 scaled genes | 2, 10 | Seeds 0–4 | Trained neural encoder |

All structural scores use the common 50-PC reference. For the AEs, the same
reference supplies the local graph and global distance targets; reconstruction
uses genes. Cell-type labels do not enter AE fitting.

## Autoencoder and loss settings

The shared architecture is `2000–512–128–d–128–512–2000`. Hidden layers use ReLU;
the latent and output layers are linear. All four versions use Adam with learning
rate 0.001, batch size 512, at most 200 epochs and early stopping with patience 20.

The objective is reconstruction MSE plus the weighted local and global terms.
The local term samples one positive from an unweighted 15-NN graph and five
non-neighbors per anchor. Positives and negatives stay within their own split.
Its kernel is `q = 1/(1 + squared latent distance)`; the negative contributions
are summed before averaging over anchors. This is not the complete UMAP fuzzy
graph objective.

The global term compares random non-self pair distances after dividing each
distance vector by its own mean, with an epsilon floor of 1e-6. The latent mean
remains in the gradient graph. Training samples partners within each minibatch;
validation uses its fixed split-specific samples.

## Selection and final evaluation

1. Fit the existing 16-trial grid at 2D, seed 0: one plain AE, three local-only,
   three global-only and nine combined configurations. Active coefficients are
   0.1, 1 and 10. Early stopping selects each run's checkpoint using its weighted
   validation loss.
2. Compare the completed grid trials using the common validation scores. For
   each version, select the highest average of trustworthiness and distance
   Spearman. The documented tie rule prefers smaller weights within 0.005.
3. Reuse the selected coefficients at both 2D and 10D, without a new 10D search.
   Fit seeds 0–4 for each of the four versions: 40 final AE runs.
4. Evaluate the frozen configurations on held-out test cells. The repository now
   contains final scores for 72 runs, including the 32 baseline runs. No new
   weights or models are chosen by the additional analysis in this change.

| Selected version | Local weight | Global weight |
|---|---:|---:|
| AE | 0 | 0 |
| AE + local | 0.1 | 0 |
| AE + global | 0 | 0.1 |
| SP-AE | 0.1 | 10 |

The final four-version table compares selected configurations. In particular,
the AE + global versus SP-AE comparison changes both the presence of the local
term and the global coefficient. It does not isolate causal synergy.

## Measurements

| Measurement | Question answered | Setting |
|---|---|---|
| k-NN preservation | Which reference neighbors remain neighbors? | k = 10 |
| Trustworthiness | How many false neighbors enter the embedding? | k = 10 |
| Pairwise-distance Spearman | Do pairwise distance rankings agree? | 100,000 sampled pairs |
| Triplet accuracy | Is the ordering of two distances preserved? | 100,000 sampled triplets |
| Cell-type accuracy | How well do training-fitted neighbors predict labels? | 15-NN classifier |

The shared evaluation uses fixed samples of at most 10,000 cells per split.
Train/test structural gap comparisons use 10,000 cells on each side, and report
`test minus train`. A small gap alone does not establish high embedding quality.
Classification settings differ across train and test, so accuracy is not part of
the composite structural gap. Report mean and SD across algorithm seeds, with
PCA's single run identified explicitly. These repeats do not measure variation
across donors or uncertainty from repeated cell sampling.

## Added analysis of the existing artifacts

Run, from the repository root:

```bash
python scripts/analyze_final_results.py --source-ref 06cf94833a30faba0323841acdd3307674df5b1b
python -m unittest discover -s tests -p test_analyze_final_results.py -v
```

The script uses only Python's standard library. It reads four score tables,
records their SHA-256 checksums and writes five derived CSVs, one JSON file and
one Markdown report under `results/analysis/`. It never rewrites the source
score tables.

- Matched weights: at global weights 0, 0.1, 1 and 10, compare local weight 0
  with 0.1 in the existing 2D/seed-0 validation grid. Missing pairs remain
  explicit rather than receiving invented values.
- 10D differences: compare SP-AE with the best observed non-AE baseline and the
  best other recorded configuration for each metric at that same dimension.
  This describes the fixed result table; it is not a new selection rule.
- Pareto membership: identify non-dominated reported trustworthiness/Spearman
  means separately by dimension. This does not account for uncertainty.
- Alternate reference: display PCA/SP-AE results for the existing validation,
  seed-0 check against genes and PCs. Only two global metrics were re-scored.
- Generalization: preserve the reported signed test-minus-train changes and
  keep absolute held-out quality separate from stability.

## Interpretation limits

The test data have already been scored. Subsequent presentation and analysis
work uses the fixed results rather than tuning against the test split. Inputs,
architectures, tuning budgets and hardware differ across methods, so the
comparison is between the recorded pipelines. There is no 10D Parametric UMAP,
GRAE or scvis result. The 50-PC geometry is a reference, not biological ground
truth; label agreement does not demonstrate a new biological mechanism.

The main supported finding is that the selected 10D SP-AE configuration has the
highest mean on the four measured structural scores among the evaluated 10D
configurations. PCA has higher cell-type accuracy. At 2D the trade-off remains,
and the effects of the local term depend on the coefficient and metric.

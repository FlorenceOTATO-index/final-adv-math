# Analysis of existing final results

All comparisons below are descriptive. Models, weights and source score files were not changed.

Source revision: `06cf94833a30faba0323841acdd3307674df5b1b`.

10-D runs reuse weights selected on 2-D validation, seed 0. Final coefficients differ by version (AE + global: global=0.1; SP-AE: local=0.1, global=10), so final variant comparisons do not isolate the causal effect or synergy of individual terms.

## Matched-weight validation comparisons

2-D, seed 0; add local weight 0.1 while holding the global weight fixed. Deltas are after minus before.

| Global weight | Status | Δ trustworthiness | Δ distance Spearman | Δ k-NN | Δ triplet |
|---:|---|---:|---:|---:|---:|
| 0 | matched | -0.0023 | -0.0517 | 0.0085 | -0.0315 |
| 0.1 | matched | -0.0056 | -0.0497 | 0.0047 | -0.0286 |
| 1 | matched | 0.0091 | -0.0156 | 0.0076 | -0.0200 |
| 10 | matched | 0.0093 | -0.0036 | 0.0047 | -0.0034 |

This separates adding a local term from changing the global coefficient. It does not establish 10-D synergy.

## 10D differences

Each metric uses its own best observed non-AE baseline. These are differences of reported means, not significance tests.

| Metric | SP-AE | Best non-AE baseline | Baseline | Δ mean |
|---|---:|---|---:|---:|
| knn_preservation | 0.1729 | umap | 0.1220 | 0.0509 |
| trustworthiness | 0.9531 | umap | 0.9410 | 0.0121 |
| distance_spearman | 0.9615 | pca | 0.9536 | 0.0079 |
| triplet_accuracy | 0.8611 | pca | 0.8510 | 0.0101 |
| celltype_accuracy | 0.6880 | pca | 0.6999 | -0.0119 |

Including other AE configurations changes the closest competitor for some metrics:

| Metric | Best other configuration | Other mean | Δ SP-AE |
|---|---|---:|---:|
| knn_preservation | ae_local | 0.1348 | 0.0381 |
| trustworthiness | ae_local | 0.9435 | 0.0096 |
| distance_spearman | pca | 0.9536 | 0.0079 |
| triplet_accuracy | pca | 0.8510 | 0.0101 |
| celltype_accuracy | pca | 0.6999 | -0.0119 |

## Trustworthiness / distance-Spearman Pareto frontiers

Frontiers use the two reported test means, with dimensions kept separate.

- 2-D: ae_global, pacmap, pca, spae, tsne, umap.
- 10-D: spae.

Pareto membership is a result description, not a new test-based model selection rule.

## Alternate-reference check

Validation only, the seed listed below, and global metrics only. Δ is SP-AE minus PCA.

| d | Seed | Metric | Reference | PCA | SP-AE | Δ |
|---:|---:|---|---|---:|---:|---:|
| 2 | 0 | distance_spearman | pcs | 0.8957 | 0.8748 | -0.0209 |
| 2 | 0 | distance_spearman | genes | 0.7756 | 0.7388 | -0.0368 |
| 2 | 0 | triplet_accuracy | pcs | 0.7826 | 0.7943 | 0.0117 |
| 2 | 0 | triplet_accuracy | genes | 0.6706 | 0.6848 | 0.0142 |
| 10 | 0 | distance_spearman | pcs | 0.9475 | 0.9604 | 0.0129 |
| 10 | 0 | distance_spearman | genes | 0.8255 | 0.8330 | 0.0075 |
| 10 | 0 | triplet_accuracy | pcs | 0.8453 | 0.8605 | 0.0152 |
| 10 | 0 | triplet_accuracy | genes | 0.7065 | 0.7326 | 0.0261 |

## Generalization interpretation

The gap table preserves the source convention: test minus train. A positive change is an increase, not degradation. Directions describe reported means, not statistical significance. Both evaluations use 10,000 cells. Absolute held-out quality must be considered alongside each gap; a small gap can occur at low quality.

The source mean_abs_change averages absolute method-mean gaps across four metrics. It is not a calibrated utility score or an uncertainty measure. Cell-type accuracy is excluded because train and test classification settings differ.

## Claim boundaries

- Reported 10-D test means vs tested non-AE baselines at 10-D only. No 10-D Parametric UMAP or t-SNE result is present.
- Validation only; observed seed(s) explicitly listed; two global metrics. No robustness claim about local metrics, other seeds, test cells, or donors.
- Source SD describes variation across algorithm seeds, not independent donors or evaluation-cell sampling uncertainty. A missing PCA SD denotes its one deterministic run, not an estimated zero population SD.
- One donor and fixed cell split; preprocessing used train plus validation. AE and PCA use 2,000 genes; other baselines use 50 PCs. Architectures, tuning budgets, and hardware differ.

## Source checksums

| Source | SHA-256 |
|---|---|
| generalization_test.csv | `97e36f66314633c3a03be37f78f033ff53f0cd6d066c6120f9826cdf67441e08` |
| robustness_reference_val.csv | `4b01d0f5897fb77ef576ef0c1077f7cd219e45e6b762236d92623960c29a145a` |
| summary_test.csv | `fff19ae56f4a5de48bfd4a80141fc55e8be142a1bf485ad030e95f3a182fa177` |
| summary_val_search_full.csv | `af58e1fd3f01174d5b98c17b4e0a1ed3d877c6d435cf0cee4b86bd57d263c6a8` |

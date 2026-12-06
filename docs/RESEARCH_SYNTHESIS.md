# Research Synthesis: Structure-Preserving Autoencoders on Zheng68k

Pinned source `06cf94833a30faba0323841acdd3307674df5b1b`. Numbers are copied from the cited repository CSVs; nothing was retrained or retuned.

## 1. Motivation and research question

Linear projections and neighborhood embeddings optimize different criteria. In our evaluated configurations, their local and global scores trade off. Reconstruction alone does not ensure faithful latent geometry. The evaluated t-SNE, UMAP and PaCMAP implementations place new cells through approximate transforms, whereas PCA and neural encoders provide direct maps. We study how added structure penalties affect the encoder on held-out cells.

**Question.** On one donor's PBMC data (Zheng68k), does adding a local neighbour term and a global relative-distance term to an autoencoder (SP-AE) change local and global structure preservation on held-out cells, compared with PCA, t-SNE, UMAP, PaCMAP, Parametric UMAP and the AE ablations, at 2-D (primary) and 10-D (secondary)?

## 2. Experimental protocol

- **Data** (README.md): Zheng68k, one donor, 11 cell types, 68,537 cells after QC; stratified split train 49,346 / validation 5,483 / test 13,708.
- **Preprocessing** (README.md): 2,000 HVGs, scaling and 50 PCs fitted on train+validation, applied to held-out test cells.
- **Model** (docs/METHODS_SLIDES.md): encoder 2,000 → 512 → 128 → d with a linear bottleneck, and a mirrored decoder. The loss is L = L_rec + λ_loc·L_loc + λ_glob·L_glob. L_loc attracts one sampled 15-NN neighbour and repels five non-neighbours, using q = 1/(1+‖z_i−z_j‖²). L_glob matches mean-normalized random-pair distances between the latent space and the 50 PCs.
- **Ablations**: AE, AE + local, AE + global, SP-AE, with fixed architecture and optimizer.
- **Weight selection** (README.md, `results/summary_val_search_full.csv`): a 16-trial grid at 2-D, seed 0, scored on **validation** only. The rule was fixed before scores were viewed: maximize the mean of trustworthiness and distance Spearman, and prefer smaller weights within 0.005. 10-D reuses the 2-D weights without a separate search.
- **Final runs**: seeds 0–4, d = 2 and 10; test scored once on a fixed 10,000-cell sample, 50-PC reference for all methods.
- **Metrics**: local = k-NN preservation, trustworthiness (k=10); global = distance Spearman, triplet accuracy; plus k-NN cell-type accuracy.

## 3. Input and configuration table

| Method | Input space | Dims | Seeds | New-cell mapping | Configuration |
|---|---|---|---|---|---|
| PCA | 2,000 scaled HVGs | 2, 10 | 1 (deterministic) | `pca.transform` (exact) | full SVD |
| t-SNE (openTSNE) | 50 PCs | 2 only | 0–4 | `transform` (approximate) | perplexity 30 |
| UMAP | 50 PCs | 2, 10 | 0–4 | `transform` (approximate) | n_neighbors 15, min_dist 0.1 |
| PaCMAP | 50 PCs | 2, 10 | 0–4 | `transform(basis=train)` (approximate) | n_neighbors 10, MN 0.5, FP 2.0 |
| Parametric UMAP | 50 PCs | 2 only | 0–4 | encoder (direct) | umap-learn defaults, 3×100 encoder, default graph objective |
| AE / AE+local / AE+global / SP-AE | 2,000 scaled HVGs (rec.); 50-PC reference for structure terms | 2, 10 | 0–4 | encoder (direct) | see weights below |

Sources: `scripts/run_baselines.py`, `scripts/run_parametric_umap.py`, README.md.

Selected weights (AE + local: λ_local 0.1; `results/summary_val_search_full.csv`):

| Version | λ_local | λ_global | Val score |
|---|---|---|---|
| AE + global | 0 | **0.1** | 0.858370 |
| SP-AE | 0.1 | **10** | 0.853513 |

**The selected global weights differ by a factor of 100** (AE + global 0.1 versus SP-AE 10). The final AE + global versus SP-AE comparison therefore changes two coefficients at once. It cannot isolate an interaction between the loss terms. **We make no claim of causal synergy.**

## 4. Closest prior work

| Work | Relation to this project | Key difference |
|---|---|---|
| Sainburg, McInnes & Gentner 2021, *Parametric UMAP* (Neural Computation; PMC8516496) | §5.3 adds a Pearson-correlation global distance loss. §5.4 adds an autoencoder reconstruction loss. | Our run uses the **default** Parametric UMAP graph objective, at 2-D only, without the global-correlation or reconstruction options. The original method therefore supports components we did not test. SP-AE's local term samples one neighbour and five negatives (not the UMAP fuzzy graph), and its global term is a scale-normalized squared loss, rather than a negative-Pearson objective. |
| Duque et al. 2023, *Geometry Regularized Autoencoders* (IEEE TPAMI; PMC10339657) | §3.2 regularizes an AE bottleneck towards a reference embedding (default PHATE, also UMAP), weighted by λ. | GRAE matches a **precomputed** embedding point by point. SP-AE matches relative pair distances to the 50 PCs and adds a neighbour term. We did not run GRAE. |
| Wang et al. 2021, *Understanding How Dimension Reduction Tools Work* (JMLR 22; PaCMAP) | Frames the local–global trade-off; introduces PaCMAP (our baseline). | Nonparametric; new cells are placed approximately. |
| umap-learn Parametric UMAP docs | Default 3×100 encoder; `global_correlation_loss_weight`, `parametric_reconstruction`, `autoencoder_loss` options. | We used the default encoder and graph objective; reconstruction and global-correlation extensions were disabled. |

## 5. Defensible contribution

1. A **test-isolated evaluation** on one donor. Preprocessing is fitted without test cells, weights are chosen on validation by a rule fixed in advance, test cells are scored once, and all methods share one metric reference.
2. A **fixed-architecture comparison of four loss variants** (AE, +local, +global, both), with shared optimizer settings and version-specific validation-selected coefficients.
3. An observation, **among the evaluated configurations only**: at 10-D, SP-AE has the highest test mean on all four structure metrics, while PCA keeps the highest cell-type accuracy. At 2-D no method wins both sides.

Novelty is limited: Parametric UMAP and GRAE already combine encoders with structure and reconstruction losses. The contribution is a fixed-architecture empirical comparison with explicit selection and evaluation boundaries. No state-of-the-art or biological-discovery claim is made.

## 6. Quantitative findings (test, mean over 5 seeds; PCA one run)

Source: `results/summary_test.csv`.

**2-D (primary)**

| Method | k-NN | Trust. | Dist. Spearman | Triplet | Cell-type |
|---|---|---|---|---|---|
| t-SNE | **0.1060** | **0.9067** | 0.5922 | 0.7035 | 0.6525 |
| UMAP | 0.0731 | 0.8889 | 0.7918 | 0.7368 | 0.6326 |
| PaCMAP | 0.0739 | 0.8772 | 0.8075 | 0.7517 | 0.6293 |
| Parametric UMAP | 0.0596 | 0.8673 | 0.7978 | 0.7261 | 0.6403 |
| PCA | 0.0212 | 0.7890 | **0.9007** | 0.7854 | 0.6415 |
| AE | 0.0382 | 0.8511 | 0.7209 ± 0.1179 | 0.7378 | **0.6641** |
| AE + local | 0.0430 | 0.8488 | 0.7174 | 0.7198 | 0.6483 |
| AE + global | 0.0385 | 0.8533 | 0.8653 | 0.7794 | 0.6619 |
| SP-AE | 0.0322 | 0.8368 | 0.8797 | **0.7950** | 0.6514 |

At 2-D, t-SNE leads locally, PCA on distance Spearman, SP-AE on triplet. The 2-D Pareto frontier holds AE + global, PaCMAP, PCA, SP-AE, t-SNE and UMAP. Plain AE is seed-unstable (distance Spearman SD 0.1179).

**10-D (secondary)**

| Method | k-NN | Trust. | Dist. Spearman | Triplet | Cell-type |
|---|---|---|---|---|---|
| SP-AE | **0.1729** | **0.9531** | **0.9615** | **0.8611** | 0.6880 |
| AE + global | 0.1122 | 0.9365 | 0.9434 | 0.8268 | 0.6788 |
| AE + local | 0.1348 | 0.9435 | 0.8116 | 0.7304 | 0.6747 |
| AE | 0.0877 | 0.9177 | 0.8858 | 0.7914 | 0.6743 |
| PCA | 0.0747 | 0.8883 | 0.9536 | 0.8510 | **0.6999** |
| UMAP | 0.1220 | 0.9410 | 0.8269 | 0.7505 | 0.6544 |
| PaCMAP | 0.1047 | 0.9240 | 0.8276 | 0.7598 | 0.6406 |

Compared with the best tested non-AE baseline (`results/analysis/test_10d_gains.csv`), SP-AE is ahead by +0.0509 k-NN (UMAP), +0.0121 trustworthiness (UMAP), +0.0079 distance Spearman (PCA) and +0.0101 triplet (PCA). It is behind by −0.0119 cell-type accuracy (PCA). Differences of means, not significance tests; this study includes no 10-D t-SNE or Parametric UMAP runs. The only 10-D Pareto member for trustworthiness versus distance Spearman is SP-AE (`results/analysis/pareto_test.csv`).

**Generalization** (`results/generalization_test.csv`, test minus train): at 2-D, SP-AE has the smallest mean absolute change (0.0023), t-SNE the largest (0.0334). At 10-D, SP-AE's mean absolute change is 0.0068 (4th of seven configurations), behind AE 0.0043, AE + global 0.0050 and PCA 0.0061. Its k-NN change is −0.0211. Small gaps can coexist with low quality.

**Reference robustness** (`results/robustness_reference_val.csv`, validation, seed 0, global metrics only): with the 2,000 genes as the reference instead of the 50 PCs, the sign of SP-AE minus PCA is the same under both references for all four dimension–metric pairs. It is negative only for 2-D distance Spearman. At 10-D it is +0.0075 distance Spearman and +0.0261 triplet versus genes. The method rank correlation for distance Spearman (PCs versus genes) is 0.95 (2-D) and 0.93 (10-D), re-derived from the CSV and matching README.md.

## 7. Post-hoc validation matched-weight analysis (descriptive)

**Post-hoc, validation split only, 2-D, seed 0. No test cells were used and nothing was retuned.** Source: `results/analysis/matched_weight_validation.csv`. Each row adds λ_local = 0.1 while holding λ_global fixed, using existing grid trials. Δ = after − before.

| λ_global | Δ k-NN | Δ trust. | Δ dist. Spearman | Δ triplet | Δ cell-type | Δ score |
|---|---|---|---|---|---|---|
| 0 | +0.0085 | −0.0023 | −0.0517 | −0.0315 | −0.0126 | −0.0270 |
| 0.1 | +0.0047 | −0.0056 | −0.0497 | −0.0286 | −0.0018 | −0.0276 |
| 1 | +0.0076 | +0.0091 | −0.0156 | −0.0200 | +0.0026 | −0.0033 |
| 10 | +0.0047 | +0.0093 | −0.0036 | −0.0034 | +0.0129 | +0.0029 |

Adding the local term always raised k-NN preservation and lowered both global metrics; the global cost shrank as λ_global grew. This is one seed at one dimension. It gives **no** evidence about 10-D (no matched grid was run) and does not establish synergy.

## 8. Limitations

- One donor, one split; SDs are sample SDs (ddof=1) across algorithm seeds; PCA is one deterministic run.
- PCA and AEs see 2,000 genes; other baselines see 50 PCs. The 50-PC metric reference is also SP-AE's training target, which may favour it; the gene-reference check covers only validation, seed 0, global metrics.
- 10-D weights are reused from the 2-D search. Tuning budgets, architectures and hardware differ across methods. Validation participated in unsupervised preprocessing, while test cells did not.
- Parametric UMAP ran at 2-D with defaults only; its global-correlation and autoencoder variants were not tested.
- Cell-type accuracy spans only 0.63–0.70 across methods.

## 9. References

- Sainburg, McInnes & Gentner (2021). [Parametric UMAP](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516496/), §§5.3–5.4.
- [Parametric UMAP documentation](https://umap-learn.readthedocs.io/en/latest/parametric_umap.html).
- Duque et al. (2023). [Geometry Regularized Autoencoders](https://pmc.ncbi.nlm.nih.gov/articles/PMC10339657/), §3.2.
- Wang et al. (2021). [Understanding How Dimension Reduction Tools Work](https://jmlr.org/papers/v22/20-1061.html).

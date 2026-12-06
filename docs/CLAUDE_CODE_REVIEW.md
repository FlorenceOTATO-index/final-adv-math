# Claude code review: `scripts/analyze_final_results.py`

Scope: the new standard-library analysis script and `tests/test_analyze_final_results.py`, checked against `results/summary_test.csv`, `results/summary_val_search_full.csv`, `results/generalization_test.csv`, `results/robustness_reference_val.csv` and the generated `results/analysis/*`. Pinned source: `06cf94833a30faba0323841acdd3307674df5b1b` (the commit as stated in the task; see limitation S1). This is a review of a post-hoc description of fixed artifacts. Nothing here suggests retuning anything on the test split.

What I did: read all the code and tests, checked the generated outputs against the source CSVs by hand, recomputed the SHA-256 of the four source files, and ran the new test module once (`python3 -B -m unittest tests.test_analyze_final_results`). The module ran 7 tests and all passed, and it wrote only to a temporary directory. I edited no source, model, training or analysis file.

## Verdict

None of the issues below changes a number in the report. Weights, dimensions and seeds are matched correctly. The sign convention, rounding tolerance and Pareto dominance logic are right, the output is deterministic, and the source files are not modified. The issues are about scope and presentation: they affect what the slides can safely claim.

## Issues, ranked by severity

### M1 (Medium, not a bug): 10-D comparison hides the selected weights and the AE ablations

- **Where:** `parse_summary` (lines 60-76) drops the `lambda_local`/`lambda_global` columns. `baseline_gains` (lines 123-145) compares only against `BASELINES` (line 27), which contains no AE variants.
- **Effect:** the outputs never record that SP-AE uses (0.1, 10) while AE+global uses (0, 0.1). The closest competitor is also hidden for three metrics:
  - trustworthiness: AE+local 0.9435, not UMAP 0.9410, so the SP-AE margin is +0.0096 rather than +0.0121;
  - k-NN preservation: AE+local 0.1348, not UMAP 0.1220, so the margin is +0.0381 rather than +0.0509;
  - distance Spearman: PCA is still the closest (0.9536); AE+global is 0.9434.

  SP-AE still has the highest mean on all four structure metrics among every evaluated 10-D configuration. That statement holds.
- **Proposed minimal fix:**
  1. Keep the two lambda columns in `parse_summary`, as `None` for baselines.
  2. Emit `spae_lambda_local`/`spae_lambda_global` in `test_10d_gains`.
  3. Add a column `best_other_any` (best of every other method at the same `d`) next to `best_baseline`.
  4. Add one scope sentence saying the final weights differ by version, so the ablation rows do not isolate the effect of any single term.
- **Verification:** extend `test_best_baseline_is_metric_specific_and_dimension_matched` with an `ae_local` row that beats UMAP. Assert that `best_baseline` stays `umap` and that `best_other_any` is `ae_local`.

### M2 (Medium, evidence boundary): 10-D runs reuse weights chosen on 2-D, seed 0, and the SP-AE choice was a near tie

- **Where:** the `scopes["matched_weights"]` text (line 228) and the matched-weight section of the Markdown report (lines 253-260). The selection rule is in README lines 102-105 ("10-D reuses the 2-D weights").
- **Facts:** the README rule, applied to `summary_val_search_full.csv`, reproduces the selected settings. SP-AE (0.1, 10) scores 0.853513 against 0.848233 for (0.1, 1), a gap of 0.00528, just above the 0.005 tie threshold. One seed decided it. On the same validation selection score, AE+global (0.858370) is above SP-AE (0.853513).
- **Effect:** the 2-D matched-weight deltas cannot support any 10-D interpretation, and the 10-D result rests on weights transferred from 2-D. The script already avoids a synergy claim, but it does not state this transfer.
- **Proposed minimal fix:** add one scope line: "10-D runs reuse weights selected on 2-D validation, seed 0; the SP-AE choice cleared the 0.005 tie rule by 0.0003." No code logic changes.
- **Verification:** manual check against the README table (values above).

### L1 (Low): direction labels below the rounding resolution, and `-0.0` in the output

- **Where:** `generalization_gaps`, line 215. The source has `ae_global,10` triplet change `-0.0`. It is labelled `unchanged`, which is correct, but it is serialized as `-0.0` in `generalization_gaps.csv`.
- Several changes are within the rounding resolution or the seed SD but are still labelled `increase`/`decrease`. Examples: UMAP 10-D trustworthiness +0.0003 (SD 0.0003), AE 10-D distance Spearman +0.0002, SP-AE 10-D triplet −0.0003.
- **Proposed minimal fix:** normalize with `change = change + 0.0`. Add a `within_rounding` flag (`abs(change) <= 0.00015`), or say in the report that these signs are not interpretable.
- **Verification:** a unit case with `*_change = "-0.0"` should give `0.0` and `unchanged`.

### L2 (Low): `mean_abs_change` is passed through unchecked

- **Where:** line 216 copies `mean_abs_change` without checking it.
- I checked it by hand. For SP-AE 2-D, (0.0004 + 0.0052 + 0.0016 + 0.0019) / 4 = 0.0023, which matches. It is computed from rounded method means (`generalization_table.py`, line 60), as the report says.
- **Proposed fix:** assert that `abs(mean(abs(changes)) - reported) <= 0.00005 + 1e-9`.

### N1 (Nit): headings and Markdown omissions

- The heading "Held-out 10-D gains" (line 261) sits over a table with a negative cell-type row (−0.0119). Rename it to "Held-out 10-D differences".
- The Markdown matched-weight table (lines 255-259) leaves out the cell-type and score deltas, which are in the CSV/JSON. For example, at global weight 10, cell-type changes by +0.0129 and score by +0.0029. Either add them or say they are left out.

### T1 (Test gaps; future work, not bugs)

- `robustness_comparison` has no direct test (missing pair, duplicate key).
- There is no golden test that runs the script on the pinned CSVs and asserts the frontier sets, the best baselines and the matched statuses.
- There is no test for an unparsable trial ID, for real `0p1`-style trial names (the regex reads only `d`/`s`, so they work today), or for `-0.0`.

## Items checked and found correct (not issues)

| Focus | Finding |
|---|---|
| Weight/dim/seed matching | `TRIAL` (line 34) reads `d`/`s` from the trial ID. Float keys `number("0.1") == 0.1`. Duplicates raise an error, and missing pairs are reported, never filled with zero. All 4 global weights matched. |
| Rounding/tolerance | Changes are rounded to 6 dp. The gap tolerance 0.000151 is three independent 4-dp roundings (3 × 0.00005). Per-seed changes average linearly, so `change` is the difference of the means. |
| Sign | Test minus train and SP-AE minus PCA are both labelled consistently in the CSV, JSON and Markdown. |
| PCA SD | Empty SD ↔ `n_seeds=1`. PCA is deterministic: `svd_solver="full"`, seed 0 only (`run_baselines.py` lines 48 and 92). The report's wording is correct. |
| Pareto | The dominance test is correct (≥ on both, > on one, ties do not dominate). The frontiers check out by hand: 2-D {ae_global, pacmap, pca, spae, tsne, umap}, 10-D {spae}. |
| Determinism / mutation | `sort_keys` and sorted rows. The test checks byte-identical reruns and unchanged sources. The recomputed SHA-256 of all four sources matches the report. |
| Causal / inferential wording | The script makes no synergy, significance or SOTA claims, and the scope strings bound every section. |

## Result correctness table

| Output | Checked against | Status |
|---|---|---|
| `matched_weight_validation.csv` (4 rows) | `summary_val_search_full.csv` | Correct (e.g. g = 10: Δtrust 0.832257 − 0.822956 = 0.009301) |
| `test_10d_gains.csv` | `summary_test.csv` 10-D rows | Correct within the non-AE scope (see M1) |
| `pareto_test.csv` | `summary_test.csv` | Correct |
| `robustness_reference_comparison.csv` | `robustness_reference_val.csv` | Correct (8 rows, seed 0, validation) |
| `generalization_gaps.csv` | `generalization_test.csv` | Correct, apart from `-0.0` (L1) |
| Checksums in `final_results_analysis.md` | `shasum -a 256` of the 4 sources | Match |

## Source-access limitations

- **S1:** the snapshot folder has no `.git`; `git` resolves to an unrelated parent repository. I could not confirm commit `06cf948…` independently. `--source-ref` is recorded as given (line 304), not checked.
- **S2:** the script that aggregates `summary_*.csv` (mean ± SD over seeds) is not in the snapshot, so I could not check whether the SD uses ddof=0 or ddof=1.
- **S3:** I could not verify that the robustness rows use the final selected weights, because `robustness_reference_val.csv` has no lambda columns. Its PCA and SP-AE 10-D values do match the validation means in `summary_val.csv` (0.9475 and 0.9604).
- **S4 (cross-document note for the slides):** README line 253 says "closer to 0 = generalizes better". That is stronger than the analysis's own caution that a small gap can occur at low quality. The slides should follow the analysis wording.

---

## Round 2 verification (after the Codex fixes)

I re-read the current `scripts/analyze_final_results.py` (350 lines) and `tests/test_analyze_final_results.py`, and reran only the new test module: `python3 -B -m unittest tests.test_analyze_final_results` ran **8 tests, OK**. The tests wrote only to a temporary directory. The SHA-256 hashes of the four source CSVs are unchanged (`fff19ae5…`, `af58e1fd…`, `97e36f66…`, `4b01d0f5…`). I edited no code, scores or other documents.

### Status of round 1 findings

| ID | Status | Evidence |
|---|---|---|
| M1 | **Fixed** | `parse_summary` keeps `lambda_local`/`lambda_global`, as `None` for baselines (lines 74-77). `baseline_gains` adds `best_other_any` and the `other_any_*` columns, including the competitor's weights, plus `delta_vs_best_other_any` (lines 135-156). The regenerated `test_10d_gains.csv` gives: k-NN ae_local 0.1348 (+0.0381), trustworthiness ae_local 0.9435 (+0.0096), distance Spearman PCA (+0.0079), triplet PCA (+0.0101), cell-type PCA (−0.0119). It records the SP-AE weights (0.1, 10.0). All values match `summary_test.csv`. The test covers the ae_local override and the weight columns (test lines 94-98). |
| M2 | **Fixed** | `scopes["selection"]` (line 241) says 10-D reuses the 2-D, seed-0 validation weights and that the coefficients differ by version. It is printed near the top of the Markdown report (line 268). The 0.0003 tie-rule margin is not stated, which is acceptable: it is context, not a correctness issue. |
| L1 | **Fixed** (the `-0.0` part) | `+ 0.0` at line 220. `generalization_gaps.csv` now shows `ae_global,10,…,triplet_accuracy,…,0.0,unchanged`. There is a new test, `test_signed_zero_is_reported_as_unchanged_positive_zero`. Not adding a rounding or significance flag is acceptable, because the generalization scope (line 246) and the report (line 301) now say "Directions describe reported means, not statistical significance." |
| L2 | Declined, by your decision | `mean_abs_change` is still passed through unchecked. My manual check from round 1 still holds. |
| N1 | **Fixed** (heading) | The heading is now "10D differences" (line 277). The cell-type and score deltas are still left out of the Markdown matched-weight table, but they are in the CSV/JSON (see R2-3). |
| S2 | **Resolved** | `scripts/make_results_table.py` line 54 computes `v.std(ddof=1)`, so the summary SDs are **sample** SDs over seeds. Single-seed rows (PCA) are printed with no SD, which matches the existing "missing PCA SD" wording. |

### New observations (round 2)

- **R2-1 (Nit):** the heading "10D differences" (line 277) differs from the "10-D" spelling used everywhere else in the report and in the scopes. This is cosmetic.
- **R2-2 (Nit):** the claim-boundary list (line 304) does not include the new `selection` scope. It is printed earlier (line 268), so nothing is lost. The `test_gains` scope (line 243) still mentions only non-AE baselines, even though the report now also shows the best other configuration. Consider adding "best other configuration also reported".
- **R2-3 (Nit, carried over):** the Markdown matched-weight table (lines 271-275) still leaves out the cell-type and score deltas. `RESEARCH_SYNTHESIS.md` §7 includes them, so the two documents differ only in which columns they show.
- No regressions. Matching, sign, tolerance, Pareto logic, determinism (`sort_keys`, the new `final_configurations` key is deterministic) and source immutability are unchanged and correct.

### Sanity check: `MATHEMATICAL_SUPPLEMENT.md` (current version)

The corrections are mathematically right and match the code:
- the combined invariance and uniqueness statement in §1 (isometries for both terms, uniform scale for the unclamped global term, and no uniqueness claim);
- the clamped negative loss $\ell_-^\epsilon$, which equals $-\log(1-q)$ for $r^2\ge\epsilon$;
- the general $+(\bar u-\bar v)^2$ term, with the normalized mean equal to 1 when the original mean is exactly $\epsilon$;
- the smaller tail batch (49,346 mod 512 = 194, checked);
- Spearman invariance under strictly increasing transformations.

The 2/r gradient correction is still in place. Remaining items:
- **R2-M1 (Minor):** `wc -w` gives **1,213** words, against the ≤1,200 limit. LaTeX tokens inflate the count, so the prose is likely under the limit. If the limit is enforced with `wc`, trim about 15 words.
- **R2-M2 (Nit):** the Q2 answer says "overall latent scale does not affect $L$" without the "unclamped" qualifier that §3 and Q1 now carry. Add "(while mean clamps are inactive)" for consistency.

### Sanity check: `RESEARCH_SYNTHESIS.md` (current version)

I spot-checked the numbers again against `summary_test.csv`, `generalization_test.csv`, `robustness_reference_val.csv` and `matched_weight_validation.csv`, and all are correct. The Parametric UMAP wording ("default encoder and graph objective; extensions disabled") is consistent with `run_parametric_umap.py` lines 91-92, which pass only `n_components`, `random_state`, `verbose` and `keras_fit_kwargs`. The PCA/new-cell and "no 10-D t-SNE/Parametric UMAP runs" wording is now accurately bounded. Remaining concrete problems:
- **R2-R1 (Minor, selective comparison):** §6 Generalization says "At 10-D, SP-AE's k-NN change is −0.0211 versus −0.0459 (UMAP)." UMAP is the method with the largest 10-D k-NN drop. AE (−0.0095), AE + global (−0.0104) and PCA (+0.0033) have smaller k-NN changes. On the 10-D `mean_abs_change`, SP-AE (0.0068) ranks 4th of 7, behind AE 0.0043, AE + global 0.0050 and PCA 0.0061. Suggested wording: "At 10-D, SP-AE's mean absolute change (0.0068) is mid-range (4th of 7); its k-NN change is −0.0211."
- **R2-R2 (Minor, stale):** Discrepancy #1 in §9 says the analysis compares only against non-AE baselines. That is no longer true: `test_10d_gains.csv` now includes `best_other_any` (ae_local, 0.9435). Remove the item or mark it fixed. Discrepancy #4 still holds.
- **R2-R3 (Minor):** `wc -w` gives **1,846** words, against the ≤1,800 limit. Table pipes inflate the count, but if the limit is enforced with `wc`, trim about 50 words. Removing stale discrepancy #1 helps.
- **R2-R4 (Optional):** §8 could now say the SDs are sample SDs (ddof = 1) over 5 algorithm seeds, per `make_results_table.py`.

### Round 2 source-access notes

- `docs/SOURCE_SNAPSHOT.json` and `docs/EXPERIMENT_DESIGN.md` are acknowledged as written by Codex. I did not independently re-verify the 26 blob hashes, because this folder still has no `.git`, so S1 stays a limitation on my side.
- S3 is unchanged: the robustness CSV still has no lambda columns.

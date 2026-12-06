# Research completion: implementation and cross-review

Completed 5 December 2026 (America/Los_Angeles).

This change consolidates the existing Zheng68k experiments into reproducible
analysis and final presentation material. It adds no training runs, new data,
test-based weight selection or changes to the recorded scores.

## Division of work and independent review

| Work | Author | Independent check | Outcome |
|---|---|---|---|
| Standard-library analysis and tests | Codex validity agent | Claude Code master, two review rounds | Matched keys, signs, rounding, frontier logic, determinism and source immutability checked; 8 tests pass |
| Research motivation, literature and contribution | Claude Code research subagent | Claude Code master, Codex novelty agent and root | Claims bounded to evaluated pipelines; overlap with Parametric UMAP and GRAE disclosed |
| Mathematical supplement | Claude Code mathematics subagent | Claude Code master, Codex mathematics agent and root | Gradient asymptotic, clamps, finite-sample interpretation and non-uniqueness wording corrected |
| Experimental protocol and README clarification | Codex root and validity agent | Code/validity and delivery agents | Test isolation, train-plus-validation preprocessing and unequal final coefficients disclosed |
| Native Google Slides | Codex delivery agent and root | Numeric readback plus root visual review | 24 slides; editable text, tables, diagrams and error bars; no image elements |

Claude Code was used in its signed-in desktop Code session after the CLI reported
no active login. Its master launched two parallel subagents, wrote the research
and mathematics drafts, and reviewed the independently written analysis code.
Codex then reviewed and corrected those drafts. Claude Code performed a second
code/document check after the fixes. Its detailed observations remain in
[CLAUDE_CODE_REVIEW.md](CLAUDE_CODE_REVIEW.md); that file is a review history,
so its earlier findings should be read together with the resolution table below.

## Findings and resolutions

| Finding | Resolution in final deliverables |
|---|---|
| Comparing SP-AE only with non-AE baselines hides its closest AE competitor | Derived 10D table now reports both the best non-AE baseline and best other recorded configuration, including coefficients |
| Final AE versions use different coefficients | Tables describe selected configurations; matched-weight comparisons are separately labelled 2D, validation, seed 0 |
| 10D coefficients were selected at 2D | Transfer stated in protocol, report, README and slide notes |
| A small train/test gap can accompany low quality | Gap direction and absolute held-out scores are separated; 10D SP-AE stability is described as mid-range, not best |
| Reconstruction does not determine latent geometry | Invertible-reparameterization proof and a three-point anisotropic example added; no unique-geometry claim |
| Repulsive-gradient magnitude near coincident points | Corrected to order 2/r outside the numerical clamp |
| Mean normalization and correlation identity need conditions | Positive mean/floor conditions, population moments and zero-variance limitations stated; Pearson identity distinguished from Spearman evaluation |
| Broad novelty or robustness language | Contribution is empirical and implementation-specific; gene-space evidence is limited to two global validation metrics, seed 0 |
| Review round 2 noted stale research text and length | Stale draft sections removed, references linked, final mathematics and research documents shortened; final independent novelty check found no blocking claims |
| Full 2D table collided with its caption in the first export | Font and row geometry corrected; second export checked with all nine method rows visible |

## Verification

The immutable upstream input is commit
`06cf94833a30faba0323841acdd3307674df5b1b`, tree
`a69e5111f08c0bdffedca15a06b9e8ce50aa888e`.
[SOURCE_SNAPSHOT.json](SOURCE_SNAPSHOT.json) lists 26 upstream files with Git
blob SHA-1 and SHA-256 values. Root independently verified the downloaded bytes
against those Git blob IDs. The manifest describes the upstream inputs, including
the original README, rather than the modified README on this branch.

The analysis records SHA-256 values for its four source score tables and does
not overwrite them. Its tests exercise matched and missing comparisons,
duplicate handling, dimension-specific competitors, Pareto membership, gap
consistency, signed zero, deterministic reruns and unchanged source bytes.
The author and Claude Code independently ran the final eight-test module.

```bash
python3 -B -m unittest discover -s tests -p test_analyze_final_results.py -v
python3 -B scripts/analyze_final_results.py --source-ref 06cf94833a30faba0323841acdd3307674df5b1b
```

Final code SHA-256:

```text
scripts/analyze_final_results.py
d0b08dacb470f81725a1095b892848f46efa77bca1399f094bd7a9f1053bc2ee
tests/test_analyze_final_results.py
a4b073f064a7e98dbf696c29613667377676444caf4d7d11c6f456e108bc10c6
```

Slides were read back from the native presentation, checked for numeric agreement
with the pinned tables, exported and visually inspected across all 24 pages.
The automatic layout check reported zero issues; the visual check caught the
appendix-table collision described above. Speaker notes retain source links,
sample SDs and evidence boundaries.

## Research interpretation

This work strengthens the answer to the professor's requests for a meaningful
problem, contemporary comparison and technical substance. It does not establish
a new general-purpose dimensionality-reduction method, causal synergy, universal
state-of-the-art performance or biological discovery. Remaining limitations
include one donor/split, unequal pipeline inputs and budgets, and the absence of
10D Parametric UMAP, GRAE and scvis results. The report and slides preserve these
limits rather than treating unfinished comparisons as completed experiments.

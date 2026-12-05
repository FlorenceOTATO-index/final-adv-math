# Autoencoder handoff

Owner: Tzu-Yang (code and dev5k checks). Full-data GPU runs: Melody.

## Scope and decisions

- Architecture: 2,000 → 512 → 128 → d → 128 → 512 → 2,000, d ∈ {2, 10}.
- Adam, learning rate 0.001, batch size 512, at most 200 epochs, patience 20.
- Four versions share the architecture: `ae`, `ae_local`, `ae_global`, `spae`.
- Reconstruction uses the supplied 2,000 scaled HVGs. Both structure losses use
  the shared 50-PC reference (confirmed by Tzu-Yang on Dec 5).
- The grid saves every trial. Jue's common **validation** metrics determine the
  final settings; no automatic selection rule is added (confirmed Dec 5).
- Use Haozhe's existing data and neighbor tables; do not preprocess again.
- Baseline runners, evaluation metrics, and final results figures belong to the
  other teammates and are not changed by this implementation.

## Loss definitions

Reconstruction: mean squared error over cells and genes.

Local: one positive is sampled uniformly from the anchor's supplied 15 nearest
neighbors in PC space. Five negatives are sampled uniformly with replacement
from the same split, excluding self and all 15 neighbors. With
`q(i,j) = 1 / (1 + ||z_i-z_j||²)`, the loss per anchor is
`-log q(anchor,positive) - sum_negative log(1-q(anchor,negative))`.
Average over anchors. The inverse-quadratic kernel fixes a=b=1; this is a
negative-sampled, unweighted graph loss, not the full UMAP fuzzy-graph loss.

Global: sample one non-self random partner per anchor within the minibatch.
Compute Euclidean distances in the 50 PCs and in the latent space. Divide each
distance by the mean distance of its own space, then take the mean squared
difference. The latent mean is differentiated, not detached. The epsilon floor
is 1e-6 for numerical stability.

Total: `reconstruction + lambda_local * local + lambda_global * global`.

Each training split stays separate from validation. Validation uses fixed
positive/negative and random-pair samples across epochs. Early stopping restores
the checkpoint with the smallest weighted validation loss **within that run**,
including the initial checkpoint if no epoch improves it. Weighted validation
losses from different lambda settings must not be used to choose a grid winner.
Initial weights, minibatch order, and each kind of pair sampling use separate
seeded random streams so enabling a loss does not change the minibatch order.

## Run on the fixed development set

From the repo root, install the existing requirements. Set `DATA220_DRIVE` to
the team's shared folder, which contains `data/`, `embeddings/`, and `models/`.

```bash
python scripts/run_autoencoder.py --set dev5k --seeds 0 --device cpu
```

For a short development check, add `--epochs 30 --patience 10`. The default
protocol remains 200/20. CPU checks establish correctness and reproducibility
on the same environment; CPU and CUDA results need not be bit-for-bit equal.
All final ablations should run on Melody's same RTX 4070.

## Melody: validation grid and final runs

```bash
python scripts/run_autoencoder.py --set full --grid --dims 2 --seeds 0 --device cuda
```

This creates 16 trials: plain AE once, local-only three, global-only three,
and SP-AE nine. The grid is {0.1, 1, 10} for each active term. Outputs go into
`search/full/` under each destination. Only train and validation embeddings
are saved. `--grid --export-test` is rejected.

Once Jue's validation metrics identify the weights, invoke the runner separately
for each version, passing the selected weights explicitly:

```bash
python scripts/run_autoencoder.py --set full --versions ae --dims 2 --seeds 0,1,2,3,4 --device cuda --export-test
python scripts/run_autoencoder.py --set full --versions ae_local --dims 2 --seeds 0,1,2,3,4 --device cuda --lambda-local 1 --export-test
python scripts/run_autoencoder.py --set full --versions ae_global --dims 2 --seeds 0,1,2,3,4 --device cuda --lambda-global 1 --export-test
python scripts/run_autoencoder.py --set full --versions spae --dims 2 --seeds 0,1,2,3,4 --device cuda --lambda-local 1 --lambda-global 1 --export-test
```

**The `1` values above are syntax examples, not selected settings.** Replace them
with the validation-selected weights before final runs. Run 10-D as the agreed
secondary experiment after its settings are settled; this code does not choose
whether to reuse the 2-D weights or tune 10-D separately.

## Outputs and compatibility

- `results/{version}_d{d}_s{seed}.json`: config, seed, device, source/data hashes,
  git commit/dirty state, timing, parameter count, and training/validation curves.
  Final runs retain the baselines' `fit_time_s` and `embed_val_test_time_s`
  fields; the latter is null until test export is explicitly enabled.
- `embeddings/{version}_d{d}_s{seed}.npz`: `emb_train`, `emb_val`; also `emb_test`
  only with `--export-test`. Rows match `data.load_set()` exactly.
- `models/{version}_d{d}_s{seed}.pt`: best weights, config, input dimension.
- Development filenames have `_dev5k`; grid filenames also include both weights.
- Matching completed runs are skipped. Partial/incompatible files cause an error.
  Use a new output folder or `--overwrite` only for your own runs.
- A completion JSON is written after the model and embeddings are saved. Files
  use atomic replacement so an interrupted write is not marked complete.

No cell-type labels are used in training. No held-out metric, baseline score,
cross-weight ranking, or final-model claim is produced here.

Reload a checkpoint for new cells:

```python
import torch
from autoencoder import Autoencoder, encode
checkpoint = torch.load("MODEL_PATH.pt", map_location="cpu", weights_only=True)
c = checkpoint["config"]
model = Autoencoder(checkpoint["input_dim"], c["latent_dim"], tuple(c["hidden_dims"]))
model.load_state_dict(checkpoint["state_dict"])
new_embeddings = encode(model, new_scaled_genes)
```

New genes must already use the team's fitted preprocessing. This function does
not refit preprocessing or the encoder.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover split-safe negative sampling, attraction/repulsion gradients,
scale-free global distances and gradient correctness, all four ablations without
test/label access, restoration of the best checkpoint, CPU repeatability, and
the prohibition on test export during grid search. Actual dev5k development
results are recorded separately under `results/dev_smoke/`.

## Team handoff

Pull the shared repository commit before the GPU smoke test:

```bash
git pull --ff-only
python -m unittest discover -s tests -v
```

Melody should run the 5K smoke test on the RTX 4070 before starting full-data
runs. All team members should use the same shared commit. Source, tests, methods
notes, and development JSON records are in Git; shared data and model binaries
stay on Drive. See `docs/DEV5K_VERIFICATION.md` for development provenance.

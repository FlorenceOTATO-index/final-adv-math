# dev5k implementation verification

Date: Dec 5, 2026. These are development checks, not final benchmark results.

Shared data: 5,001 cells, with 3,601 train / 400 validation / 1,000 held-out.
Architecture: 2,000 → 512 → 128 → d → 128 → 512 → 2,000.
Seed 0; CPU, 4 intra-op threads; 30 epochs maximum, patience 10; batch size 512
(the final minibatch contains the remaining cells). Active loss weights are 1.
The final protocol defaults remain 200 epochs / patience 20, seeds 0-4.

| Version | Dimension | Initial val loss | Best val loss | Best epoch |
| --- | --- | --- | --- | --- |
| ae | 10 | 0.328065 | 0.281947 | 21 |
| ae | 2 | 0.329934 | 0.286052 | 26 |
| ae_global | 10 | 0.457256 | 0.303321 | 29 |
| ae_global | 2 | 0.643460 | 0.389233 | 30 |
| ae_local | 10 | 19.181854 | 2.090324 | 30 |
| ae_local | 2 | 29.117686 | 2.400335 | 26 |
| spae | 10 | 19.311044 | 2.165954 | 29 |
| spae | 2 | 29.431212 | 2.544969 | 30 |

Each row uses its own weighted objective. Do not rank versions or choose weights
by comparing these total-loss values. All eight runs reduced their own fixed
validation objective.

Verification completed:

- Seven unit tests passed, including split safety, loss gradients, scale
  invariance, best-checkpoint restoration and repeatability.
- All eight saved checkpoints reloaded with weights_only=True and reproduced
  their saved validation embeddings within rtol=atol=1e-6.
- Saved embeddings are finite and have the correct train/validation row counts
  and dimensions. No test embedding or test metric was produced.
- Source SHA-256 values in all eight run records match the delivered Python
  files. Data and metadata hashes are also retained in each JSON record.

Raw development records: results/dev_smoke/*.json. Models and embeddings are
local development artifacts under data_dev/ and are excluded from Git.

Provenance: the upstream files were read from GitHub main at b558db6. The local
baseline is a materialized snapshot (91bc740), not a clone of upstream history;
network access prevented git clone. Run records retain that local commit,
git_dirty=true, and hashes of the exact edited source files. The shared commit
containing this implementation is based on upstream Git history, without the
local snapshot commit. Final GPU runs should use and record that shared commit.

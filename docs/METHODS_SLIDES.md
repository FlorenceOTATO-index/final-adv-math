# Methods content for Tzu-Yang's slides

## 1. Model and held-out mapping

The encoder maps 2,000 scaled gene-expression features through 512 and 128 ReLU
units to a 2-D or 10-D linear bottleneck. The mirrored decoder reconstructs the
same 2,000 features. Its output is linear because scaled expression can be
negative. New cells pass through the trained encoder directly; the model is
not refitted on those cells.

```mermaid
flowchart TD
  X["2,000 scaled genes"] --> E["Encoder: 512, 128, d"]
  E --> Z["Latent coordinates"]
  Z --> D["Decoder: 128, 512, 2,000"]
  D --> R["Reconstruction MSE"]
  Z --> L["Local neighbor loss"]
  Z --> G["Relative distance loss"]
  P["50-PC reference"] --> L
  P --> G
  R --> T["Weighted total loss"]
  L --> T
  G --> T
```

## 2. What the three losses enforce

$$L = L_{rec} + \lambda_{loc} L_{loc} + \lambda_{glob} L_{glob}.$$

- Reconstruction preserves information needed to rebuild each cell's gene profile.
- Local loss attracts a sampled 15-NN neighbor and repels five sampled
  non-neighbors. Neighbors come from the fixed 50-PC table within the same split.
- Global loss matches normalized random-pair distances in the 50 PCs and latent
  coordinates. Each space uses its own mean distance, so absolute scale does
  not determine the loss.

$$L_{glob} = \frac{1}{|P|}\sum_{(i,j)\in P}
\left(\frac{\|z_i-z_j\|}{\bar d_z}
-\frac{\|p_i-p_j\|}{\bar d_p}\right)^2,$$

where p denotes the 50-PC coordinates. The local heavy-tailed similarity is
`q(i,j)=1/(1+||z_i-z_j||²)`. It is inspired by negative-sampled graph losses;
it does not reproduce the full UMAP objective.

## 3. Controlled ablations and model selection

| Version | Reconstruction | Local | Global |
| --- | --- | --- | --- |
| AE | Yes | No | No |
| AE + local | Yes | Yes | No |
| AE + global | Yes | No | Yes |
| SP-AE | Yes | Yes | Yes |

The architecture and optimizer stay fixed across versions. Adam uses a learning
rate of 0.001 and batch size 512, with at most 200 epochs and early-stopping
patience 20. The fixed validation loss selects an epoch within each run. The
team's common validation metrics select weights from {0.1, 1, 10}. The held-out
cells are reserved for final evaluation. Final runs use seeds 0-4 on the same
GPU; the 5K CPU runs check implementation and are not reported as final results.

# Mathematical supplement: what the existing SP-AE objective does

These identities characterize autoencoder.py at 06cf948; they establish neither new theorems nor causal performance claims.

Notation: $x_i$ is a gene vector, $p_i$ its 50-PC reference, $z_i=f(x_i)\in\mathbb R^d$
its latent code, $\Delta=z_i-z_j$, $r=\|\Delta\|$ (a distance; the code works with $r^2$).

## 1. Reconstruction does not determine latent geometry

With $d<2000$ the encoder $f$ is a dimensionality-reduction map. The encoder
ends in a plain `nn.Linear(128, d)` (`Autoencoder._layers`, lines 31-37: ReLU is
appended only when `i < len(dims) - 2`), and the decoder starts with
`nn.Linear(d, 128)` before its first ReLU. For any invertible $A\in\mathbb R^{d\times d}$:

$$W_e' = AW_e,\; b_e' = Ab_e,\qquad W_d' = W_dA^{-1},\; b_d' = b_d .$$

Then $f'=Af$ and $g'(z)=g(A^{-1}z)$, so $g'(f'(x))=g(f(x))$ exactly and the
reconstruction MSE (line 235) is unchanged. The latent geometry is not.

Three points $P_1=(0,0)$, $P_2=(1,0)$, $P_3=(0,2)$, $A=\mathrm{diag}(3,1)$:

| Pair | Before | After $A$ |
|---|---:|---:|
| $P_1P_2$ | 1 | 3 |
| $P_1P_3$ | 2 | 2 |
| $P_2P_3$ | $\sqrt5\approx2.24$ | $\sqrt{13}\approx3.61$ |

The nearest neighbour of $P_1$ flips from $P_2$ to $P_3$. With reconstruction
alone, both layouts have the same reconstruction loss. This concerns the objective; Adam
and the initialization still pick one particular solution.

Both structure objectives are invariant under isometries (rotation, reflection and translation). The global term also permits uniform positive scaling when its mean clamps remain inactive. Anisotropic transformations generally change the objectives, but need not increase them. Here $q_{12}$ changes from $1/2$ to $1/10$ while $q_{13}=1/5$ stays fixed, illustrating a change in individual kernel values. Finite sampled losses do not establish that the geometry is unique up to these transformations.

## 2. Local Student-t loss and its gradients

`local_loss` (lines 100-111), with $q=1/(1+r^2)$ and $\epsilon=10^{-6}$:

$$\ell_+ = -\log q = \log(1+r^2)\quad(\texttt{log1p}),$$
$$\ell_-^\epsilon = \log\!\big(1+1/\max(r^2,\epsilon)\big)\quad(\texttt{softplus}(-\log\max(r^2,\epsilon))).$$

For $r^2\ge\epsilon$, this equals $-\log(1-q)$ with the unclamped $q=1/(1+r^2)$.

Gradients with respect to the anchor $z_i$:

$$\nabla_{z_i}\ell_+ = \frac{2\Delta}{1+r^2},\qquad
\nabla_{z_i}\ell_- = \frac{2\Delta}{1+r^2}-\frac{2\Delta}{r^2}
= -\frac{2\Delta}{r^2(1+r^2)}\quad (r^2>\epsilon).$$

Attraction is bounded: $\|\nabla\ell_+\|=2r/(1+r^2)\le 1$, with the maximum at $r=1$.
Repulsion has magnitude $2/[r(1+r^2)]$, growing like $2/r$ as $r\to0$ (about 2000 at the clamp floor). For $r^2<\epsilon$ (that is,
$r<10^{-3}$) the clamp is active and the negative-term gradient is zero. The
positive term is never clamped. The partner gets the opposite gradient, since
positives and negatives are re-encoded (lines 226-233).

Per batch of $B$ anchors:

$$L_{loc}=\frac1B\sum_{i}\Big[\ell_+(i,j^+_i)+\sum_{k=1}^{5}\ell_-(i,j^-_{ik})\Big].$$

The 5 negatives (`negatives_per_positive=5`) are summed, not averaged. Anchors are then averaged.

## 3. Mean-normalized global MSE

`global_loss` (lines 114-124). For $n$ pairs with latent distances $a_k$ and
50-PC distances $b_k$ (unsquared Euclidean norms):

$$L=\frac1n\sum_k\Big(\frac{a_k}{\bar a}-\frac{b_k}{\bar b}\Big)^2,\qquad
\bar a\leftarrow\max(\bar a,\epsilon),\ \bar b\leftarrow\max(\bar b,\epsilon).$$

**Decomposition.** Assume $\bar a,\bar b>\epsilon$, so the clamp is inactive, and
use population moments (ddof = 0): $\sigma_a^2=\frac1n\sum(a_k-\bar a)^2$,
$\mathrm{CV}_a=\sigma_a/\bar a$, $\rho$ = Pearson correlation of $(a,b)$, which
requires $\sigma_a,\sigma_b>0$. Let $u=a/\bar a$ and $v=b/\bar b$. Both have mean
1, so $u-v$ has mean 0 and

$$L=\mathrm{Var}(u)+\mathrm{Var}(v)-2\mathrm{Cov}(u,v)
=\frac{\sigma_a^2}{\bar a^2}+\frac{\sigma_b^2}{\bar b^2}-\frac{2\,\mathrm{Cov}(a,b)}{\bar a\bar b}$$
$$=(\mathrm{CV}_a-\mathrm{CV}_b)^2+2\,\mathrm{CV}_a\mathrm{CV}_b(1-\rho).$$

The first term asks the latent space to match the reference's relative spread.
The second asks for linear (Pearson) agreement. If one variance is 0, $\rho$ is
undefined, but the covariance form still holds and gives $L=\mathrm{CV}^2$ of
the other variable.

**Sample SD.** With $s^2=\frac{n}{n-1}\sigma^2$ and $\mathrm{CV}^s=s/\bar a$:
$$L=\tfrac{n-1}{n}\big[(\mathrm{CV}^s_a-\mathrm{CV}^s_b)^2+2\mathrm{CV}^s_a\mathrm{CV}^s_b(1-\rho)\big],$$
and $\rho$ is unaffected. The code computes no SD. ddof only affects how we
write the formula, not the loss. 

**Scale invariance.** $L$ is unchanged under $z\mapsto cQz+t$ for orthogonal
$Q$, $c>0$, any $t$, and likewise on the reference side, provided both means stay
above $\epsilon$ before and after scaling. If an original mean is strictly below $\epsilon$, its normalized vector has mean below 1 and scale invariance need not hold. At an original mean exactly equal to $\epsilon$, its normalized mean remains 1. In general,

$$L=\mathrm{Var}(u)+\mathrm{Var}(v)-2\mathrm{Cov}(u,v)+(\bar u-\bar v)^2.$$ $L$ is not invariant to anisotropic $A$.

**Which pairs.** In training (lines 237-240), each of the $B$ anchors in the
current batch gets one uniform non-self partner from the same batch,
`random_pairs`: $(i, (i+U)\bmod B)$ with $U\sim\mathrm{Unif}\{1,\dots,B-1\}$.
So $n=B$: usually 512, with a possibly smaller final batch (194 for the full 49,346-cell training split). A singleton tail is merged into a 513-cell batch. The quantities $\bar a,\bar b$ are
**per-batch** means over those pairs. The means stay in the autograd graph. Validation (line 204) uses one fixed
pairing over the whole validation split.

The per-batch loss is **not generally an unbiased estimate** of the same quantity over
all pairs. It is a ratio statistic built from random batch means, and the
expectation of a ratio is not the ratio of expectations. Pairs within a batch
also share cells. We did not quantify its bias or its dependence on batch size.

**Pearson objective vs Spearman metric.** The objective's $\rho$ is Pearson, a
linear correlation on raw distances within a batch. The reported
`distance_spearman` (`metrics.py`, lines 83-93) is a rank correlation on
random distinct pairs of the evaluation sample. It is invariant to strictly increasing transformations of the distance values. $L=0$ on a set of pairs implies proportional distances on those
pairs and hence Spearman 1 on them (without ties), but lowering $L$ does not guarantee a higher
Spearman score.

## Implementation notes / mismatches with the prompt

- Matches: $q=1/(1+r^2)$ with $r$ a distance; 5 negatives **summed**, then
  averaged over anchors; global term on unsquared distances with per-space mean
  normalization.
- The clamp is $\max(r^2,10^{-6})$ on the **squared** distance (a floor of $r=10^{-3}$),
  and it applies to the negative term only. The global means use a separate
  `clamp_min(1e-6)`.
- Negatives come uniformly **with replacement from the whole training split**,
  not the batch, excluding self and the 15 listed 50-PC neighbours, with
  rejection resampling (`NeighborSampler.sample`, lines 81-91). The positive is
  one uniform pick from the 15-NN table.
- Global pairs are one random within-batch partner per anchor ($n=B$), not all
  pairs. Duplicate or reversed pairs are possible.
- No SD or ddof appears in the code. The ddof = 0 choice is analytic only.
- Gradients flow into positive and negative embeddings as well as anchors.

## 50-word speaker explanation

Reconstruction alone cannot pin down latent geometry: any invertible linear map
can be absorbed by the encoder's last and decoder's first layer, even flipping
nearest neighbours. Our local term attracts neighbours and repels five
negatives. Our global term compares relative spread and Pearson agreement of
distances, independent of overall scale.

## Likely Q&A

**Q1. Doesn't the decoder force a meaningful latent space?**
No. An invertible $A$ leaves reconstruction unchanged and can change distances
(3-point example). Isometries preserve both structure objectives; uniform scaling also preserves the unclamped global objective. These properties do not imply uniqueness of the learned geometry.

**Q2. Why normalize by the mean distance?**
So that overall latent scale does not affect $L$ while mean clamps remain inactive. What remains is a CV-mismatch
plus $1-\rho$ term. It is computed per batch, so it is a stochastic surrogate,
not an unbiased all-pairs estimate.

**Q3. Does this prove why 10-D SP-AE does best?**
No. These identities describe the objective. The weights were selected
separately per method, and evaluation uses Spearman rank correlation, not the
Pearson quantity being optimized.

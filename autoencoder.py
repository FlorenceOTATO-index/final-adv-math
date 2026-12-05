"""Four AE ablations on genes, with structure losses defined in the 50-PC space.

The training entry point reads only training and validation arrays. Cell-type
labels and test arrays are never used to optimize or select a checkpoint.
"""
import copy
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import AEConfig


class Autoencoder(nn.Module):
    """Linear bottleneck and output; ReLU between the hidden dense layers."""

    def __init__(self, input_dim=2000, latent_dim=2, hidden_dims=(512, 128)):
        super().__init__()
        encoder_dims = (input_dim, *hidden_dims, latent_dim)
        decoder_dims = (latent_dim, *reversed(hidden_dims), input_dim)
        self.encoder = self._layers(encoder_dims)
        self.decoder = self._layers(decoder_dims)

    @staticmethod
    def _layers(dims):
        layers = []
        for i, (left, right) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z)


def seed_everything(seed):
    # Required before creating a CUDA context for deterministic matrix products.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class NeighborSampler:
    """One uniform 15-NN positive and five uniform non-neighbor negatives.

    All indices belong to one split. Positives are sampled from the supplied
    table, not from a neighbor graph recomputed during training. Negatives are
    sampled with replacement, excluding both self and every listed neighbor.
    """

    def __init__(self, neighbors, n_cells, n_negatives=5):
        self.neighbors = np.asarray(neighbors, dtype=np.int64)
        if self.neighbors.ndim != 2 or len(self.neighbors) != n_cells:
            raise ValueError("Neighbor table must have one row per cell in this split")
        if self.neighbors.shape[1] < 1 or n_negatives < 1:
            raise ValueError("Need at least one neighbor and one negative")
        if self.neighbors.min() < 0 or self.neighbors.max() >= n_cells:
            raise ValueError("Neighbor indices must be within their own split")
        if np.any(self.neighbors == np.arange(n_cells)[:, None]):
            raise ValueError("Neighbor table must exclude self")
        if n_cells <= self.neighbors.shape[1] + 1:
            raise ValueError("No non-neighbor cells are available for negative sampling")
        self.n_cells = n_cells
        self.n_negatives = n_negatives

    def sample(self, anchors, rng):
        anchors = np.asarray(anchors, dtype=np.int64)
        neighbors = self.neighbors[anchors]
        positive = neighbors[np.arange(len(anchors)), rng.integers(neighbors.shape[1], size=len(anchors))]
        negatives = rng.integers(self.n_cells, size=(len(anchors), self.n_negatives))
        while True:
            invalid = ((negatives == anchors[:, None]) |
                       (negatives[:, :, None] == neighbors[:, None, :]).any(axis=2))
            if not invalid.any():
                return positive, negatives
            negatives[invalid] = rng.integers(self.n_cells, size=int(invalid.sum()))


def random_pairs(n, rng):
    """One non-self random partner per anchor, within the current batch/split."""
    left = np.arange(n, dtype=np.int64)
    return left, (left + rng.integers(1, n, size=n)) % n


def local_loss(anchors, positive, negatives, epsilon=1e-6):
    """Negative-sampled cross entropy for q(i,j) = 1 / (1 + ||zi-zj||^2).

    The negative term is a sum over five negatives per positive, then a mean
    over anchors. This is an unweighted neighbor-graph objective, not UMAP's
    fitted fuzzy membership graph or its fitted a/b distance curve.
    """
    positive_d2 = (anchors - positive).square().sum(dim=-1)
    negative_d2 = (anchors[:, None, :] - negatives).square().sum(dim=-1)
    attraction = torch.log1p(positive_d2)
    repulsion = F.softplus(-torch.log(negative_d2.clamp_min(epsilon))).sum(dim=1)
    return (attraction + repulsion).mean()


def global_loss(reference_left, reference_right, latent_left, latent_right, epsilon=1e-6):
    """MSE of pair distances normalized by their own means (scale-free).

    Reference coordinates are 50 PCs. The latent mean remains in the graph,
    so autograd differentiates the actual normalized-distance objective.
    """
    reference_d = torch.linalg.vector_norm(reference_left - reference_right, dim=-1)
    latent_d = torch.linalg.vector_norm(latent_left - latent_right, dim=-1)
    reference_relative = reference_d / reference_d.mean().clamp_min(epsilon)
    latent_relative = latent_d / latent_d.mean().clamp_min(epsilon)
    return (latent_relative - reference_relative).square().mean()


def _as_index(values, device):
    return torch.as_tensor(values, dtype=torch.long, device=device)


def _validation(model, X, pcs, positive, negatives, pairs, cfg):
    model.eval()
    with torch.no_grad():
        squared_error = 0.0
        embeddings = []
        for start in range(0, len(X), cfg.batch_size):
            batch = X[start:start + cfg.batch_size]
            z, reconstructed = model(batch)
            squared_error += float(F.mse_loss(reconstructed, batch, reduction="sum").item())
            embeddings.append(z)
        z = torch.cat(embeddings)
        rec = squared_error / X.numel()
        loc = float(local_loss(z, z[positive], z[negatives], cfg.epsilon).item()) if positive is not None else 0.0
        glob = 0.0
        if pairs is not None:
            left, right = pairs
            glob = float(global_loss(pcs[left], pcs[right], z[left], z[right], cfg.epsilon).item())
    return {"reconstruction": rec, "local": loc, "global": glob,
            "total": rec + cfg.lambda_local * loc + cfg.lambda_global * glob}


@dataclass
class TrainingResult:
    model: Autoencoder
    history: list
    initial_validation: dict
    best_validation: dict
    best_epoch: int
    epochs_run: int
    fit_time_s: float


def train_autoencoder(data, cfg=AEConfig(), progress=None):
    """Fit one ablation. Fixed validation pairs make early stopping stable."""
    started = time.perf_counter()
    if cfg.latent_dim < 1 or any(h < 1 for h in cfg.hidden_dims):
        raise ValueError("Network dimensions must be positive")
    if cfg.batch_size < 2 or cfg.max_epochs < 1 or cfg.patience < 1 or cfg.learning_rate <= 0:
        raise ValueError("Invalid training settings")
    if min(cfg.lambda_local, cfg.lambda_global) < 0 or cfg.epsilon <= 0:
        raise ValueError("Loss weights must be nonnegative and epsilon positive")
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    Xtr = torch.as_tensor(data["X_train"], dtype=torch.float32, device=device)
    Xva = torch.as_tensor(data["X_val"], dtype=torch.float32, device=device)
    if Xtr.ndim != 2 or Xva.ndim != 2 or Xtr.shape[1] != Xva.shape[1] or min(len(Xtr), len(Xva)) < 2:
        raise ValueError("Train/validation must be 2-D with matching features and >= 2 cells")
    if not torch.isfinite(Xtr).all() or not torch.isfinite(Xva).all():
        raise ValueError("Non-finite input genes")
    model = Autoencoder(Xtr.shape[1], cfg.latent_dim, cfg.hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    order_rng = np.random.default_rng(cfg.seed + 17)
    local_rng = np.random.default_rng(cfg.seed + 1017)
    global_rng = np.random.default_rng(cfg.seed + 2017)
    val_local_rng = np.random.default_rng(cfg.seed + 10017)
    val_global_rng = np.random.default_rng(cfg.seed + 20017)
    train_sampler = None
    val_positive = val_negatives = val_pairs = None
    if cfg.lambda_local:
        train_sampler = NeighborSampler(data["neighbors_train"], len(Xtr), cfg.negatives_per_positive)
        val_sampler = NeighborSampler(data["neighbors_val"], len(Xva), cfg.negatives_per_positive)
        if train_sampler.neighbors.shape[1] != cfg.n_neighbors or val_sampler.neighbors.shape[1] != cfg.n_neighbors:
            raise ValueError("Neighbor tables must match config.n_neighbors")
        positive, negatives = val_sampler.sample(np.arange(len(Xva)), val_local_rng)
        val_positive, val_negatives = _as_index(positive, device), _as_index(negatives, device)
    pcs_tr = pcs_va = None
    if cfg.lambda_global:
        pcs_tr = torch.as_tensor(data["pcs_train"], dtype=torch.float32, device=device)
        pcs_va = torch.as_tensor(data["pcs_val"], dtype=torch.float32, device=device)
        if pcs_tr.shape != (len(Xtr), 50) or pcs_va.shape != (len(Xva), 50):
            raise ValueError("Global loss requires the shared 50-PC reference arrays")
        if not torch.isfinite(pcs_tr).all() or not torch.isfinite(pcs_va).all():
            raise ValueError("Non-finite reference PCs")
        val_pairs = tuple(_as_index(p, device) for p in random_pairs(len(Xva), val_global_rng))
    initial = _validation(model, Xva, pcs_va, val_positive, val_negatives, val_pairs, cfg)
    best = dict(initial)
    best_epoch, stale = 0, 0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    history = [{"epoch": 0, "validation": initial}]
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = order_rng.permutation(len(Xtr))
        batches = [order[start:start + cfg.batch_size]
                   for start in range(0, len(order), cfg.batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            tail = batches.pop()
            batches[-1] = np.concatenate((batches[-1], tail))
        totals = np.zeros(4, dtype=np.float64)
        for anchors in batches:
            anchor_index = _as_index(anchors, device)
            if train_sampler is None:
                z_anchor = model.encoder(Xtr[anchor_index])
                loc = z_anchor.new_zeros(())
            else:
                positive, negatives = train_sampler.sample(anchors, local_rng)
                all_indices = np.concatenate([anchors, positive, negatives.ravel()])
                unique, inverse = np.unique(all_indices, return_inverse=True)
                z_unique = model.encoder(Xtr[_as_index(unique, device)])
                inv = _as_index(inverse, device)
                n = len(anchors)
                z_anchor = z_unique[inv[:n]]
                z_positive = z_unique[inv[n:2*n]]
                z_negatives = z_unique[inv[2*n:]].reshape(n, cfg.negatives_per_positive, cfg.latent_dim)
                loc = local_loss(z_anchor, z_positive, z_negatives, cfg.epsilon)
            rec = F.mse_loss(model.decoder(z_anchor), Xtr[anchor_index])
            glob = z_anchor.new_zeros(())
            if cfg.lambda_global:
                left, right = (_as_index(p, device) for p in random_pairs(len(anchors), global_rng))
                ref = pcs_tr[anchor_index]
                glob = global_loss(ref[left], ref[right], z_anchor[left], z_anchor[right], cfg.epsilon)
            loss = rec + cfg.lambda_local * loc + cfg.lambda_global * glob
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += len(anchors) * np.array([rec.item(), loc.item(), glob.item(), loss.item()])
        train_record = dict(zip(("reconstruction", "local", "global", "total"), (totals / len(Xtr)).tolist()))
        validation = _validation(model, Xva, pcs_va, val_positive, val_negatives, val_pairs, cfg)
        if not np.isfinite(list(validation.values())).all():
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        history.append({"epoch": epoch, "train": train_record, "validation": validation})
        if validation["total"] < best["total"]:
            best, best_epoch, stale = dict(validation), epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if progress is not None:
            progress(epoch, train_record, validation)
        if stale >= cfg.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return TrainingResult(model, history, initial, best, best_epoch, epoch, time.perf_counter() - started)


def encode(model, X, batch_size=512):
    """Direct encoder mapping, in the input row order, without a refit."""
    device = next(model.parameters()).device
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            rows.append(model.encoder(batch).cpu().numpy())
    if not rows:
        return np.empty((0, model.encoder[-1].out_features), dtype=np.float32)
    return np.concatenate(rows).astype(np.float32, copy=False)

"""
One metrics function for every method: evaluate_embedding().

Each metric measures one part of the research question:

| Metric               | Measures                 |
|----------------------|--------------------------|
| knn_preservation     | local structure          |
| trustworthiness      | local structure          |
| distance_spearman    | global structure         |
| triplet_accuracy     | global structure         |
| celltype_accuracy    | biological usefulness    |

All metrics compare `original` (the high-dimensional input every method
received, e.g. the 50 PCs or the 2,000 scaled genes; the team must use the
same one for every method) with `embedding` (the 2-D or 10-D output).

Sampling uses fixed seeds, so every method is scored on the same cells,
pairs and triplets. Team decision: `original` = the 50 PCs (pcs_train / pcs_val /
pcs_test from data.load_set), the same input the baselines receive.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness as sk_trustworthiness
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

EVAL_MAX_CELLS = 10_000      # fixed evaluation sample per split
EVAL_SAMPLE_SEED = 12345     # same evaluation cells for every method
KNN_PRESERVATION_K = 10
TRUSTWORTHINESS_K = 10
N_DISTANCE_PAIRS = 100_000
N_TRIPLETS = 100_000
CELLTYPE_KNN_K = 15


def _check_inputs(original, embedding, labels):
    original = np.asarray(original, dtype=np.float64)
    embedding = np.asarray(embedding, dtype=np.float64)
    if original.ndim != 2 or embedding.ndim != 2:
        raise ValueError("original and embedding must be 2-D arrays (cells x features)")
    if original.shape[0] != embedding.shape[0]:
        raise ValueError(
            f"original has {original.shape[0]} cells but embedding has {embedding.shape[0]}")
    if not (np.isfinite(original).all() and np.isfinite(embedding).all()):
        raise ValueError("original and embedding must be finite (no NaN or inf)")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape[0] != original.shape[0]:
            raise ValueError("labels must have one entry per cell")
    return original, embedding, labels


def eval_sample_indices(n_cells, max_cells=EVAL_MAX_CELLS,
                        seed=EVAL_SAMPLE_SEED):
    """Fixed subsample of row indices, identical for every method."""
    if n_cells <= max_cells:
        return np.arange(n_cells)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_cells, size=max_cells, replace=False))


def knn_preservation(original, embedding, k=KNN_PRESERVATION_K):
    """Mean share of each cell's k nearest neighbours in `original` that are
    also among its k nearest neighbours in `embedding`. 1 = all kept."""
    nn_o = NearestNeighbors(n_neighbors=k + 1).fit(original)
    nn_e = NearestNeighbors(n_neighbors=k + 1).fit(embedding)
    idx_o = nn_o.kneighbors(original, return_distance=False)[:, 1:]  # drop self
    idx_e = nn_e.kneighbors(embedding, return_distance=False)[:, 1:]
    overlap = [len(np.intersect1d(a, b, assume_unique=True)) for a, b in zip(idx_o, idx_e)]
    return float(np.mean(overlap) / k)


def trustworthiness(original, embedding, k=TRUSTWORTHINESS_K):
    """sklearn's trustworthiness: penalises cells that look like neighbours
    in the embedding but were far apart originally. 1 = perfect."""
    return float(sk_trustworthiness(original, embedding, n_neighbors=k))


def _pair_distances(X, i, j):
    return np.linalg.norm(X[i] - X[j], axis=1)


def distance_spearman(original, embedding, n_pairs=N_DISTANCE_PAIRS, seed=0):
    """Spearman rank correlation between original and embedded distances
    on random pairs of distinct cells."""
    n = original.shape[0]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n - 1, size=n_pairs)
    j = j + (j >= i)                      # guarantees j != i
    rho = spearmanr(_pair_distances(original, i, j),
                    _pair_distances(embedding, i, j)).statistic
    return float(rho)


def triplet_accuracy(original, embedding, n_triplets=N_TRIPLETS, seed=0):
    """Wang et al. (2021): for random triplets (i, j, k), the share where the
    farther of j and k from i stays farther in the embedding."""
    n = original.shape[0]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=n_triplets)
    j = rng.integers(0, n, size=n_triplets)
    k = rng.integers(0, n, size=n_triplets)
    ok = (i != j) & (i != k) & (j != k)
    i, j, k = i[ok], j[ok], k[ok]
    d_o = _pair_distances(original, i, j) - _pair_distances(original, i, k)
    d_e = _pair_distances(embedding, i, j) - _pair_distances(embedding, i, k)
    keep = d_o != 0                       # ties in the original carry no order
    return float(np.mean(np.sign(d_o[keep]) == np.sign(d_e[keep])))


def celltype_accuracy(embedding, labels, train_embedding=None, train_labels=None,
                      k=CELLTYPE_KNN_K):
    """k-NN cell-type accuracy.

    With train_embedding/train_labels: fit on training cells, score these cells
    (the held-out setting). Without: leave-one-out k-NN within these cells.
    """
    if train_embedding is not None:
        clf = KNeighborsClassifier(n_neighbors=k).fit(train_embedding, train_labels)
        return float(np.mean(clf.predict(embedding) == labels))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(embedding)
    idx = nn.kneighbors(embedding, return_distance=False)[:, 1:]
    neigh = labels[idx]
    pred = []
    for row in neigh:
        vals, counts = np.unique(row, return_counts=True)
        pred.append(vals[np.argmax(counts)])
    return float(np.mean(np.asarray(pred) == labels))


def evaluate_embedding(original, embedding, labels=None, train_embedding=None,
                       train_labels=None, max_cells=EVAL_MAX_CELLS):
    """Score one embedding. Returns a dict of metrics plus `n_eval_cells`.

    original  : (n, p) input the method received
    embedding : (n, d) the method's output for the same cells, same row order
    labels    : (n,) cell types, optional
    train_embedding, train_labels : training cells' embedding and labels, to
        score held-out cells with a k-NN classifier fitted on training cells
    """
    original, embedding, labels = _check_inputs(original, embedding, labels)
    idx = eval_sample_indices(original.shape[0], max_cells=max_cells)
    X, Z = original[idx], embedding[idx]
    out = {
        "n_eval_cells": int(len(idx)),
        "knn_preservation": knn_preservation(X, Z),
        "trustworthiness": trustworthiness(X, Z),
        "distance_spearman": distance_spearman(X, Z),
        "triplet_accuracy": triplet_accuracy(X, Z),
    }
    if labels is not None:
        tr_z = None if train_embedding is None else np.asarray(train_embedding, dtype=np.float64)
        tr_y = None if train_labels is None else np.asarray(train_labels)
        out["celltype_accuracy"] = celltype_accuracy(Z, labels[idx], tr_z, tr_y)
    return out

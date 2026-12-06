"""
Shared method names and colors for every results figure.

The order of METHOD_LABELS is the order methods appear in plots and tables.
Baselines use muted, clearly different colors; the four autoencoder versions share one
orange hue family, from light (plain AE) to darkest (SP-AE, the full model).
"""

METHOD_LABELS = {
    "pca": "PCA",
    "tsne": "t-SNE",
    "umap": "UMAP",
    "pacmap": "PaCMAP",
    "pumap": "Parametric UMAP",
    "ae": "AE",
    "ae_local": "AE + local",
    "ae_global": "AE + global",
    "spae": "SP-AE",
}

METHOD_COLORS = {
    # baselines: muted, distinct hues
    "pca": "#8C7B6B",        # taupe
    "tsne": "#C47A7A",       # dusty rose
    "umap": "#5E86B5",       # steel blue
    "pacmap": "#6E9E6E",     # sage green
    "pumap": "#9480B5",      # lavender
    # autoencoder versions: one orange family, spae strongest
    "ae": "#F5B97F",
    "ae_local": "#EB8F3F",
    "ae_global": "#D2621F",
    "spae": "#8F3A06",
}

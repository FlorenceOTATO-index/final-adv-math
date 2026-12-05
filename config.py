"""Shared paths and settings. Every script imports these; never type out a path."""
import os
from dataclasses import dataclass

# Location of the shared Google Drive folder.
# Colab: the default path works after drive.mount('/content/drive').
# Mac/Windows: set the environment variable DATA220_DRIVE to your local path of the folder.
DATA_ROOT = os.environ.get("DATA220_DRIVE", "/content/drive/MyDrive/DATA220-zheng68k")
DATA_DIR = os.path.join(DATA_ROOT, "data")
EMB_DIR = os.path.join(DATA_ROOT, "embeddings")
MODEL_DIR = os.path.join(DATA_ROOT, "models")
FIG_DIR = os.path.join(DATA_ROOT, "figures")

SEEDS = [0, 1, 2, 3, 4]

# Shared autoencoder protocol from the team's Work Plan.
AE_WEIGHT_GRID = (0.1, 1.0, 10.0)


@dataclass(frozen=True)
class AEConfig:
    latent_dim: int = 2
    hidden_dims: tuple = (512, 128)
    learning_rate: float = 1e-3
    batch_size: int = 512
    max_epochs: int = 200
    patience: int = 20
    n_neighbors: int = 15
    negatives_per_positive: int = 5
    lambda_local: float = 0.0
    lambda_global: float = 0.0
    seed: int = 0
    device: str = "cpu"
    epsilon: float = 1e-6

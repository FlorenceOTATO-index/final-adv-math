"""Shared paths and settings. Every script imports these; never type out a path."""
import os

# Location of the shared Google Drive folder.
# Colab: the default path works after drive.mount('/content/drive').
# Mac/Windows: set the environment variable DATA220_DRIVE to your local path of the folder.
DATA_ROOT = os.environ.get("DATA220_DRIVE", "/content/drive/MyDrive/DATA220-zheng68k")
DATA_DIR = os.path.join(DATA_ROOT, "data")
EMB_DIR = os.path.join(DATA_ROOT, "embeddings")
MODEL_DIR = os.path.join(DATA_ROOT, "models")
FIG_DIR = os.path.join(DATA_ROOT, "figures")

SEEDS = [0, 1, 2, 3, 4]

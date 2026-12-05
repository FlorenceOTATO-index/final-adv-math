"""
Load the processed Zheng68k files with one call.

    from data import load_set
    d = load_set("dev5k")          # or "sub20k" / "full"
    d["X_train"], d["X_val"], d["X_test"]        # 2,000 scaled HVGs, float32
    d["pcs_train"], d["pcs_val"], d["pcs_test"]  # 50 PCs, float32
    d["y_train"], d["y_val"], d["y_test"]        # integer cell-type labels
    d["neighbors_train"]                         # (n_train, 15) neighbor rows within X_train
    d["neighbors_val"]                           # (n_val, 15) neighbor rows within X_val
    d["class_names"]                             # label index -> cell-type name

Files are read from config.DATA_DIR (the shared Google Drive folder).
"""
import json
import os

import numpy as np

from config import DATA_DIR


def load_set(name="dev5k", data_dir=DATA_DIR):
    if name not in ("full", "dev5k", "sub20k"):
        raise ValueError("name must be 'full', 'dev5k' or 'sub20k'")
    z = np.load(os.path.join(data_dir, f"{name}.npz"), allow_pickle=False)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    split = z["split"]
    out = {"class_names": meta["class_names"], "neighbors_train": z["neighbors_train"], "meta": meta}
    for code, part in ((0, "train"), (1, "val"), (2, "test")):
        m = split == code
        out[f"X_{part}"] = z["X"][m]
        out[f"pcs_{part}"] = z["pcs"][m]
        out[f"y_{part}"] = z["y"][m]
        out[f"cell_ids_{part}"] = z["cell_ids"][m]
    # Neighbor table within the validation cells (same rule as neighbors_train: 15-NN on the
    # 50 PCs, self excluded), so a validation loss with the local term never looks outside val.
    k = out["neighbors_train"].shape[1]
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(out["pcs_val"])
    out["neighbors_val"] = nn.kneighbors(out["pcs_val"], return_distance=False)[:, 1:].astype(np.int32)
    return out


if __name__ == "__main__":
    print("Reading from", DATA_DIR)
    for name in ("dev5k", "sub20k", "full"):
        d = load_set(name)
        print(name, {k: v.shape for k, v in d.items() if hasattr(v, "shape")})

import numpy as np
import pytest

import metrics


def _blobs(n=600, p=20, k=4, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=10, size=(k, p))
    y = rng.integers(0, k, size=n)
    X = centers[y] + rng.normal(size=(n, p))
    return X, y


def test_identity_embedding_is_perfect():
    X, y = _blobs()
    m = metrics.evaluate_embedding(X, X, y)
    assert m["knn_preservation"] == pytest.approx(1.0)
    assert m["trustworthiness"] == pytest.approx(1.0)
    assert m["distance_spearman"] == pytest.approx(1.0)
    assert m["triplet_accuracy"] == pytest.approx(1.0)
    assert m["celltype_accuracy"] > 0.95


def test_scaling_and_rotation_do_not_change_scores():
    X, y = _blobs()
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(X.shape[1],) * 2))
    Z = 3.0 * X @ Q
    m = metrics.evaluate_embedding(X, Z, y)
    for key in ["knn_preservation", "trustworthiness", "distance_spearman", "triplet_accuracy"]:
        assert m[key] == pytest.approx(1.0, abs=1e-9)


def test_random_embedding_scores_near_chance():
    X, y = _blobs()
    Z = np.random.default_rng(2).normal(size=(X.shape[0], 2))
    m = metrics.evaluate_embedding(X, Z, y)
    assert m["knn_preservation"] < 0.1
    assert abs(m["distance_spearman"]) < 0.1
    assert 0.4 < m["triplet_accuracy"] < 0.6
    assert m["celltype_accuracy"] < 0.45      # 4 classes, chance about 0.25


def test_pca_beats_random():
    from sklearn.decomposition import PCA
    X, y = _blobs()
    Zp = PCA(n_components=2, random_state=0).fit_transform(X)
    Zr = np.random.default_rng(3).normal(size=Zp.shape)
    mp = metrics.evaluate_embedding(X, Zp, y)
    mr = metrics.evaluate_embedding(X, Zr, y)
    for key in mp:
        if key != "n_eval_cells":
            assert mp[key] > mr[key]


def test_heldout_celltype_accuracy_uses_training_cells():
    X, y = _blobs(n=800)
    tr, te = np.arange(600), np.arange(600, 800)
    acc = metrics.celltype_accuracy(X[te], y[te], X[tr], y[tr])
    assert acc > 0.95


def test_eval_sample_is_fixed_and_capped():
    a = metrics.eval_sample_indices(50_000, max_cells=1000)
    b = metrics.eval_sample_indices(50_000, max_cells=1000)
    assert len(a) == 1000 and np.array_equal(a, b)
    assert np.array_equal(metrics.eval_sample_indices(500, max_cells=1000), np.arange(500))


def test_bad_inputs_are_rejected():
    X, y = _blobs(n=100)
    with pytest.raises(ValueError):
        metrics.evaluate_embedding(X, X[:50])
    with pytest.raises(ValueError):
        metrics.evaluate_embedding(X, X, y[:10])
    Z = X.copy(); Z[0, 0] = np.nan
    with pytest.raises(ValueError):
        metrics.evaluate_embedding(X, Z)


def test_pipeline_end_to_end_on_fake_drive(tmp_path):
    """Fake data/ and embeddings/ in Haozhe's format -> run_metrics -> results table."""
    import json, subprocess, sys, os
    rng = np.random.default_rng(0)
    n = 300
    split = np.repeat([0, 1, 2], [200, 50, 50])
    y = rng.integers(0, 3, n)
    pcs = (rng.normal(scale=8, size=(3, 50))[y] + rng.normal(size=(n, 50))).astype(np.float32)
    data_dir, emb_dir, res_dir = tmp_path / "data", tmp_path / "emb", tmp_path / "results"
    for p in (data_dir, emb_dir, res_dir):
        p.mkdir()
    np.savez(data_dir / "dev5k.npz", X=rng.normal(size=(n, 20)).astype(np.float32), pcs=pcs,
             y=y, split=split, cell_ids=np.arange(n), neighbors_train=np.zeros((200, 15), np.int32))
    (data_dir / "meta.json").write_text(json.dumps({"class_names": ["a", "b", "c"]}))
    emb = pcs[:, :2]
    np.savez(emb_dir / "pca_d2_s0_dev5k.npz", emb_train=emb[split == 0],
             emb_val=emb[split == 1], emb_test=emb[split == 2])
    (res_dir / "pca_d2_s0_dev5k.json").write_text(json.dumps(
        {"method": "pca", "d": 2, "seed": 0, "embedding_file": "pca_d2_s0_dev5k.npz"}))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    common = ["--data-dir", str(data_dir), "--emb-dir", str(emb_dir), "--results-dir", str(res_dir)]
    subprocess.run([sys.executable, "scripts/run_metrics.py", "--set", "dev5k", *common],
                   cwd=root, check=True, capture_output=True)
    out = json.loads((res_dir / "metrics" / "pca_d2_s0_dev5k.json").read_text())
    assert set(out["metrics"]) == {"train", "val"}          # no test unless asked
    assert out["metrics"]["val"]["celltype_accuracy"] > 0.9
    r = subprocess.run([sys.executable, "scripts/make_results_table.py", "--split", "val",
                        "--results-dir", str(res_dir)], cwd=root, check=True,
                       capture_output=True, text=True)
    assert "pca" in r.stdout


def test_weight_search_runs_are_found_and_not_averaged_together(tmp_path):
    """Melody's grid runs live in results/search/full and differ only by loss weights."""
    import json, subprocess, sys, os
    rng = np.random.default_rng(1)
    n = 300
    split = np.repeat([0, 1, 2], [200, 50, 50])
    y = rng.integers(0, 3, n)
    pcs = (rng.normal(scale=8, size=(3, 50))[y] + rng.normal(size=(n, 50))).astype(np.float32)
    data_dir, emb_dir, res_dir = tmp_path / "data", tmp_path / "emb", tmp_path / "results"
    (emb_dir / "search" / "full").mkdir(parents=True)
    (res_dir / "search" / "full").mkdir(parents=True)
    data_dir.mkdir()
    np.savez(data_dir / "full.npz", X=np.zeros((n, 5), np.float32), pcs=pcs, y=y, split=split,
             cell_ids=np.arange(n), neighbors_train=np.zeros((200, 15), np.int32))
    for ll, good in ((0.1, True), (10.0, False)):
        name = f"spae_d2_s0_ll{ll:g}_lg1".replace(".", "p")
        emb = pcs[:, :2] if good else rng.normal(size=(n, 2))
        np.savez(emb_dir / "search" / "full" / f"{name}.npz",
                 emb_train=emb[split == 0], emb_val=emb[split == 1])      # no emb_test in the grid
        (res_dir / "search" / "full" / f"{name}.json").write_text(json.dumps(
            {"method": "spae", "d": 2, "seed": 0, "test_exported": False,
             "embedding_file": f"search/full/{name}.npz",
             "config": {"lambda_local": ll, "lambda_global": 1.0}}))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    common = ["--data-dir", str(data_dir), "--emb-dir", str(emb_dir), "--results-dir", str(res_dir)]
    subprocess.run([sys.executable, "scripts/run_metrics.py", "--set", "full", "--subdir", "search/full",
                    *common], cwd=root, check=True, capture_output=True)
    assert len(list((res_dir / "metrics" / "search" / "full").glob("*.json"))) == 2
    r = subprocess.run([sys.executable, "scripts/make_results_table.py", "--split", "val",
                        "--subdir", "search/full", "--results-dir", str(res_dir)],
                       cwd=root, check=True, capture_output=True, text=True)
    import pandas as pd
    table = pd.read_csv(res_dir / "summary_val_search_full.csv")
    assert len(table) == 2                                    # one row per weight setting
    assert set(table["lambda_local"]) == {0.1, 10.0}


def test_adding_test_split_keeps_earlier_scores(tmp_path):
    """--include-test on an already-scored run adds 'test' and leaves train/val byte-identical."""
    import json, subprocess, sys, os
    rng = np.random.default_rng(2)
    n = 300
    split = np.repeat([0, 1, 2], [200, 50, 50])
    y = rng.integers(0, 3, n)
    pcs = (rng.normal(scale=8, size=(3, 50))[y] + rng.normal(size=(n, 50))).astype(np.float32)
    data_dir, emb_dir, res_dir = tmp_path / "data", tmp_path / "emb", tmp_path / "results"
    for p in (data_dir, emb_dir, res_dir):
        p.mkdir()
    np.savez(data_dir / "full.npz", X=np.zeros((n, 5), np.float32), pcs=pcs, y=y, split=split,
             cell_ids=np.arange(n), neighbors_train=np.zeros((200, 15), np.int32))
    emb = pcs[:, :2]
    np.savez(emb_dir / "pca_d2_s0.npz", emb_train=emb[split == 0], emb_val=emb[split == 1],
             emb_test=emb[split == 2])
    (res_dir / "pca_d2_s0.json").write_text(json.dumps({"method": "pca", "d": 2, "seed": 0}))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    common = ["scripts/run_metrics.py", "--set", "full", "--data-dir", str(data_dir),
              "--emb-dir", str(emb_dir), "--results-dir", str(res_dir)]
    subprocess.run([sys.executable, *common], cwd=root, check=True, capture_output=True)
    out = res_dir / "metrics" / "pca_d2_s0.json"
    before = json.loads(out.read_text())["metrics"]
    subprocess.run([sys.executable, *common, "--include-test"], cwd=root, check=True, capture_output=True)
    after = json.loads(out.read_text())["metrics"]
    assert set(after) == {"train", "val", "test"}
    assert after["train"] == before["train"] and after["val"] == before["val"]

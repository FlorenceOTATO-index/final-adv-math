"""Checks for the scientific protocol and the two added loss terms."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from autoencoder import (Autoencoder, NeighborSampler, encode, global_loss,
                         local_loss, seed_everything, train_autoencoder)
from config import AEConfig
from scripts.run_autoencoder import main, trial_weights


class AutoencoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_negative_sampling_excludes_self_and_all_neighbors(self):
        n, k = 53, 15
        table = (np.arange(n)[:, None] + np.arange(1, k + 1)) % n
        sampler = NeighborSampler(table, n, 5)
        anchors = np.tile(np.arange(n), 20)
        positive, negatives = sampler.sample(anchors, np.random.default_rng(1))
        self.assertTrue((positive[:, None] == table[anchors]).any(axis=1).all())
        self.assertFalse((negatives == anchors[:, None]).any())
        self.assertFalse((negatives[:, :, None] == table[anchors, None, :]).any())
        with self.assertRaises(ValueError):
            NeighborSampler(np.full((n, k), n), n)

    def test_local_loss_pulls_positives_and_pushes_negatives(self):
        anchor = torch.tensor([[0., 0.]])
        positive = torch.tensor([[1., 0.]], requires_grad=True)
        negatives = torch.tensor([[[0.1, 0.], [0.2, 0.]]], requires_grad=True)
        loss = local_loss(anchor, positive, negatives)
        loss.backward()
        self.assertGreater(positive.grad[0, 0].item(), 0.)
        self.assertTrue((negatives.grad[..., 0] < 0).all())
        self.assertTrue(torch.isfinite(loss))

    def test_global_loss_is_scale_free_and_differentiable(self):
        rng = np.random.default_rng(2)
        ref = torch.tensor(rng.normal(size=(10, 50)), dtype=torch.double)
        z = torch.tensor(rng.normal(size=(10, 2)), dtype=torch.double, requires_grad=True)
        first, second = np.arange(9), np.arange(1, 10)
        loss = global_loss(ref[first], ref[second], z[first], z[second])
        scaled = global_loss(7 * ref[first], 7 * ref[second], 3 * z[first], 3 * z[second])
        torch.testing.assert_close(loss, scaled)
        self.assertTrue(torch.autograd.gradcheck(
            lambda latent: global_loss(ref[first], ref[second], latent[first], latent[second]), (z,)))

    def test_all_versions_ignore_test_arrays_and_labels(self):
        class SplitGuard(dict):
            def __getitem__(self, key):
                if "test" in key or key.startswith("y_"):
                    raise AssertionError("Training accessed labels or held-out data")
                return super().__getitem__(key)

        rng = np.random.default_rng(3)
        data = SplitGuard()
        for split, n in (("train", 40), ("val", 20)):
            data["X_" + split] = rng.normal(size=(n, 32)).astype(np.float32)
            data["pcs_" + split] = rng.normal(size=(n, 50)).astype(np.float32)
            data["neighbors_" + split] = (np.arange(n)[:, None] + np.arange(1, 4)) % n
        for local, glob in ((0., 0.), (1., 0.), (0., 1.), (1., 1.)):
            cfg = replace(AEConfig(), hidden_dims=(16, 8), batch_size=16,
                          n_neighbors=3, max_epochs=2, lambda_local=local, lambda_global=glob)
            result = train_autoencoder(data, cfg)
            self.assertLessEqual(result.best_validation["total"], result.initial_validation["total"])
            self.assertEqual(encode(result.model, data["X_val"]).shape, (20, 2))
            self.assertTrue(np.isfinite([x["validation"]["total"] for x in result.history]).all())

    def test_early_stop_restores_best_including_initial_checkpoint(self):
        cfg = replace(AEConfig(), hidden_dims=(16, 8), learning_rate=0.1,
                      batch_size=20, max_epochs=5, patience=1)
        seed_everything(cfg.seed)
        initial_model = Autoencoder(8, cfg.latent_dim, cfg.hidden_dims)
        data = {"X_train": np.full((20, 8), 5., dtype=np.float32),
                "X_val": np.full((12, 8), -5., dtype=np.float32)}
        result = train_autoencoder(data, cfg)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(result.epochs_run, 1)
        for actual, expected in zip(result.model.parameters(), initial_model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_same_seed_repeats_on_cpu(self):
        rng = np.random.default_rng(4)
        data = {"X_train": rng.normal(size=(35, 12)).astype(np.float32),
                "X_val": rng.normal(size=(12, 12)).astype(np.float32)}
        cfg = replace(AEConfig(), hidden_dims=(16, 8), max_epochs=2, batch_size=8)
        first = train_autoencoder(data, cfg)
        second = train_autoencoder(data, cfg)
        np.testing.assert_array_equal(encode(first.model, data["X_val"]), encode(second.model, data["X_val"]))

    def test_grid_preserves_all_trials_and_blocks_test_export(self):
        self.assertEqual(len(list(trial_weights("spae", True, 1., 1.))), 9)
        self.assertEqual(len(list(trial_weights("ae_local", True, 1., 1.))), 3)
        with self.assertRaises(SystemExit):
            main(["--grid", "--export-test"])


if __name__ == "__main__":
    unittest.main()

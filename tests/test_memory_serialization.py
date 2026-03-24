import os
import tempfile
import unittest

import numpy as np

from Baseline_Reasoning.memory import build_memory_bank, combine_support_weights
from Baseline_Reasoning.serialization import load_memory_bundle, save_memory


def _unit_vectors(rows):
    X = np.asarray(rows, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


class MemorySerializationTests(unittest.TestCase):
    def test_save_and_load_v2_bundle(self):
        memory = {
            "alpha": _unit_vectors([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]]),
            "beta": _unit_vectors([[0.0, 1.0], [0.1, 0.9], [0.2, 0.8]]),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "memory_v2.npz")
            save_memory(memory, path)
            bundle = load_memory_bundle(path)

        self.assertEqual(bundle["version"], 2)
        self.assertEqual(sorted(bundle["classes"].keys()), ["alpha", "beta"])
        self.assertEqual(bundle["classes"]["alpha"]["raw_embeddings"].shape, (3, 2))

    def test_legacy_v1_upgrades_in_memory(self):
        X0 = _unit_vectors([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]])
        X1 = _unit_vectors([[0.0, 1.0], [0.1, 0.9], [0.2, 0.8]])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "memory_v1.npz")
            np.savez_compressed(
                path,
                __version__=np.array(1, dtype=np.int32),
                __dim__=np.array(2, dtype=np.int32),
                __class_names__=np.array(["alpha", "beta"], dtype=str),
                cls_0=X0,
                cls_1=X1,
            )
            bundle = load_memory_bundle(path)

        self.assertEqual(bundle["version"], 2)
        self.assertEqual(bundle["metadata"]["upgraded_from"], 1)
        self.assertEqual(bundle["classes"]["beta"]["raw_embeddings"].shape, (3, 2))

    def test_support_weights_are_normalized(self):
        embeddings = _unit_vectors([[1.0, 0.0], [0.95, 0.05], [0.2, 0.98]])
        qualities = np.asarray([0.9, 0.8, 0.2], dtype=np.float32)
        weights = combine_support_weights(embeddings, qualities, temperature=0.2)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=5)
        self.assertGreater(float(weights[0]), float(weights[2]))

    def test_multimodal_bank_is_deterministic(self):
        cluster_a = _unit_vectors([[1.0, 0.0], [0.98, 0.02], [0.96, 0.04]])
        cluster_b = _unit_vectors([[0.0, 1.0], [0.02, 0.98], [0.04, 0.96]])
        memory = {
            "alpha": {
                "raw_embeddings": np.vstack([cluster_a, cluster_b]).astype(np.float32),
                "weights": np.ones(6, dtype=np.float32),
                "qualities": np.ones(6, dtype=np.float32),
                "crop_refs": [""] * 6,
                "mode_assignments": np.zeros(6, dtype=np.int32),
                "metadata": {},
            }
        }
        bundle = {
            "version": 2,
            "dim": 2,
            "embedder_fingerprint": "test",
            "calibration": {},
            "metadata": {},
            "classes": memory,
        }
        config = {
            "memory": {
                "max_prototypes_per_class": 2,
                "cluster_min_supports": 6,
                "min_supports_per_mode": 3,
                "clustering_seed": 0,
            }
        }

        bank_a = build_memory_bank(bundle, config=config)
        bank_b = build_memory_bank(bundle, config=config)
        self.assertEqual(bank_a["mode_prototypes"].shape[0], 2)
        np.testing.assert_allclose(bank_a["mode_prototypes"], bank_b["mode_prototypes"])


if __name__ == "__main__":
    unittest.main()


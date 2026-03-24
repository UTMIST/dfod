import os
import tempfile
import unittest

import numpy as np

from Baseline_Reasoning.Main_reasoning import run_reasoning
from Baseline_Reasoning.rejection import apply_unknown_rejection
from Baseline_Reasoning.serialization import save_memory
from Baseline_Reasoning.similarity import (
    cosine_score_matrix,
    euclidean_score_matrix,
    manhattan_score_matrix,
)


def _unit_vectors(rows):
    X = np.asarray(rows, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


class SimilarityAndRejectionTests(unittest.TestCase):
    def test_unified_scores_preserve_match_ordering(self):
        embeddings = _unit_vectors([[1.0, 0.0], [0.0, 1.0]])
        prototypes = _unit_vectors([[1.0, 0.0], [0.0, 1.0]])

        cosine = cosine_score_matrix(embeddings, prototypes)
        euclidean = euclidean_score_matrix(embeddings, prototypes)
        manhattan = manhattan_score_matrix(embeddings, prototypes)

        self.assertGreater(float(cosine[0, 0]), float(cosine[0, 1]))
        self.assertGreater(float(euclidean[0, 0]), float(euclidean[0, 1]))
        self.assertGreater(float(manhattan[0, 0]), float(manhattan[0, 1]))

    def test_empty_memory_rejects_all_queries(self):
        scores = np.zeros((2, 0), dtype=np.float32)
        out = apply_unknown_rejection(scores, [], {})
        self.assertEqual(len(out), 2)
        self.assertTrue(all(item["unknown"] for item in out))

    def test_old_tau_margin_config_aliases_still_work(self):
        memory = {"alpha": _unit_vectors([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]])}
        query = _unit_vectors([[1.0, 0.0]])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "memory.npz")
            save_memory(memory, path)
            out = run_reasoning(
                embeddings=query,
                memory_path=path,
                config={"tau": -1e9, "margin": 0.0},
            )

        self.assertEqual(out[0]["label"], "alpha")
        self.assertFalse(out[0]["unknown"])


if __name__ == "__main__":
    unittest.main()


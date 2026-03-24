import unittest

import numpy as np

from Baseline_Reasoning.prototype_update import (
    apply_memory_updates,
    compute_dynamic_update_thresholds,
    select_pseudo_updates,
)


class PrototypeUpdateTests(unittest.TestCase):
    def test_dynamic_thresholds_use_negative_score_space(self):
        decisions = [
            {
                "unknown": False,
                "similarity": -120.0,
                "margin": 10.0,
                "applied_score_threshold": -150.0,
                "applied_margin_threshold": 1.0,
            },
            {
                "unknown": False,
                "similarity": -140.0,
                "margin": 2.0,
                "applied_score_threshold": -150.0,
                "applied_margin_threshold": 1.0,
            },
        ]
        score_threshold, margin_threshold = compute_dynamic_update_thresholds(
            decisions,
            {
                "updates": {
                    "score_threshold_min": -200.0,
                    "margin_threshold_min": 0.5,
                    "update_percentile": 90,
                    "margin_percentile": 75,
                    "dynamic_threshold_min_decisions": 1,
                }
            },
        )
        self.assertLess(score_threshold, 0.0)
        self.assertGreater(margin_threshold, 1.0)

    def test_select_pseudo_updates_uses_quality_and_objectness(self):
        detections = [
            {
                "box": [0, 0, 10, 10],
                "conf": 0.95,
                "objectness": 0.90,
                "crop_quality": 0.85,
                "source_image_path": "image_a.jpg",
            },
            {
                "box": [10, 10, 20, 20],
                "conf": 0.95,
                "objectness": 0.05,
                "crop_quality": 0.10,
                "source_image_path": "image_a.jpg",
            },
        ]
        embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        decisions = [
            {
                "label": "alpha",
                "unknown": False,
                "similarity": -10.0,
                "margin": 5.0,
                "applied_score_threshold": -100.0,
                "applied_margin_threshold": 1.0,
            },
            {
                "label": "beta",
                "unknown": False,
                "similarity": -11.0,
                "margin": 5.0,
                "applied_score_threshold": -100.0,
                "applied_margin_threshold": 1.0,
            },
        ]

        accepted = select_pseudo_updates(
            detections=detections,
            embeddings=embeddings,
            decisions=decisions,
            config={
                "updates": {
                    "score_threshold_min": -100.0,
                    "margin_threshold_min": 1.0,
                    "det_conf_threshold": 0.7,
                    "objectness_threshold": 0.2,
                    "quality_threshold": 0.2,
                    "max_updates_per_image": 3,
                }
            },
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["label"], "alpha")

    def test_apply_memory_updates_preserves_bundle_shape(self):
        memory = {
            "version": 2,
            "dim": 2,
            "embedder_fingerprint": "test",
            "calibration": {},
            "metadata": {},
            "classes": {
                "alpha": {
                    "raw_embeddings": np.asarray([[1.0, 0.0]], dtype=np.float32),
                    "weights": np.asarray([1.0], dtype=np.float32),
                    "qualities": np.asarray([1.0], dtype=np.float32),
                    "crop_refs": [""],
                    "mode_assignments": np.asarray([0], dtype=np.int32),
                    "metadata": {},
                }
            },
        }
        accepted = [{
            "label": "alpha",
            "embedding": np.asarray([0.9, 0.1], dtype=np.float32),
            "crop_quality": 0.8,
            "crop_ref": "",
        }]

        updated = apply_memory_updates(memory, accepted, {"updates": {"max_memory_per_class": 5}})
        self.assertEqual(updated["classes"]["alpha"]["raw_embeddings"].shape[0], 2)
        self.assertEqual(updated["classes"]["alpha"]["weights"].shape[0], 2)


if __name__ == "__main__":
    unittest.main()

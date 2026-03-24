import unittest

from Baseline_Reasoning.calibration import (
    build_openworld_calibration_artifact,
    resolve_update_thresholds,
)


class CalibrationTests(unittest.TestCase):
    def test_openworld_calibration_prefers_stricter_rejection(self):
        records = [
            {
                "eval_split": "known",
                "expected_label": "alpha",
                "top_pred_label": "alpha",
                "top_pred_score": -0.80,
                "top_pred_margin": 2.10,
            },
            {
                "eval_split": "known",
                "expected_label": "beta",
                "top_pred_label": "beta",
                "top_pred_score": -0.95,
                "top_pred_margin": 1.90,
            },
            {
                "eval_split": "known",
                "expected_label": "gamma",
                "top_pred_label": "gamma",
                "top_pred_score": -1.05,
                "top_pred_margin": 1.70,
            },
            {
                "eval_split": "unknown",
                "expected_label": "unknown",
                "top_pred_label": "alpha",
                "top_pred_score": -1.15,
                "top_pred_margin": 1.55,
            },
            {
                "eval_split": "unknown",
                "expected_label": "unknown",
                "top_pred_label": "beta",
                "top_pred_score": -1.18,
                "top_pred_margin": 1.60,
            },
        ]
        artifact = build_openworld_calibration_artifact(
            records=records,
            config={"calibration": {"rejection_known_floor": 2 / 3, "update_precision_floor": 0.95}},
        )
        self.assertGreaterEqual(artifact["score_threshold"], -1.05)
        self.assertGreaterEqual(artifact["margin_threshold"], 1.70)
        self.assertGreaterEqual(artifact["unknown_rejection_rate"], 1.0)

    def test_update_threshold_resolution_uses_calibration(self):
        score_threshold, margin_threshold = resolve_update_thresholds(
            config={"updates": {"score_threshold_min": -2.0, "margin_threshold_min": 0.5}},
            calibration={"update_score_threshold": -1.1, "update_margin_threshold": 1.8},
        )
        self.assertEqual(score_threshold, -1.1)
        self.assertEqual(margin_threshold, 1.8)


if __name__ == "__main__":
    unittest.main()

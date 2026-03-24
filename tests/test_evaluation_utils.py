import unittest

from evaluation_utils import build_stream_manifest, summarize_evaluation_records


class TestEvaluationUtils(unittest.TestCase):
    def test_build_stream_manifest_orders_by_round_then_split(self):
        items = [
            {"eval_split": "unknown", "source_label": "zebra", "round_index": 1},
            {"eval_split": "known", "expected_label": "dog", "round_index": 0},
            {"eval_split": "known", "expected_label": "cat", "round_index": 0},
            {"eval_split": "unknown", "source_label": "bench", "round_index": 0},
            {"eval_split": "known", "expected_label": "dog", "round_index": 1},
        ]
        ordered = build_stream_manifest(items)
        self.assertEqual(
            [row.get("expected_label", row.get("source_label")) for row in ordered],
            ["cat", "dog", "bench", "dog", "zebra"],
        )
        self.assertEqual([row["stream_index"] for row in ordered], [0, 1, 2, 3, 4])

    def test_summarize_evaluation_records(self):
        records = [
            {
                "eval_split": "known",
                "round_index": 0,
                "known_correct_top1": True,
                "known_correct_any": True,
                "num_detections": 1,
                "accepted_updates_count": 1,
                "memory_support_total_before": 10,
                "memory_support_total_after": 11,
                "memory_class_counts_before": {"cat": 5, "dog": 5},
                "memory_class_counts_after": {"cat": 6, "dog": 5},
            },
            {
                "eval_split": "known",
                "round_index": 1,
                "known_correct_top1": False,
                "known_correct_any": False,
                "num_detections": 0,
                "accepted_updates_count": 0,
                "memory_support_total_before": 11,
                "memory_support_total_after": 11,
                "memory_class_counts_before": {"cat": 6, "dog": 5},
                "memory_class_counts_after": {"cat": 6, "dog": 5},
            },
            {
                "eval_split": "unknown",
                "round_index": 0,
                "unknown_rejected": True,
                "unknown_false_accept": False,
                "num_detections": 1,
                "accepted_updates_count": 0,
                "memory_support_total_before": 11,
                "memory_support_total_after": 11,
                "memory_class_counts_before": {"cat": 6, "dog": 5},
                "memory_class_counts_after": {"cat": 6, "dog": 5},
            },
        ]
        summary = summarize_evaluation_records(records)
        self.assertEqual(summary["total_images"], 3)
        self.assertAlmostEqual(summary["known_top1_accuracy"], 0.5)
        self.assertAlmostEqual(summary["known_any_match_accuracy"], 0.5)
        self.assertAlmostEqual(summary["unknown_rejection_rate"], 1.0)
        self.assertAlmostEqual(summary["no_detection_rate"], 1 / 3)
        self.assertEqual(summary["accepted_updates_total"], 1)
        self.assertEqual(summary["support_growth_total"], 1)
        self.assertEqual(summary["support_growth_by_class"]["cat"], 1)


if __name__ == "__main__":
    unittest.main()

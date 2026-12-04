from __future__ import annotations

import importlib
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
evaluate = importlib.import_module("new_train.evaluate")


class EvaluateTest(unittest.TestCase):
    def test_rsna_includes_negative_images_with_zero_score(self) -> None:
        self.assertEqual(evaluate.image_score([], [], 0.5), 0.0)
        self.assertEqual(evaluate.image_score([[0, 0, 2, 2, 0.8]], [], 0.5), 0.0)
        score, _ = evaluate.rsna_score(
            {1: [[0, 0, 2, 2, 0.8]], 2: []},
            {1: [[0, 0, 2, 2]], 2: []},
        )
        self.assertAlmostEqual(score, 0.5)

    def test_confidence_threshold_is_separate_from_competition_score(self) -> None:
        predictions = {1: [[0, 0, 2, 2, 0.8]], 2: []}
        ground_truth = {1: [[0, 0, 2, 2]], 2: []}
        official_score, _ = evaluate.rsna_score(predictions, ground_truth)
        thresholded_score, _ = evaluate.thresholded_rsna_score(
            predictions, ground_truth, 0.9
        )
        self.assertAlmostEqual(official_score, 0.5)
        self.assertEqual(thresholded_score, 0.0)

    def test_operating_point_reports_false_positives_on_negative_images(self) -> None:
        predictions = {
            1: [[0, 0, 2, 2, 0.9]],
            2: [[1, 1, 3, 3, 0.8]],
            3: [],
        }
        ground_truth = {1: [[0, 0, 2, 2]], 2: [], 3: []}
        result = evaluate.detection_summary(predictions, ground_truth, 0.5)
        self.assertEqual(result["negative_images_with_fp"], 1)
        self.assertAlmostEqual(result["negative_false_positive_rate"], 0.5)
        self.assertAlmostEqual(result["fp_per_negative_image"], 0.5)

    def test_coco_ap_uses_100_detections_and_mar_uses_500(self) -> None:
        requested_max_dets: list[int] = []

        class FakeCOCO:
            def __init__(self) -> None:
                self.dataset = {}

            def createIndex(self) -> None:
                pass

            def loadRes(self, detections):
                return object()

        class FakeCOCOeval:
            def __init__(self, ground, results, kind) -> None:
                self.params = type("Params", (), {})()
                self.params.iouThrs = np.arange(0.50, 0.96, 0.05)
                self.eval = {}

            def evaluate(self) -> None:
                requested_max_dets.append(self.params.maxDets[-1])

            def accumulate(self) -> None:
                n_iou = len(self.params.iouThrs)
                ap = 0.2 if self.params.maxDets[-1] == 100 else 0.8
                ar = 0.3 if self.params.maxDets[-1] == 100 else 0.6
                self.eval = {
                    "precision": np.full((n_iou, 101, 1, 1, 3), ap),
                    "recall": np.full((n_iou, 1, 1, 3), ar),
                }

        fake_module = type(
            "FakeFasterCocoEval", (), {"COCO": FakeCOCO, "COCOeval": FakeCOCOeval}
        )
        with patch.dict(sys.modules, {"faster_coco_eval": fake_module}):
            result = evaluate.coco_metrics(
                {"images": [{"id": 1}], "annotations": [], "categories": [{"id": 1}]},
                {1: [[0, 0, 2, 2, 0.9]]},
            )

        self.assertEqual(requested_max_dets, [100, 500])
        self.assertAlmostEqual(result["map_50_95"], 0.2)
        self.assertAlmostEqual(result["mar_500"], 0.6)


if __name__ == "__main__":
    unittest.main()

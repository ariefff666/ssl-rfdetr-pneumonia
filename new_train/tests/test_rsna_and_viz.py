"""Unit tests for official RSNA metrics, backbone key mapping, and comparison/stat helpers."""

from __future__ import annotations

import unittest

from new_train.backbones import normalize_rfdetr_backbone_key
from new_train.evaluate import extract_foreground_predictions
from new_train.rsna_metrics import (
    compute_iou,
    evaluate_rsna_at_threshold,
    resolve_eval_state_dict,
    score_image_rsna,
    sweep_rsna_thresholds,
)
from new_train.visualize import (
    compute_bootstrap_ci,
    compute_mcnemar,
    format_comparison_markdown,
    save_comparison_tables,
)


class RSNAMetricsTests(unittest.TestCase):
    def test_iou_exact_and_disjoint(self) -> None:
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        # Overlap 5x10=50, union = 100+100-50 = 150 -> 1/3
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1.0 / 3.0)

    def test_official_rsna_empty_gt_rules(self) -> None:
        # Empty GT + 0 predictions -> excluded from official mean (None), tn1_score = 1.0
        tn = score_image_rsna(pred_boxes=[], gt_boxes=[])
        self.assertIsNone(tn["official_score"])
        self.assertEqual(tn["tn1_score"], 1.0)
        self.assertTrue(tn["detected_correctly"])

        # Empty GT + >= 1 prediction -> 0.0 and INCLUDED in official mean!
        fp = score_image_rsna(pred_boxes=[[10, 10, 50, 50, 0.9]], gt_boxes=[])
        self.assertEqual(fp["official_score"], 0.0)
        self.assertEqual(fp["tn1_score"], 0.0)
        self.assertFalse(fp["detected_correctly"])

    def test_predicting_nothing_scores_zero_not_inflated(self) -> None:
        # 1 positive image + 4 negative images, 0 predictions everywhere
        image_ids = [1, 2, 3, 4, 5]
        gt = {1: [[100, 100, 200, 200]], 2: [], 3: [], 4: [], 5: []}
        preds = {i: [] for i in image_ids}

        res = evaluate_rsna_at_threshold(image_ids, gt, preds, conf_threshold=0.5)["summary"]
        # Official RSNA: only image 1 is scored (0.0) -> 0.0 (not 0.80!)
        self.assertAlmostEqual(res["rsna_score_official"], 0.0)
        self.assertEqual(res["num_scored_images_official"], 1)
        # Legacy TN=1 metric would have scored 4/5 = 0.80
        self.assertAlmostEqual(res["rsna_score_all_tn1"], 0.80)

    def test_confidence_order_and_multi_iou_averaging(self) -> None:
        # GT box [0,0,100,100], pred box [0,0,100,60] -> IoU = 6000/10000 = 0.60
        # Hits thresholds strictly below 0.60: 0.40, 0.45, 0.50, 0.55 -> 4/8 = 0.50
        res = score_image_rsna(
            pred_boxes=[[0, 0, 100, 60, 0.9]],
            gt_boxes=[[0, 0, 100, 100]],
        )
        self.assertAlmostEqual(res["official_score"], 4.0 / 8.0)

        # Two predictions competing for 1 GT: high-conf bad box vs lower-conf exact box
        # High-conf box has IoU 0.50 (hits 0.40, 0.45 -> matches GT and leaves low-conf exact box as FP)
        # At thresholds 0.50..0.75, high-conf box is FP and low-conf exact box matches GT -> TP=1, FP=1, FN=0 -> 0.5
        res_order = score_image_rsna(
            pred_boxes=[
                [0, 0, 100, 50, 0.95],   # IoU 0.50
                [0, 0, 100, 100, 0.60],  # IoU 1.00
            ],
            gt_boxes=[[0, 0, 100, 100]],
        )
        # At every threshold, 1 TP + 1 FP + 0 FN => 1/2 = 0.50
        self.assertAlmostEqual(res_order["official_score"], 0.50)

    def test_threshold_sweep_filters_negative_fp(self) -> None:
        image_ids = [1, 2, 3]
        gt = {1: [[10, 10, 110, 110]], 2: [], 3: []}
        preds = {
            1: [[10, 10, 110, 110, 0.85]],
            2: [[10, 10, 50, 50, 0.20]],  # Low-confidence FP on negative image
            3: [],
        }
        sweep = sweep_rsna_thresholds(image_ids, gt, preds, conf_thresholds=[0.10, 0.50, 0.90])
        # At conf=0.10: img1=1.0, img2=0.0 (FP included) -> 0.50
        # At conf=0.50: img1=1.0, img2 excluded (TN) -> 1.00
        # At conf=0.90: img1=0.0 -> 0.00
        self.assertAlmostEqual(sweep["best_official"]["conf_threshold"], 0.50)
        self.assertAlmostEqual(sweep["best_official"]["rsna_score_official"], 1.0)
        self.assertAlmostEqual(sweep["best_official"]["neg_fp_rate"], 0.0)


class BackboneAndVisualizeTests(unittest.TestCase):
    def test_backbone_key_normalization(self) -> None:
        self.assertEqual(
            normalize_rfdetr_backbone_key("0.encoder.encoder.embeddings.patch_embeddings.projection.weight"),
            "patch_embed.proj.weight",
        )
        self.assertEqual(
            normalize_rfdetr_backbone_key("0.encoder.encoder.embeddings.position_embeddings"),
            "pos_embed",
        )
        self.assertEqual(
            normalize_rfdetr_backbone_key("0.encoder.encoder.encoder.layer.3.attention.attention.query.weight"),
            "blocks.3.attn.q.weight",
        )
        self.assertEqual(
            normalize_rfdetr_backbone_key("0.encoder.encoder.encoder.layer.3.layernorm_before.weight"),
            "blocks.3.norm1.weight",
        )
        self.assertEqual(
            normalize_rfdetr_backbone_key("0.encoder.encoder.encoder.layer.3.layer_scale1.lambda1"),
            "blocks.3.ls1.gamma",
        )

    def test_markdown_comparison_handles_partial_modes_without_zero_fill(self) -> None:
        modes = [
            {
                "key": "baseline",
                "short": "Baseline",
                "metrics": {"rsna_score_official": 0.25, "coco_map_50_95": 0.18},
            },
            {
                "key": "ssl",
                "short": "SSL (CXR)",
                "metrics": {"rsna_score_official": 0.30, "coco_map_50_95": 0.22},
            },
        ]
        md = format_comparison_markdown(modes, fraction=25, split="valid")
        self.assertIn("Baseline", md)
        self.assertIn("SSL (CXR)", md)
        self.assertNotIn("Supervised", md)
        self.assertIn("+0.0500", md)
        self.assertIn("N/A", md)

    def test_bootstrap_and_mcnemar(self) -> None:
        boot = compute_bootstrap_ci([0.8] * 30, [0.4] * 30, n_bootstrap=200, seed=42)
        self.assertAlmostEqual(boot["observed_diff"], 0.4)
        self.assertTrue(boot["significant"])

        mc = compute_mcnemar([True] * 25 + [False] * 5, [True] * 10 + [False] * 20)
        self.assertTrue(mc["significant_005"])
        self.assertEqual(mc["contingency"]["a_right_b_wrong"], 15)

    def test_save_comparison_tables_preserves_valid_and_test_separately(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        modes_val = [
            {"key": "baseline", "short": "Baseline", "metrics": {"rsna_score_official": 0.21, "coco_map_50_95": 0.14}},
        ]
        modes_test = [
            {"key": "baseline", "short": "Baseline", "metrics": {"rsna_score_official": 0.23, "coco_map_50_95": 0.16}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            save_comparison_tables(modes_val, fraction=25, split="valid", output_dir=out_dir)
            save_comparison_tables(modes_test, fraction=25, split="test", output_dir=out_dir)

            val_json = out_dir / "metrics_frac25_valid.json"
            test_json = out_dir / "metrics_frac25_test.json"
            self.assertTrue(val_json.is_file())
            self.assertTrue(test_json.is_file())
            self.assertTrue((out_dir / "comparison_table_frac25_valid.csv").is_file())
            self.assertTrue((out_dir / "comparison_table_frac25_test.csv").is_file())
            self.assertTrue((out_dir / "comparison_table_frac25_valid.md").is_file())
            self.assertTrue((out_dir / "comparison_table_frac25_test.md").is_file())

            self.assertAlmostEqual(
                json.loads(val_json.read_text(encoding="utf-8"))["models"]["baseline"]["rsna_score_official"],
                0.21,
            )
            self.assertAlmostEqual(
                json.loads(test_json.read_text(encoding="utf-8"))["models"]["baseline"]["rsna_score_official"],
                0.23,
            )

    def test_extract_foreground_predictions_rejects_background_slot(self) -> None:
        class DummyDetections:
            def __init__(self) -> None:
                self.xyxy = [
                    [10.0, 20.0, 110.0, 120.0],
                    [5.0, 5.0, 50.0, 50.0],
                    [30.0, 40.0, 130.0, 140.0],
                ]
                self.confidence = [0.42, 0.99, 0.81]
                self.class_id = [0, 1, 0]
                self.data = {"class_name": ["Lung Opacity", "__background__", "Lung Opacity"]}

        preds = extract_foreground_predictions(DummyDetections(), target_class_id=0, max_dets_per_image=300)
        self.assertEqual(len(preds), 2)
        # Highest foreground confidence first; background (0.99, class_id=1) MUST be rejected!
        self.assertAlmostEqual(preds[0][4], 0.81)
        self.assertAlmostEqual(preds[1][4], 0.42)

    def test_resolve_eval_state_dict_prefers_ema_over_live_model(self) -> None:
        class DummyModel:
            def state_dict(self) -> dict:
                return {"w": "live_weights", "layer._extra_state": "drop_me"}

        class DummyEMA:
            def get_ema_model_state_dict(self) -> dict:
                return {"w": "ema_weights", "layer._extra_state": "drop_me"}

        class DummyTrainCfg:
            def __init__(self, eval_base: bool) -> None:
                self.eval_base_model = eval_base

        class DummyModule:
            def __init__(self, eval_base: bool) -> None:
                self.model = DummyModel()
                self.train_config = DummyTrainCfg(eval_base)

        class DummyTrainer:
            def __init__(self, callbacks: list) -> None:
                self.callbacks = callbacks

        # Default (eval_base_model=False) -> MUST select EMA weights and strip _extra_state
        sd, src = resolve_eval_state_dict(DummyTrainer([DummyEMA()]), DummyModule(eval_base=False))
        self.assertEqual(src, "ema")
        self.assertEqual(sd, {"w": "ema_weights"})

        # eval_base_model=True -> uses live weights
        sd_live, src_live = resolve_eval_state_dict(DummyTrainer([DummyEMA()]), DummyModule(eval_base=True))
        self.assertEqual(src_live, "regular")
        self.assertEqual(sd_live, {"w": "live_weights"})

        # No EMA callback -> falls back cleanly to live weights
        sd_fb, src_fb = resolve_eval_state_dict(DummyTrainer([]), DummyModule(eval_base=False))
        self.assertEqual(src_fb, "regular")
        self.assertEqual(sd_fb, {"w": "live_weights"})


if __name__ == "__main__":
    unittest.main()

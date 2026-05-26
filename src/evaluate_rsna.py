"""
RSNA Pneumonia Detection Challenge — Official Evaluation Metric

Metric: Mean Average Precision at IoU thresholds [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]

For each image:
  1. At each IoU threshold t, compute precision = TP(t) / (TP(t) + FP(t) + FN(t))
  2. Average precision across all thresholds
  3. Images with NO GT boxes: any prediction = score 0 for that image

Final score = mean of per-image average precisions across test set.

Usage (standalone — no re-training needed):
    python3 src/evaluate_rsna.py \
        --checkpoint /path/to/checkpoint_best_total.pth \
        --dataset-dir /path/to/dataset_coco \
        --split valid \
        --output /path/to/rsna_eval_results.json
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np


# RSNA IoU thresholds
RSNA_IOU_THRESHOLDS = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]


def compute_iou(box_pred, box_gt):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_pred[0], box_gt[0])
    y1 = max(box_pred[1], box_gt[1])
    x2 = min(box_pred[2], box_gt[2])
    y2 = min(box_pred[3], box_gt[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_pred = (box_pred[2] - box_pred[0]) * (box_pred[3] - box_pred[1])
    area_gt = (box_gt[2] - box_gt[0]) * (box_gt[3] - box_gt[1])
    union = area_pred + area_gt - inter

    return inter / union if union > 0 else 0.0


def rsna_precision_at_iou(pred_boxes, gt_boxes, iou_threshold):
    """
    Compute precision at a single IoU threshold for one image.
    precision = TP / (TP + FP + FN)

    pred_boxes: list of [x1, y1, x2, y2, confidence]
    gt_boxes: list of [x1, y1, x2, y2]
    """
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return 1.0  # No GT, no predictions = perfect

    if len(gt_boxes) == 0 and len(pred_boxes) > 0:
        return 0.0  # No GT but predictions made = all FP

    if len(pred_boxes) == 0 and len(gt_boxes) > 0:
        return 0.0  # GT exists but no predictions = all FN

    # Sort predictions by confidence (highest first)
    pred_sorted = sorted(pred_boxes, key=lambda x: x[4], reverse=True)

    gt_matched = [False] * len(gt_boxes)
    tp = 0
    fp = 0

    for pred in pred_sorted:
        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gt_boxes):
            if gt_matched[gt_idx]:
                continue
            iou = compute_iou(pred[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            gt_matched[best_gt_idx] = True
        else:
            fp += 1

    fn = sum(1 for m in gt_matched if not m)
    precision = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return precision


def rsna_score_single_image(pred_boxes, gt_boxes):
    """Compute RSNA average precision for a single image across all IoU thresholds."""
    precisions = []
    for t in RSNA_IOU_THRESHOLDS:
        p = rsna_precision_at_iou(pred_boxes, gt_boxes, t)
        precisions.append(p)
    return np.mean(precisions)


def score_predictions_at_threshold(all_preds: dict, all_gt: dict, conf_threshold: float) -> dict:
    """Score cached predictions at one confidence threshold."""
    per_image = {}
    per_image_scores = []
    per_image_scores_pos = []
    per_image_scores_neg = []
    per_threshold_scores = {t: [] for t in RSNA_IOU_THRESHOLDS}
    per_threshold_scores_pos = {t: [] for t in RSNA_IOU_THRESHOLDS}

    for img_id in all_gt:
        gt_boxes = all_gt[img_id]
        pred_boxes = [p for p in all_preds.get(img_id, []) if p[4] >= conf_threshold]
        img_score = float(rsna_score_single_image(pred_boxes, gt_boxes))
        has_gt = len(gt_boxes) > 0

        per_image_scores.append(img_score)
        if has_gt:
            per_image_scores_pos.append(img_score)
        else:
            per_image_scores_neg.append(img_score)

        threshold_scores = {}
        for t in RSNA_IOU_THRESHOLDS:
            p = float(rsna_precision_at_iou(pred_boxes, gt_boxes, t))
            threshold_scores[str(t)] = p
            per_threshold_scores[t].append(p)
            if has_gt:
                per_threshold_scores_pos[t].append(p)

        per_image[str(img_id)] = {
            "image_id": int(img_id) if isinstance(img_id, (int, np.integer)) else str(img_id),
            "rsna_score": img_score,
            "detected_correctly": bool(img_score > 0.5),
            "has_gt": bool(has_gt),
            "num_gt": int(len(gt_boxes)),
            "num_predictions": int(len(pred_boxes)),
            "threshold_scores": threshold_scores,
        }

    return {
        "rsna_score": float(np.mean(per_image_scores)) if per_image_scores else 0.0,
        "rsna_score_pos": float(np.mean(per_image_scores_pos)) if per_image_scores_pos else 0.0,
        "rsna_score_neg": float(np.mean(per_image_scores_neg)) if per_image_scores_neg else 0.0,
        "num_images": int(len(per_image_scores)),
        "num_positive_images": int(len(per_image_scores_pos)),
        "num_negative_images": int(len(per_image_scores_neg)),
        "per_threshold": {
            str(t): float(np.mean(per_threshold_scores[t])) if per_threshold_scores[t] else 0.0
            for t in RSNA_IOU_THRESHOLDS
        },
        "per_threshold_pos": {
            str(t): float(np.mean(per_threshold_scores_pos[t]))
            if per_threshold_scores_pos[t] else 0.0
            for t in RSNA_IOU_THRESHOLDS
        },
        "per_image": per_image,
    }


def _match_counts_at_iou(pred_boxes, gt_boxes, iou_threshold=0.5):
    """Return TP/FP/FN for one image at one IoU threshold."""
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)

    pred_sorted = sorted(pred_boxes, key=lambda x: x[4], reverse=True)
    gt_matched = [False] * len(gt_boxes)
    tp = 0
    fp = 0

    for pred in pred_sorted:
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt in enumerate(gt_boxes):
            if gt_matched[gt_idx]:
                continue
            iou = compute_iou(pred[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            gt_matched[best_gt_idx] = True
        else:
            fp += 1

    fn = sum(1 for matched in gt_matched if not matched)
    return tp, fp, fn


def compute_coco_style_metrics(coco: dict, all_preds: dict, all_gt: dict,
                               conf_thresholds: list[float]) -> dict:
    """Compute standalone COCO-style bbox metrics on the full split."""
    categories = coco.get("categories") or [{"id": 1, "name": "Lung Opacity"}]
    category_by_id = {cat.get("id"): cat for cat in categories}
    ann_category_ids = [
        ann.get("category_id")
        for ann in coco.get("annotations", [])
        if ann.get("category_id") is not None
    ]
    if ann_category_ids:
        category_id = max(set(ann_category_ids), key=ann_category_ids.count)
    else:
        category_id = categories[0].get("id", 1)
    if category_id not in category_by_id:
        categories = [*categories, {"id": category_id, "name": "Lung Opacity"}]
        category_by_id = {cat.get("id"): cat for cat in categories}
    class_name = category_by_id.get(category_id, {}).get("name", "Lung Opacity")

    coco_results = []
    for img in coco.get("images", []):
        img_id = img["id"]
        for pred in all_preds.get(img_id, []):
            x1, y1, x2, y2, score = pred
            w = max(0.0, float(x2) - float(x1))
            h = max(0.0, float(y2) - float(y1))
            if w <= 0 or h <= 0:
                continue
            coco_results.append({
                "image_id": img_id,
                "category_id": category_id,
                "bbox": [float(x1), float(y1), w, h],
                "score": float(score),
            })

    coco_metrics = {
        "map_50_95": 0.0,
        "map_50": 0.0,
        "map_75": 0.0,
        "mar_500": 0.0,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "best_conf_threshold": 0.0,
        "class_name": class_name,
        "category_id": category_id,
        "num_predictions": int(len(coco_results)),
    }

    if coco_results:
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            coco_gt = COCO()
            coco_gt.dataset = {
                "images": coco.get("images", []),
                "annotations": coco.get("annotations", []),
                "categories": categories,
                "info": coco.get("info", {}),
                "licenses": coco.get("licenses", []),
            }
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(coco_results)
            evaluator = COCOeval(coco_gt, coco_dt, "bbox")
            evaluator.params.imgIds = [img["id"] for img in coco.get("images", [])]
            evaluator.params.catIds = [category_id]
            evaluator.params.maxDets = [1, 10, 500]
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()

            # pycocotools exposes a summary vector, but some installed builds have
            # returned an invalid stats[0] while AP50/AP75 were valid. Pull the
            # reported values directly from the accumulated precision/recall
            # tensors so standalone metrics match Lightning COCO-style metrics.
            precision = evaluator.eval.get("precision")
            recall = evaluator.eval.get("recall")
            if precision is None or recall is None:
                raise RuntimeError("COCOeval did not populate precision/recall tensors")

            area_labels = list(getattr(evaluator.params, "areaRngLbl", ["all"]))
            max_dets = list(getattr(evaluator.params, "maxDets", [500]))
            area_idx = area_labels.index("all") if "all" in area_labels else 0
            max_det_idx = max_dets.index(500) if 500 in max_dets else len(max_dets) - 1
            cat_idx = 0

            def _mean_valid(values) -> float:
                arr = np.asarray(values, dtype=np.float64)
                valid = arr[arr > -1]
                return float(valid.mean()) if valid.size else 0.0

            iou_thrs = np.asarray(getattr(evaluator.params, "iouThrs", []), dtype=np.float64)
            precision_slice = precision[:, :, cat_idx, area_idx, max_det_idx]
            recall_slice = recall[:, cat_idx, area_idx, max_det_idx]
            idx_50 = int(np.abs(iou_thrs - 0.50).argmin()) if iou_thrs.size else 0
            idx_75 = int(np.abs(iou_thrs - 0.75).argmin()) if iou_thrs.size else min(2, precision_slice.shape[0] - 1)

            raw_stats = getattr(evaluator, "stats", None)
            coco_metrics.update({
                "map_50_95": _mean_valid(precision_slice),
                "map_50": _mean_valid(precision_slice[idx_50]),
                "map_75": _mean_valid(precision_slice[idx_75]),
                "mar_500": _mean_valid(recall_slice),
                "map_source": "pycocotools_precision_tensor",
            })
            if raw_stats is not None and len(raw_stats) >= 3:
                coco_metrics.update({
                    "pycocotools_stats_map_50_95": float(raw_stats[0]),
                    "pycocotools_stats_map_50": float(raw_stats[1]),
                    "pycocotools_stats_map_75": float(raw_stats[2]),
                })
        except Exception as exc:
            coco_metrics["warning"] = f"COCOeval failed: {exc}"

    for ct in conf_thresholds:
        total_tp = total_fp = total_fn = 0
        for img_id, gt_boxes in all_gt.items():
            pred_boxes = [p for p in all_preds.get(img_id, []) if p[4] >= ct]
            tp, fp, fn = _match_counts_at_iou(pred_boxes, gt_boxes, iou_threshold=0.5)
            total_tp += tp
            total_fp += fp
            total_fn += fn

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        if f1 > coco_metrics["f1"]:
            coco_metrics.update({
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "best_conf_threshold": float(ct),
            })

    return coco_metrics


def load_model(checkpoint_path):
    """Load RF-DETR model from checkpoint (.pth or .ckpt)."""
    import torch
    from rfdetr import RFDETRSmall

    ckpt_path = str(checkpoint_path)

    if ckpt_path.endswith(".ckpt"):
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "state_dict" in raw:
            sd = {}
            for k, v in raw["state_dict"].items():
                new_k = k.replace("model.", "", 1) if k.startswith("model.") else k
                sd[new_k] = v
            tmp_path = "/tmp/_rsna_eval_temp.pth"
            torch.save({"model": sd}, tmp_path)
            ckpt_path = tmp_path

    model = RFDETRSmall(pretrain_weights=ckpt_path, num_classes=1)
    return model


def evaluate_rsna(model, dataset_dir, split="valid", conf_threshold=0.01,
                  box_resize_factor=0.875):
    """
    Run RSNA evaluation with optimal threshold search.
    Inference runs once at low threshold, then we sweep to find best score.

    Args:
        box_resize_factor: Resize predicted boxes by this factor (0.875 = RSNA strategy).
    """
    from PIL import Image

    ann_path = Path(dataset_dir) / split / "_annotations.coco.json"
    if not ann_path.exists():
        print(f"  [ERROR] Annotations not found: {ann_path}")
        return None

    with open(ann_path) as f:
        coco = json.load(f)

    # Build GT map: image_id -> list of [x1, y1, x2, y2]
    gt_map = {}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        gt_map.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])

    total = len(coco["images"])
    print(f"  Running inference on {total} images (split='{split}')...")

    # Step 1: Cache ALL predictions at low threshold.
    # all_preds uses RSNA shrunken boxes; all_preds_coco keeps raw boxes for
    # COCO-style metrics comparable with detector validation.
    all_preds = {}       # image_id -> list of [x1, y1, x2, y2, conf]
    all_preds_coco = {}  # image_id -> list of [x1, y1, x2, y2, conf]
    all_gt = {}          # image_id -> list of [x1, y1, x2, y2]

    for idx, img_info in enumerate(coco["images"]):
        if (idx + 1) % 500 == 0:
            print(f"    [{idx+1}/{total}]")

        img_id = img_info["id"]
        all_gt[img_id] = gt_map.get(img_id, [])

        img_path = Path(dataset_dir) / split / img_info["file_name"]
        if not img_path.exists():
            all_preds[img_id] = []
            all_preds_coco[img_id] = []
            continue

        try:
            img = Image.open(img_path).convert("RGB")
            detections = model.predict(img, threshold=conf_threshold)

            pred_boxes = []
            pred_boxes_coco = []
            if hasattr(detections, 'xyxy') and len(detections.xyxy) > 0:
                for box, conf in zip(detections.xyxy, detections.confidence):
                    x1, y1, x2, y2 = box.tolist() if hasattr(box, 'tolist') else box
                    c = conf.item() if hasattr(conf, 'item') else float(conf)
                    pred_boxes_coco.append([x1, y1, x2, y2, c])
                    # Apply box resizing (shrink boxes toward center)
                    if box_resize_factor != 1.0:
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        w = (x2 - x1) * box_resize_factor
                        h = (y2 - y1) * box_resize_factor
                        x1, y1 = cx - w/2, cy - h/2
                        x2, y2 = cx + w/2, cy + h/2
                    pred_boxes.append([x1, y1, x2, y2, c])
            all_preds[img_id] = pred_boxes
            all_preds_coco[img_id] = pred_boxes_coco
        except Exception:
            all_preds[img_id] = []
            all_preds_coco[img_id] = []

    print(f"  Inference done. Searching optimal threshold...")

    # Step 2: Sweep confidence thresholds
    thresholds_to_try = [round(t, 2) for t in np.arange(0.01, 0.96, 0.02)]  # 50 points
    best_score = -1.0
    best_threshold = 0.3
    best_scored = None
    best_score_pos = -1.0
    best_threshold_pos = 0.3
    best_scored_pos = None
    threshold_sweep = {}

    for ct in thresholds_to_try:
        scored = score_predictions_at_threshold(all_preds, all_gt, ct)
        score = scored["rsna_score"]
        threshold_sweep[f"{ct:.2f}"] = {
            "rsna_score": score,
            "rsna_score_pos": scored["rsna_score_pos"],
            "rsna_score_neg": scored["rsna_score_neg"],
        }
        print(
            f"    conf={ct:.2f} -> RSNA={score:.4f} "
            f"(pos={scored['rsna_score_pos']:.4f})"
        )

        if score > best_score:
            best_score = score
            best_threshold = ct
            best_scored = scored
        if scored["rsna_score_pos"] > best_score_pos:
            best_score_pos = scored["rsna_score_pos"]
            best_threshold_pos = ct
            best_scored_pos = scored

    if best_scored is None or best_scored_pos is None:
        return None

    coco_metrics = compute_coco_style_metrics(coco, all_preds_coco, all_gt, thresholds_to_try)

    summary = {
        "rsna_score": best_scored["rsna_score"],
        "rsna_score_pos": best_scored_pos["rsna_score_pos"],
        "rsna_score_pos_at_all_best": best_scored["rsna_score_pos"],
        "rsna_score_neg": best_scored["rsna_score_neg"],
        "best_conf_threshold": best_threshold,
        "best_conf_threshold_pos": best_threshold_pos,
        "num_images": best_scored["num_images"],
        "num_positive_images": best_scored["num_positive_images"],
        "num_negative_images": best_scored["num_negative_images"],
        "split": split,
        "coco_map_50_95": coco_metrics["map_50_95"],
        "coco_map_50": coco_metrics["map_50"],
        "coco_map_75": coco_metrics["map_75"],
        "coco_mar_500": coco_metrics["mar_500"],
        "coco_f1": coco_metrics["f1"],
        "coco_precision": coco_metrics["precision"],
        "coco_recall": coco_metrics["recall"],
    }

    positive_best = {
        "summary": {
            "rsna_score": best_scored_pos["rsna_score"],
            "rsna_score_pos": best_scored_pos["rsna_score_pos"],
            "rsna_score_neg": best_scored_pos["rsna_score_neg"],
            "best_conf_threshold": best_threshold_pos,
            "num_images": best_scored_pos["num_images"],
            "num_positive_images": best_scored_pos["num_positive_images"],
            "num_negative_images": best_scored_pos["num_negative_images"],
            "split": split,
        },
        "per_threshold": best_scored_pos["per_threshold"],
        "per_threshold_pos": best_scored_pos["per_threshold_pos"],
        "per_image": best_scored_pos["per_image"],
    }

    # Keep top-level fields for backward compatibility with older notebooks/scripts.
    best_results = {
        **summary,
        "summary": summary,
        "per_threshold": best_scored["per_threshold"],
        "per_threshold_pos": best_scored["per_threshold_pos"],
        "threshold_sweep": threshold_sweep,
        "per_image": best_scored["per_image"],
        "per_image_pos_best": best_scored_pos["per_image"],
        "positive_best": positive_best,
        "coco": coco_metrics,
    }

    print(
        f"\n  Best: conf={best_threshold:.2f} -> "
        f"RSNA={best_scored['rsna_score']:.4f}, "
        f"positive-at-all-best={best_scored['rsna_score_pos']:.4f}"
    )
    print(
        f"  Best positive-only: conf={best_threshold_pos:.2f} -> "
        f"positive-only={best_scored_pos['rsna_score_pos']:.4f}, "
        f"all-images={best_scored_pos['rsna_score']:.4f}"
    )
    return best_results


def print_results(results, model_name="Model"):
    """Pretty-print RSNA evaluation results."""
    print(f"\n{'='*60}")
    print(f"  RSNA Evaluation - {model_name}")
    print(f"{'='*60}")
    print(f"  Split: {results['split']} ({results['num_images']} images)")
    print(f"  Best Conf Threshold: {results.get('best_conf_threshold', 'N/A')}")
    print(f"  Best Positive Conf Threshold: {results.get('best_conf_threshold_pos', 'N/A')}")
    print(f"  RSNA Score (mAP@[.4:.75]): {results['rsna_score']:.4f}")
    print(f"  RSNA Score Positive-only: {results.get('rsna_score_pos', 0.0):.4f}")
    if "rsna_score_pos_at_all_best" in results:
        print(f"  Positive-only at all-image threshold: {results['rsna_score_pos_at_all_best']:.4f}")
    print(
        f"  Images: {results.get('num_positive_images', 0)} positive + "
        f"{results.get('num_negative_images', 0)} negative"
    )
    print(f"  {'-'*40}")
    print(f"  Per IoU-threshold breakdown:")
    for t_str, score in results["per_threshold"].items():
        print(f"    IoU {float(t_str):.2f}: {score:.4f}")
    if "threshold_sweep" in results:
        print(f"  {'-'*40}")
        print(f"  Confidence threshold sweep:")
        for ct_str, entry in results["threshold_sweep"].items():
            if isinstance(entry, dict):
                score = entry["rsna_score"]
                score_pos = entry.get("rsna_score_pos", 0.0)
            else:
                score = float(entry)
                score_pos = 0.0
            marker = " <- BEST" if abs(score - results['rsna_score']) < 1e-6 else ""
            print(f"    conf {ct_str}: {score:.4f} (pos={score_pos:.4f}){marker}")
    if "coco" in results:
        coco = results["coco"]
        print(f"  {'-'*40}")
        print(f"  COCO-style full-split metrics:")
        print(f"    mAP 50:95: {coco.get('map_50_95', 0.0):.4f}")
        print(f"    mAP 50:   {coco.get('map_50', 0.0):.4f}")
        print(f"    mAP 75:   {coco.get('map_75', 0.0):.4f}")
        print(f"    mAR @500: {coco.get('mar_500', 0.0):.4f}")
        print(
            f"    F1:       {coco.get('f1', 0.0):.4f} "
            f"(P={coco.get('precision', 0.0):.4f}, "
            f"R={coco.get('recall', 0.0):.4f}, "
            f"conf={coco.get('best_conf_threshold', 0.0):.2f})"
        )
        if coco.get("warning"):
            print(f"    WARNING: {coco['warning']}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="RSNA Pneumonia Detection Challenge — Official Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth or .ckpt)")
    parser.add_argument("--dataset-dir", type=str, required=True,
                        help="Path to COCO dataset directory")
    parser.add_argument("--split", type=str, default="valid",
                        choices=["valid", "test"],
                        help="Dataset split to evaluate on")
    parser.add_argument("--conf-threshold", type=float, default=0.01,
                        help="Confidence threshold for predictions")
    parser.add_argument("--box-resize-factor", type=float, default=0.875,
                        help="Box resize factor (0.875 = RSNA shrink strategy)")
    parser.add_argument("--model-name", type=str, default="Model",
                        help="Name for display (e.g., 'SSL frac10')")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    args = parser.parse_args()

    print(f"Loading model from: {args.checkpoint}")
    model = load_model(args.checkpoint)

    results = evaluate_rsna(model, args.dataset_dir, args.split, args.conf_threshold,
                            args.box_resize_factor)
    if results is None:
        sys.exit(1)

    results["model_name"] = args.model_name
    results["checkpoint"] = str(args.checkpoint)
    results["summary"]["model_name"] = args.model_name
    results["summary"]["checkpoint"] = str(args.checkpoint)
    if "coco" in results:
        results["summary"]["coco"] = results["coco"]
    if "positive_best" in results:
        results["positive_best"]["summary"]["model_name"] = args.model_name
        results["positive_best"]["summary"]["checkpoint"] = str(args.checkpoint)

    print_results(results, args.model_name)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved to: {out_path}")


if __name__ == "__main__":
    main()

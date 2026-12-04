"""Evaluate RF-DETR checkpoints on an exported RSNA COCO split."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


RSNA_IOU_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.40, 0.751, 0.05))
CONFIDENCE_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.01, 0.951, 0.02))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "ssl", "supervised"), required=True)
    parser.add_argument("--fraction", type=float, choices=(0.25, 0.5, 0.75, 1.0), required=True)
    parser.add_argument(
        "--minimum-prediction-confidence",
        type=float,
        default=0.0,
        help="Optional score floor before metric computation; 0 keeps all model predictions",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        help="Fixed confidence threshold. Required for test; do not select it using test labels.",
    )
    parser.add_argument("--wandb", action="store_true", help="Log standalone metrics to the training Forge/W&B run")
    parser.add_argument("--wandb-run-id", help="Existing run ID from run_config.json")
    parser.add_argument("--wandb-project", default="rfdetr-rsna-research")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument(
        "--wandb-global-step",
        type=int,
        help="Optional training global step to attach to standalone metrics",
    )
    return parser.parse_args()


def boxes_iou(box: list[float], candidates: list[list[float]]) -> list[float]:
    if not candidates:
        return []
    x1 = np.maximum(box[0], np.asarray(candidates)[:, 0])
    y1 = np.maximum(box[1], np.asarray(candidates)[:, 1])
    x2 = np.minimum(box[2], np.asarray(candidates)[:, 2])
    y2 = np.minimum(box[3], np.asarray(candidates)[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    candidate_area = np.maximum(0.0, np.asarray(candidates)[:, 2] - np.asarray(candidates)[:, 0]) * np.maximum(
        0.0, np.asarray(candidates)[:, 3] - np.asarray(candidates)[:, 1]
    )
    union = box_area + candidate_area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0).tolist()


def image_score(
    predictions: list[list[float]], ground_truth: list[list[float]], iou_threshold: float
) -> float:
    if not ground_truth:
        # The RSNA challenge includes negative images and assigns them zero.
        return 0.0
    matched: set[int] = set()
    true_positive = 0
    for prediction in sorted(predictions, key=lambda item: item[4], reverse=True):
        overlaps = boxes_iou(prediction[:4], ground_truth)
        best = int(np.argmax(overlaps)) if overlaps else -1
        if best >= 0 and overlaps[best] >= iou_threshold and best not in matched:
            matched.add(best)
            true_positive += 1
    false_positive = len(predictions) - true_positive
    false_negative = len(ground_truth) - true_positive
    denominator = true_positive + false_positive + false_negative
    return true_positive / denominator if denominator else 0.0


def rsna_score(
    predictions: dict[int, list[list[float]]],
    ground_truth: dict[int, list[list[float]]],
) -> tuple[float, dict[str, float]]:
    """Official RSNA competition score using every prediction and image."""
    scores: list[float] = []
    by_iou: dict[str, float] = {}
    for iou_threshold in RSNA_IOU_THRESHOLDS:
        per_image = []
        for image_id, gt_boxes in ground_truth.items():
            per_image.append(
                image_score(predictions.get(image_id, []), gt_boxes, iou_threshold)
            )
        score = float(np.mean(per_image)) if per_image else 0.0
        by_iou[f"{iou_threshold:.2f}"] = score
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.0, by_iou


def thresholded_rsna_score(
    predictions: dict[int, list[list[float]]],
    ground_truth: dict[int, list[list[float]]],
    threshold: float,
) -> tuple[float, dict[str, float]]:
    filtered = {
        image_id: [box for box in boxes if box[4] >= threshold]
        for image_id, boxes in predictions.items()
    }
    return rsna_score(filtered, ground_truth)


def detection_summary(
    predictions: dict[int, list[list[float]]],
    ground_truth: dict[int, list[list[float]]],
    threshold: float,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    tp = fp = fn = 0
    for image_id, gt_boxes in ground_truth.items():
        kept = [box for box in predictions.get(image_id, []) if box[4] >= threshold]
        matched: set[int] = set()
        for pred in sorted(kept, key=lambda item: item[4], reverse=True):
            overlaps = boxes_iou(pred[:4], gt_boxes)
            best = int(np.argmax(overlaps)) if overlaps else -1
            if best >= 0 and overlaps[best] >= iou_threshold and best not in matched:
                matched.add(best)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    negative_ids = [image_id for image_id, boxes in ground_truth.items() if not boxes]
    negative_predictions = [
        box
        for image_id in negative_ids
        for box in predictions.get(image_id, [])
        if box[4] >= threshold
    ]
    negative_images_with_fp = sum(
        any(box[4] >= threshold for box in predictions.get(image_id, []))
        for image_id in negative_ids
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_images_with_fp": negative_images_with_fp,
        "negative_false_positive_rate": (
            negative_images_with_fp / len(negative_ids) if negative_ids else 0.0
        ),
        "fp_per_negative_image": (
            len(negative_predictions) / len(negative_ids) if negative_ids else 0.0
        ),
    }


def coco_metrics(coco: dict[str, Any], predictions: dict[int, list[list[float]]]) -> dict[str, float]:
    try:
        from faster_coco_eval import COCO, COCOeval
    except ImportError:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

    detections = []
    for image_id, boxes in predictions.items():
        for x1, y1, x2, y2, confidence in boxes:
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": confidence,
                }
            )
    if not detections:
        return {"map_50_95": 0.0, "map_50": 0.0, "map_75": 0.0, "mar_500": 0.0}

    ground = COCO()
    ground.dataset = {
        "images": coco["images"],
        "annotations": coco["annotations"],
        "categories": coco["categories"],
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
    }
    ground.createIndex()
    result = ground.loadRes(detections)
    def mean_valid(values: np.ndarray) -> float:
        values = values[values > -1]
        return float(values.mean()) if values.size else 0.0

    def evaluate(max_dets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        evaluator = COCOeval(ground, result, "bbox")
        evaluator.params.imgIds = [image["id"] for image in coco["images"]]
        evaluator.params.catIds = [1]
        evaluator.params.maxDets = [1, 10, max_dets]
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.evaluate()
            evaluator.accumulate()
        precision = np.asarray(evaluator.eval["precision"])[:, :, 0, 0, -1]
        recall = np.asarray(evaluator.eval["recall"])[:, 0, 0, -1]
        return precision, recall, np.asarray(evaluator.params.iouThrs)

    precision, _, ious = evaluate(100)
    _, recall_500, _ = evaluate(500)
    idx50 = int(np.abs(ious - 0.50).argmin())
    idx75 = int(np.abs(ious - 0.75).argmin())
    return {
        "map_50_95": mean_valid(precision),
        "map_50": mean_valid(precision[idx50]),
        "map_75": mean_valid(precision[idx75]),
        "mar_500": mean_valid(recall_500),
    }


def load_model(checkpoint: Path) -> Any:
    from rfdetr import RFDETRSmall

    return RFDETRSmall(pretrain_weights=str(checkpoint), num_classes=1)


def log_to_wandb(args: argparse.Namespace, result: dict[str, Any]) -> None:
    if not args.wandb:
        return
    if not args.wandb_run_id:
        raise ValueError("--wandb requires --wandb-run-id from the training run_config.json")
    if not os.environ.get("WANDB_API_KEY"):
        raise ValueError("--wandb requires WANDB_API_KEY in the environment")
    import wandb

    split = result["split"]
    prefix = f"standalone/{split}"
    values = {
        f"{prefix}/rsna_competition_map_40_75": result["rsna_competition_map_40_75"],
        f"{prefix}/rsna_thresholded_score_40_75": result["thresholded_rsna_score_40_75"],
        f"{prefix}/confidence_threshold": result["confidence_threshold"],
        f"{prefix}/coco_map_50_95": result["coco"]["map_50_95"],
        f"{prefix}/coco_map_50": result["coco"]["map_50"],
        f"{prefix}/coco_map_75": result["coco"]["map_75"],
        f"{prefix}/coco_mar_500": result["coco"]["mar_500"],
        f"{prefix}/precision_iou50": result["counts_at_iou50"]["precision"],
        f"{prefix}/recall_iou50": result["counts_at_iou50"]["recall"],
        f"{prefix}/f1_iou50": result["counts_at_iou50"]["f1"],
        f"{prefix}/negative_false_positive_rate": result["counts_at_iou50"]["negative_false_positive_rate"],
        f"{prefix}/fp_per_negative_image": result["counts_at_iou50"]["fp_per_negative_image"],
    }
    if args.wandb_global_step is not None:
        values["trainer/global_step"] = args.wandb_global_step

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        job_type="standalone-evaluation",
    )
    try:
        run.log(values)
        run.summary.update(values)
    finally:
        run.finish()


def run() -> int:
    args = parse_args()
    if not args.dataset_dir.is_dir() or not args.checkpoint.is_file():
        raise FileNotFoundError("The dataset directory or model checkpoint does not exist")
    if args.split == "test" and args.conf_threshold is None:
        raise ValueError("Test evaluation requires the confidence threshold selected on validation")
    if args.split == "valid" and args.conf_threshold is not None:
        raise ValueError("Omit --conf-threshold on validation to calibrate it from validation data")

    from PIL import Image

    annotation_file = args.dataset_dir / args.split / "_annotations.coco.json"
    coco = json.loads(annotation_file.read_text(encoding="utf-8"))
    ground_truth: dict[int, list[list[float]]] = {image["id"]: [] for image in coco["images"]}
    for annotation in coco["annotations"]:
        x, y, width, height = annotation["bbox"]
        ground_truth[annotation["image_id"]].append([x, y, x + width, y + height])

    model = load_model(args.checkpoint)
    predictions: dict[int, list[list[float]]] = {}
    file_names = {image["id"]: image["file_name"] for image in coco["images"]}
    total = len(coco["images"])
    for index, image_info in enumerate(coco["images"], start=1):
        image_path = args.dataset_dir / args.split / image_info["file_name"]
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            detected = model.predict(image, threshold=args.minimum_prediction_confidence)
        boxes: list[list[float]] = []
        for box, confidence in zip(detected.xyxy, detected.confidence):
            coords = box.tolist() if hasattr(box, "tolist") else list(box)
            score = float(confidence.item() if hasattr(confidence, "item") else confidence)
            boxes.append([*(float(value) for value in coords), score])
        predictions[image_info["id"]] = boxes
        if index % 250 == 0 or index == total:
            print(f"[eval] {args.split}: {index}/{total} images", flush=True)

    if args.split == "valid":
        sweep = {}
        for threshold in CONFIDENCE_THRESHOLDS:
            score, _ = thresholded_rsna_score(predictions, ground_truth, threshold)
            counts = detection_summary(predictions, ground_truth, threshold)
            sweep[f"{threshold:.2f}"] = {
                "thresholded_rsna_score_40_75": score,
                "f1_iou50": counts["f1"],
            }
        selected_threshold = max(
            CONFIDENCE_THRESHOLDS,
            key=lambda threshold: (
                sweep[f"{threshold:.2f}"]["f1_iou50"],
                threshold,
            ),
        )
    else:
        selected_threshold = args.conf_threshold
        sweep = {}

    competition_rsna, per_iou = rsna_score(predictions, ground_truth)
    thresholded_rsna, thresholded_per_iou = thresholded_rsna_score(
        predictions, ground_truth, selected_threshold
    )
    selected_counts = detection_summary(predictions, ground_truth, selected_threshold)
    result = {
        "mode": args.mode,
        "fraction": args.fraction,
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "confidence_threshold": selected_threshold,
        "threshold_selection": "validation_f1_iou50" if args.split == "valid" else "fixed_from_validation",
        "rsna_competition_map_40_75": competition_rsna,
        "rsna_per_iou": per_iou,
        "thresholded_rsna_score_40_75": thresholded_rsna,
        "thresholded_rsna_per_iou": thresholded_per_iou,
        "counts_at_iou50": selected_counts,
        "coco": coco_metrics(coco, predictions),
        "confidence_sweep": sweep,
        "num_images": len(coco["images"]),
        "num_positive_images": sum(bool(boxes) for boxes in ground_truth.values()),
        "num_negative_images": sum(not boxes for boxes in ground_truth.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log_to_wandb(args, result)
    prediction_path = args.output.with_name(f"{args.output.stem}_predictions.json")
    prediction_path.write_text(
        json.dumps(
            {
                "split": args.split,
                "images": {
                    str(image_id): {
                        "ground_truth": boxes,
                        "predictions": predictions.get(image_id, []),
                        "file_name": file_names[image_id],
                    }
                    for image_id, boxes in ground_truth.items()
                },
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(
        f"[eval] {args.split} {args.mode} {args.fraction:.0%}: "
        f"RSNA challenge mAP={competition_rsna:.4f}, "
        f"thresholded score={thresholded_rsna:.4f}, "
        f"COCO mAP50:95={result['coco']['map_50_95']:.4f}, "
        f"confidence={selected_threshold:.2f}; result={args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[evaluate] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

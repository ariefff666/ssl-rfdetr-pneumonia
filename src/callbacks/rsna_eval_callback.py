"""
rsna_eval_callback.py — PyTorch Lightning Callback for RSNA mAP@[0.4-0.75] during training.

Integrates the official RSNA Pneumonia Detection Challenge metric into RF-DETR's
training loop so it can be monitored in W&B / TensorBoard alongside COCO metrics.

The callback hooks into RF-DETR validation_step outputs, which already contain
postprocessed detections, and computes RSNA plus optional COCO-style metrics.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import pytorch_lightning as pl


# RSNA IoU thresholds (official)
RSNA_IOU_THRESHOLDS = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]


def _compute_iou(box_a, box_b):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _precision_at_iou(pred_boxes, gt_boxes, iou_threshold):
    """RSNA precision = TP / (TP + FP + FN) at a single IoU threshold."""
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return 1.0
    if len(gt_boxes) == 0:
        return 0.0
    if len(pred_boxes) == 0:
        return 0.0

    pred_sorted = sorted(pred_boxes, key=lambda x: x[4], reverse=True)
    gt_matched = [False] * len(gt_boxes)
    tp, fp = 0, 0

    for pred in pred_sorted:
        best_iou, best_idx = 0, -1
        for gi, gt in enumerate(gt_boxes):
            if gt_matched[gi]:
                continue
            iou = _compute_iou(pred[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_iou >= iou_threshold and best_idx >= 0:
            tp += 1
            gt_matched[best_idx] = True
        else:
            fp += 1
    fn = sum(1 for m in gt_matched if not m)
    return tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0


def _rsna_score_image(pred_boxes, gt_boxes):
    """Mean precision across all RSNA IoU thresholds for one image."""
    return float(np.mean([
        _precision_at_iou(pred_boxes, gt_boxes, t) for t in RSNA_IOU_THRESHOLDS
    ]))


def _to_float(value, default=float("nan")):
    """Convert scalar/tensor metric values to float."""
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return default
        return float(value.detach().cpu().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _match_detection_counts(pred_boxes, gt_boxes, iou_threshold=0.5):
    """Return TP/FP/FN for one image at one confidence-filtered prediction set."""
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
        best_idx = -1
        for gi, gt in enumerate(gt_boxes):
            if gt_matched[gi]:
                continue
            iou = _compute_iou(pred[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_iou >= iou_threshold and best_idx >= 0:
            tp += 1
            gt_matched[best_idx] = True
        else:
            fp += 1

    fn = sum(1 for matched in gt_matched if not matched)
    return tp, fp, fn


class RSNAEvalCallback(pl.Callback):
    """
    Compute RSNA mAP@[0.4-0.75] after each validation epoch.

    Works by collecting outputs from validation_step (which returns postprocessed
    detections + ground truth targets) and computing the RSNA metric.

    Args:
        dataset_dir: Path to COCO dataset directory (needed for GT annotations).
        conf_thresholds: List of confidence thresholds to sweep.
        eval_interval: Compute RSNA metric every N epochs (default: 1).
        box_resize_factor: Resize predicted boxes by this factor (default: 1.0, no resize).
                          Set to 0.875 for RSNA box resizing strategy.
        coco_metrics: Compute and print COCO-style validation metrics manually.
    """

    def __init__(
        self,
        dataset_dir: str,
        conf_thresholds: list[float] | None = None,
        eval_interval: int = 1,
        box_resize_factor: float = 1.0,
        coco_metrics: bool = False,
    ):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.conf_thresholds = conf_thresholds or [
            0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5
        ]
        self.eval_interval = eval_interval
        self.box_resize_factor = box_resize_factor
        self.coco_metrics = coco_metrics

        # Will be populated in setup
        self._gt_map = None       # image_id -> list of [x1, y1, x2, y2]
        self._image_ids = None    # list of all image IDs in val set
        self._class_name = "Lung Opacity"
        self._val_predictions = []  # collected during validation

    def _load_gt(self, split="valid", verbose=True):
        """Load ground truth from COCO annotations."""
        ann_path = Path(self.dataset_dir) / split / "_annotations.coco.json"
        if not ann_path.exists():
            if verbose:
                print(f"[RSNAEval] WARNING: annotations not found: {ann_path}")
            return

        with open(ann_path) as f:
            coco = json.load(f)

        categories = coco.get("categories", [])
        if categories:
            self._class_name = categories[0].get("name", self._class_name)

        self._gt_map = {}
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            self._gt_map.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])

        self._image_ids = [img["id"] for img in coco["images"]]
        # Ensure all images have an entry (some may have no annotations)
        for img_id in self._image_ids:
            self._gt_map.setdefault(img_id, [])

        if verbose:
            print(f"[RSNAEval] Loaded GT: {len(self._image_ids)} images, "
                  f"{sum(len(v) for v in self._gt_map.values())} boxes")

    def _gather_predictions(self):
        """Collect validation predictions from every DDP rank."""
        if not dist.is_available() or not dist.is_initialized():
            return self._val_predictions

        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, self._val_predictions)
        if dist.get_rank() != 0:
            self._val_predictions = []
            return None

        merged = []
        for rank_predictions in gathered:
            if rank_predictions:
                merged.extend(rank_predictions)
        return merged

    def _compute_coco_metrics(self, pred_by_image):
        """Compute COCO-style mAP/mAR and F1 sweep from gathered validation predictions."""
        try:
            from torchmetrics.detection.mean_ap import MeanAveragePrecision
        except Exception as exc:
            print(f"[ValMetrics] WARNING: torchmetrics COCO mAP unavailable: {exc}")
            return None

        preds = []
        targets = []
        for img_id in self._image_ids:
            image_preds = pred_by_image.get(img_id, [])
            gt_boxes = self._gt_map.get(img_id, [])

            pred_boxes = [p[:4] for p in image_preds]
            pred_scores = [p[4] for p in image_preds]
            preds.append({
                "boxes": torch.tensor(pred_boxes, dtype=torch.float32).reshape(-1, 4),
                "scores": torch.tensor(pred_scores, dtype=torch.float32),
                "labels": torch.zeros(len(pred_boxes), dtype=torch.int64),
            })
            targets.append({
                "boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.zeros(len(gt_boxes), dtype=torch.int64),
            })

        try:
            metric = MeanAveragePrecision(
                box_format="xyxy",
                iou_type="bbox",
                max_detection_thresholds=[1, 10, 500],
                class_metrics=False,
            )
            metric.update(preds, targets)
            metric_values = metric.compute()
        except Exception as exc:
            print(f"[ValMetrics] WARNING: COCO mAP computation failed: {exc}")
            return None

        best_f1 = 0.0
        best_precision = 0.0
        best_recall = 0.0
        best_conf = 0.0
        for ct in self.conf_thresholds:
            total_tp = total_fp = total_fn = 0
            for img_id in self._image_ids:
                gt_boxes = self._gt_map.get(img_id, [])
                filtered_preds = [p for p in pred_by_image.get(img_id, []) if p[4] >= ct]
                tp, fp, fn = _match_detection_counts(filtered_preds, gt_boxes, iou_threshold=0.5)
                total_tp += tp
                total_fp += fp
                total_fn += fn

            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = float(f1)
                best_precision = float(precision)
                best_recall = float(recall)
                best_conf = float(ct)

        return {
            "map_50_95": _to_float(metric_values.get("map")),
            "map_50": _to_float(metric_values.get("map_50")),
            "map_75": _to_float(metric_values.get("map_75")),
            "mar_500": _to_float(metric_values.get("mar_500", metric_values.get("mar_100"))),
            "f1": best_f1,
            "precision": best_precision,
            "recall": best_recall,
            "best_conf": best_conf,
        }

    def _print_coco_table(self, metrics):
        """Print a compact validation table similar to RF-DETR's COCO table."""
        try:
            from rich.console import Console
            from rich.table import Table

            table = Table(title="Val - Overall Metrics (Full Split, Manual)")
            table.add_column("mAP 50:95", justify="right")
            table.add_column("mAP 50", justify="right")
            table.add_column("mAP 75", justify="right")
            table.add_column("mAR @500", justify="right")
            table.add_column("F1", justify="right")
            table.add_column("Prec", justify="right")
            table.add_column("Recall", justify="right")
            table.add_column("F1 Conf", justify="right")
            table.add_row(
                f"{metrics['map_50_95']:.4f}",
                f"{metrics['map_50']:.4f}",
                f"{metrics['map_75']:.4f}",
                f"{metrics['mar_500']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['best_conf']:.2f}",
            )
            Console().print(table)

            class_table = Table(title="Val - Per-class Metrics (Full Split, Manual)")
            class_table.add_column("Class")
            class_table.add_column("AP 50:95", justify="right")
            class_table.add_column("AR", justify="right")
            class_table.add_column("F1", justify="right")
            class_table.add_column("Precision", justify="right")
            class_table.add_column("Recall", justify="right")
            class_table.add_row(
                self._class_name,
                f"{metrics['map_50_95']:.4f}",
                f"{metrics['mar_500']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
            )
            Console().print(class_table)
        except Exception:
            print(
                "[ValMetrics] "
                f"mAP50:95={metrics['map_50_95']:.4f} "
                f"mAP50={metrics['map_50']:.4f} "
                f"mAP75={metrics['map_75']:.4f} "
                f"mAR@500={metrics['mar_500']:.4f} "
                f"F1={metrics['f1']:.4f} "
                f"Precision={metrics['precision']:.4f} "
                f"Recall={metrics['recall']:.4f}"
            )

    def on_fit_start(self, trainer, pl_module):
        """Load GT annotations once at the start of training."""
        self._load_gt("valid", verbose=trainer.is_global_zero)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """Collect predictions from each validation batch."""
        if self._gt_map is None:
            return

        current_epoch = trainer.current_epoch
        if current_epoch % self.eval_interval != 0:
            return

        # outputs from validation_step: {"results": [...], "targets": [...]}
        if outputs is None or "results" not in outputs:
            return

        results = outputs["results"]
        targets = outputs["targets"]

        for result, target in zip(results, targets):
            img_id = target.get("image_id")
            if img_id is None:
                continue
            # Handle tensor image_id
            if isinstance(img_id, torch.Tensor):
                img_id = img_id.item()

            pred_boxes = []
            pred_boxes_raw = []
            if "scores" in result and "boxes" in result:
                scores = result["scores"]
                boxes = result["boxes"]
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu()
                    boxes = boxes.cpu()

                for box, score in zip(boxes, scores):
                    b = box.tolist() if isinstance(box, torch.Tensor) else list(box)
                    s = score.item() if isinstance(score, torch.Tensor) else float(score)
                    pred_boxes_raw.append(b + [s])
                    # Apply box resizing
                    if self.box_resize_factor != 1.0:
                        cx = (b[0] + b[2]) / 2
                        cy = (b[1] + b[3]) / 2
                        w = (b[2] - b[0]) * self.box_resize_factor
                        h = (b[3] - b[1]) * self.box_resize_factor
                        b = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
                    pred_boxes.append(b + [s])

            self._val_predictions.append({
                "image_id": img_id,
                "pred_boxes": pred_boxes,
                "pred_boxes_raw": pred_boxes_raw,
            })

    def on_validation_epoch_end(self, trainer, pl_module):
        """Compute RSNA metric and log to W&B / TensorBoard."""
        if self._gt_map is None:
            return

        current_epoch = trainer.current_epoch
        if current_epoch % self.eval_interval != 0:
            self._val_predictions = []
            return

        distributed_eval = dist.is_available() and dist.is_initialized()
        val_predictions = self._gather_predictions()
        if not trainer.is_global_zero:
            if distributed_eval:
                dist.barrier()
            return
        if not val_predictions:
            self._val_predictions = []
            if distributed_eval:
                dist.barrier()
            return

        # Group predictions by image_id. Lightning DDP validation samplers may
        # pad by repeating a small number of samples, so keep one prediction set
        # per image_id instead of double-counting duplicated images.
        pred_by_image = {}
        pred_by_image_raw = {}
        for entry in val_predictions:
            img_id = entry["image_id"]
            if img_id not in pred_by_image:
                pred_by_image[img_id] = entry["pred_boxes"]
                pred_by_image_raw[img_id] = entry.get("pred_boxes_raw", entry["pred_boxes"])

        # Sweep confidence thresholds. The all-image RSNA score is dominated by
        # negative images, so positive-only must select its own best threshold.
        best_score = -1
        best_score_pos_at_all_best = -1
        best_ct = 0.3
        best_score_pos = -1  # positive-only (images WITH GT boxes)
        best_ct_pos = 0.3
        sweep_results = {}
        sweep_results_pos = {}

        # Identify positive images (have GT boxes)
        pos_image_ids = [iid for iid in self._image_ids if len(self._gt_map.get(iid, [])) > 0]
        neg_image_ids = [iid for iid in self._image_ids if len(self._gt_map.get(iid, [])) == 0]

        for ct in self.conf_thresholds:
            per_image_scores = []
            per_image_scores_pos = []  # only positive images
            for img_id in self._image_ids:
                gt = self._gt_map.get(img_id, [])
                preds = [p for p in pred_by_image.get(img_id, []) if p[4] >= ct]
                s = _rsna_score_image(preds, gt)
                per_image_scores.append(s)
                if len(gt) > 0:
                    per_image_scores_pos.append(s)

            score = float(np.mean(per_image_scores)) if per_image_scores else 0.0
            score_pos = float(np.mean(per_image_scores_pos)) if per_image_scores_pos else 0.0
            sweep_results[ct] = score
            sweep_results_pos[ct] = score_pos
            if score > best_score:
                best_score = score
                best_score_pos_at_all_best = score_pos
                best_ct = ct
            if score_pos > best_score_pos:
                best_score_pos = score_pos
                best_ct_pos = ct

        coco_metrics = None
        if self.coco_metrics:
            coco_metrics = self._compute_coco_metrics(pred_by_image_raw)

        # Log metrics — use a SINGLE log call per key to avoid Lightning error
        log_dict = {
            "val/rsna_best_conf": best_ct,
            "val/rsna_best_conf_pos": best_ct_pos,
            "val/rsna_mAP_pos": best_score_pos,
            "val/rsna_mAP_pos_at_all_best": best_score_pos_at_all_best,
        }
        if coco_metrics is not None:
            log_dict.update({
                "val/mAP_50_95": coco_metrics["map_50_95"],
                "val/mAP_50": coco_metrics["map_50"],
                "val/mAP_75": coco_metrics["map_75"],
                "val/mAR": coco_metrics["mar_500"],
                "val/F1": coco_metrics["f1"],
                "val/precision": coco_metrics["precision"],
                "val/recall": coco_metrics["recall"],
                "val/F1_best_conf": coco_metrics["best_conf"],
                f"val/AP/{self._class_name}": coco_metrics["map_50_95"],
            })
        for ct_val, ct_score in sweep_results.items():
            log_dict[f"val/rsna_conf_{ct_val:.2f}"] = ct_score
            log_dict[f"val/rsna_conf_pos_{ct_val:.2f}"] = sweep_results_pos[ct_val]

        # Log all non-prog_bar metrics to logger only
        if trainer.logger:
            pl_module.log_dict(log_dict, prog_bar=False, logger=True, rank_zero_only=True)

        # Log main scores to BOTH prog_bar and logger (single call each)
        pl_module.log("val/rsna_mAP", best_score, prog_bar=True, logger=True, rank_zero_only=True)

        if trainer.is_global_zero:
            if coco_metrics is not None:
                self._print_coco_table(coco_metrics)
            print(f"\n[RSNAEval] Epoch {current_epoch}: "
                  f"RSNA mAP@[.4:.75] = {best_score:.4f} (conf={best_ct:.2f})")
            print(f"[RSNAEval]   ├─ All images (incl. TN):  {best_score:.4f}  "
                  f"({len(self._image_ids)} images: {len(pos_image_ids)} pos + {len(neg_image_ids)} neg)")
            print(f"[RSNAEval]   └─ Positive-only (key):    {best_score_pos:.4f}  "
                  f"(conf={best_ct_pos:.2f}, {len(pos_image_ids)} images with GT boxes)")

        # Clear predictions for next epoch
        self._val_predictions = []
        if distributed_eval:
            dist.barrier()

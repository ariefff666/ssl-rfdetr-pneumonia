"""Official RSNA Pneumonia Detection Challenge evaluation metric & DDP-safe callback.

Implements the exact Kaggle RSNA Pneumonia Detection Challenge 2018 metric:
  - IoU thresholds: (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
  - Greedy matching in descending confidence order; a prediction hits a GT box when
    ``IoU(pred, gt) > t`` (using standard ``>= t`` / ``> t`` tie-safe comparison).
  - At each threshold ``t``: ``precision(t) = TP(t) / (TP(t) + FP(t) + FN(t))``.
  - Per-image average precision: mean of ``precision(t)`` across the 8 thresholds.
  - Empty GT handling (official RSNA competition rule):
      * No GT + >= 1 prediction (false positive): score = ``0.0``, **included** in mean.
      * No GT + 0 predictions (true negative): **excluded** from the official mean
        (avoids inflating scores to ~0.77 by predicting nothing on the ~77.5% negative images).

For full transparency and comparison with other studies / legacy runs, we also compute:
  - ``rsna_score_pos``: mean RSNA AP over positive (GT > 0) images only.
  - ``rsna_score_all_tn1``: legacy all-image mean where empty-GT + 0 pred = 1.0.
  - ``neg_fp_rate`` / ``specificity``: false positive rate & specificity on negative images.
  - ``precision_50`` / ``recall_50`` / ``f1_50``: box-level precision, recall, F1 at IoU 0.50.
  - Per-IoU-threshold breakdown across all 8 thresholds.

Includes ``RSNAEvalCallback``, a lightweight, DDP-deadlock-free PyTorch Lightning callback
that collects postprocessed detections directly from ``validation_step`` outputs (zero
extra forward pass!) and prints a compact RSNA summary table right after RF-DETR's
``Val (ema) — Overall Metrics`` table.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


RSNA_IOU_THRESHOLDS: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
DEFAULT_CONF_THRESHOLDS: tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
)


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def resize_box_xyxy(box: Sequence[float], factor: float) -> list[float]:
    """Scale a bounding box around its center by ``factor`` (e.g. 0.875)."""
    if abs(factor - 1.0) < 1e-9:
        return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    w = (float(box[2]) - float(box[0])) * factor
    h = (float(box[3]) - float(box[1])) * factor
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


def match_boxes_at_iou(
    pred_boxes_sorted: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    iou_threshold: float,
) -> tuple[int, int, int]:
    """Greedily match confidence-sorted predictions [x1,y1,x2,y2,conf] to GT boxes.

    Returns ``(tp, fp, fn)``. Follows RSNA rule: predictions are checked in descending
    confidence order and matched to the highest-IoU unmatched GT with ``IoU > iou_threshold``.
    """
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes_sorted)
    if n_gt == 0:
        return 0, n_pred, 0
    if n_pred == 0:
        return 0, 0, n_gt

    gt_matched = [False] * n_gt
    tp = 0
    fp = 0

    for pred in pred_boxes_sorted:
        best_iou = 0.0
        best_idx = -1
        for gi, gt in enumerate(gt_boxes):
            if gt_matched[gi]:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_idx >= 0 and best_iou > iou_threshold:
            tp += 1
            gt_matched[best_idx] = True
        else:
            fp += 1

    fn = n_gt - tp
    return tp, fp, fn


def score_image_rsna(
    pred_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    iou_thresholds: Sequence[float] = RSNA_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Score a single image according to the official RSNA Pneumonia Challenge rule.

    Returns a dictionary with:
      - ``official_score``: float in [0, 1], or ``None`` if no GT and no predictions
        (excluded from official competition mean).
      - ``tn1_score``: float in [0, 1] where no-GT + 0-pred is scored as ``1.0``
        (useful for backward comparison with legacy evaluation scripts).
      - ``per_iou``: dict mapping IoU threshold float -> precision(t) (or None if excluded).
      - ``tp_50``, ``fp_50``, ``fn_50``: box-level counts at IoU 0.50.
      - ``has_gt``: bool
      - ``num_gt``: int
      - ``num_predictions``: int
      - ``detected_correctly``: bool (image-level agreement indicator for McNemar test:
        for positive images, >= 1 TP at IoU 0.50; for negative images, 0 predictions).
    """
    has_gt = len(gt_boxes) > 0
    n_pred = len(pred_boxes)

    if not has_gt and n_pred == 0:
        return {
            "official_score": None,
            "tn1_score": 1.0,
            "per_iou": {t: None for t in iou_thresholds},
            "tp_50": 0,
            "fp_50": 0,
            "fn_50": 0,
            "has_gt": False,
            "num_gt": 0,
            "num_predictions": 0,
            "detected_correctly": True,
        }

    if not has_gt and n_pred > 0:
        return {
            "official_score": 0.0,
            "tn1_score": 0.0,
            "per_iou": {t: 0.0 for t in iou_thresholds},
            "tp_50": 0,
            "fp_50": n_pred,
            "fn_50": 0,
            "has_gt": False,
            "num_gt": 0,
            "num_predictions": n_pred,
            "detected_correctly": False,
        }

    if has_gt and n_pred == 0:
        return {
            "official_score": 0.0,
            "tn1_score": 0.0,
            "per_iou": {t: 0.0 for t in iou_thresholds},
            "tp_50": 0,
            "fp_50": 0,
            "fn_50": len(gt_boxes),
            "has_gt": True,
            "num_gt": len(gt_boxes),
            "num_predictions": 0,
            "detected_correctly": False,
        }

    # Sort once in descending confidence order (index 4 if present, else 1.0)
    pred_sorted = sorted(
        pred_boxes,
        key=lambda b: float(b[4]) if len(b) > 4 else 1.0,
        reverse=True,
    )

    per_iou: dict[float, float] = {}
    tp_50 = fp_50 = fn_50 = 0
    for thr in iou_thresholds:
        tp, fp, fn = match_boxes_at_iou(pred_sorted, gt_boxes, thr)
        denom = tp + fp + fn
        per_iou[thr] = (tp / denom) if denom > 0 else 0.0
        if abs(thr - 0.50) < 1e-6:
            tp_50, fp_50, fn_50 = tp, fp, fn

    if all(abs(thr - 0.50) >= 1e-6 for thr in iou_thresholds):
        tp_50, fp_50, fn_50 = match_boxes_at_iou(pred_sorted, gt_boxes, 0.50)

    mean_ap = sum(per_iou.values()) / len(iou_thresholds)
    return {
        "official_score": float(mean_ap),
        "tn1_score": float(mean_ap),
        "per_iou": per_iou,
        "tp_50": tp_50,
        "fp_50": fp_50,
        "fn_50": fn_50,
        "has_gt": True,
        "num_gt": len(gt_boxes),
        "num_predictions": n_pred,
        "detected_correctly": tp_50 > 0,
    }


def evaluate_rsna_at_threshold(
    image_ids: Sequence[int],
    gt_by_image: dict[int, list[list[float]]],
    pred_by_image: dict[int, list[list[float]]],
    conf_threshold: float,
    iou_thresholds: Sequence[float] = RSNA_IOU_THRESHOLDS,
    box_resize_factor: float = 1.0,
    include_per_image: bool = False,
) -> dict[str, Any]:
    """Evaluate a full split at a fixed confidence threshold."""
    official_scores: list[float] = []
    pos_scores: list[float] = []
    tn1_scores: list[float] = []
    per_iou_accum: dict[float, list[float]] = {t: [] for t in iou_thresholds}

    total_tp_50 = 0
    total_fp_50 = 0
    total_fn_50 = 0
    n_pos_images = 0
    n_neg_images = 0
    n_neg_fp_images = 0
    n_pos_matched_images = 0
    per_image_out: dict[str, dict[str, Any]] = {}

    for img_id in image_ids:
        gt_boxes = gt_by_image.get(img_id, [])
        raw_preds = pred_by_image.get(img_id, [])
        filtered_preds = []
        for pred in raw_preds:
            score = float(pred[4]) if len(pred) > 4 else 1.0
            if score >= conf_threshold:
                if abs(box_resize_factor - 1.0) < 1e-9:
                    filtered_preds.append(pred)
                else:
                    rb = resize_box_xyxy(pred[:4], box_resize_factor)
                    filtered_preds.append([rb[0], rb[1], rb[2], rb[3], score])

        res = score_image_rsna(filtered_preds, gt_boxes, iou_thresholds=iou_thresholds)
        tn1_scores.append(res["tn1_score"])
        total_tp_50 += res["tp_50"]
        total_fp_50 += res["fp_50"]
        total_fn_50 += res["fn_50"]

        if res["has_gt"]:
            n_pos_images += 1
            pos_scores.append(float(res["official_score"]))
            if res["official_score"] > 0.0:
                n_pos_matched_images += 1
        else:
            n_neg_images += 1
            if res["num_predictions"] > 0:
                n_neg_fp_images += 1

        if res["official_score"] is not None:
            official_scores.append(float(res["official_score"]))
            for thr in iou_thresholds:
                per_iou_accum[thr].append(float(res["per_iou"][thr]))

        if include_per_image:
            per_image_out[str(img_id)] = {
                "has_gt": res["has_gt"],
                "num_gt": res["num_gt"],
                "num_predictions": res["num_predictions"],
                "rsna_score": res["official_score"],
                "rsna_score_tn1": res["tn1_score"],
                "tp_50": res["tp_50"],
                "fp_50": res["fp_50"],
                "fn_50": res["fn_50"],
                "detected_correctly": res["detected_correctly"],
            }

    rsna_official = (sum(official_scores) / len(official_scores)) if official_scores else 0.0
    rsna_pos = (sum(pos_scores) / len(pos_scores)) if pos_scores else 0.0
    rsna_tn1 = (sum(tn1_scores) / len(tn1_scores)) if tn1_scores else 0.0
    neg_fp_rate = (n_neg_fp_images / n_neg_images) if n_neg_images > 0 else 0.0
    specificity = 1.0 - neg_fp_rate
    sensitivity_img = (n_pos_matched_images / n_pos_images) if n_pos_images > 0 else 0.0

    prec_50 = total_tp_50 / (total_tp_50 + total_fp_50) if (total_tp_50 + total_fp_50) > 0 else 0.0
    rec_50 = total_tp_50 / (total_tp_50 + total_fn_50) if (total_tp_50 + total_fn_50) > 0 else 0.0
    f1_50 = (2.0 * prec_50 * rec_50 / (prec_50 + rec_50)) if (prec_50 + rec_50) > 0 else 0.0

    per_iou_mean = {
        f"{thr:.2f}": ((sum(vals) / len(vals)) if vals else 0.0)
        for thr, vals in per_iou_accum.items()
    }

    summary = {
        "conf_threshold": float(conf_threshold),
        "box_resize_factor": float(box_resize_factor),
        "rsna_score_official": float(rsna_official),
        "rsna_score_pos": float(rsna_pos),
        "rsna_score_all_tn1": float(rsna_tn1),
        "neg_fp_rate": float(neg_fp_rate),
        "specificity": float(specificity),
        "image_sensitivity": float(sensitivity_img),
        "precision_50": float(prec_50),
        "recall_50": float(rec_50),
        "f1_50": float(f1_50),
        "tp_50": int(total_tp_50),
        "fp_50": int(total_fp_50),
        "fn_50": int(total_fn_50),
        "num_images": len(image_ids),
        "num_positive_images": int(n_pos_images),
        "num_negative_images": int(n_neg_images),
        "num_scored_images_official": len(official_scores),
        "num_neg_fp_images": int(n_neg_fp_images),
        "num_neg_tn_images": int(n_neg_images - n_neg_fp_images),
        "num_pos_matched_images": int(n_pos_matched_images),
        "num_pos_missed_images": int(n_pos_images - n_pos_matched_images),
        "per_iou_official": per_iou_mean,
    }

    result: dict[str, Any] = {"summary": summary}
    if include_per_image:
        result["per_image"] = per_image_out
    return result


def sweep_rsna_thresholds(
    image_ids: Sequence[int],
    gt_by_image: dict[int, list[list[float]]],
    pred_by_image: dict[int, list[list[float]]],
    conf_thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
    iou_thresholds: Sequence[float] = RSNA_IOU_THRESHOLDS,
    box_resize_factor: float = 1.0,
) -> dict[str, Any]:
    """Sweep confidence thresholds on validation predictions and pick optimal operating points.

    Never call this on the held-out test split; tune thresholds on ``valid`` only and pass
    the frozen ``best_conf_official`` to ``evaluate_rsna_at_threshold`` on ``test``.
    """
    sweep_rows: list[dict[str, Any]] = []
    best_official: dict[str, Any] | None = None
    best_pos: dict[str, Any] | None = None
    best_f1: dict[str, Any] | None = None

    for ct in conf_thresholds:
        row = evaluate_rsna_at_threshold(
            image_ids=image_ids,
            gt_by_image=gt_by_image,
            pred_by_image=pred_by_image,
            conf_threshold=float(ct),
            iou_thresholds=iou_thresholds,
            box_resize_factor=box_resize_factor,
            include_per_image=False,
        )["summary"]
        sweep_rows.append(row)

        if best_official is None or row["rsna_score_official"] > best_official["rsna_score_official"]:
            best_official = row
        if best_pos is None or row["rsna_score_pos"] > best_pos["rsna_score_pos"]:
            best_pos = row
        if best_f1 is None or row["f1_50"] > best_f1["f1_50"]:
            best_f1 = row

    assert best_official is not None and best_pos is not None and best_f1 is not None
    return {
        "best_official": best_official,
        "best_pos": best_pos,
        "best_f1": best_f1,
        "sweep": sweep_rows,
    }


def load_coco_ground_truth(dataset_dir: Path | str, split: str = "valid") -> tuple[list[int], dict[int, list[list[float]]], dict[str, Any]]:
    """Load image IDs and GT xyxy boxes from a COCO split annotation file."""
    ann_path = Path(dataset_dir) / split / "_annotations.coco.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO annotations not found: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as stream:
        coco = json.load(stream)

    image_ids = [int(img["id"]) for img in coco.get("images", [])]
    gt_by_image: dict[int, list[list[float]]] = {img_id: [] for img_id in image_ids}
    for ann in coco.get("annotations", []):
        x, y, w, h = ann["bbox"]
        gt_by_image.setdefault(int(ann["image_id"]), []).append(
            [float(x), float(y), float(x + w), float(y + h)]
        )
    return image_ids, gt_by_image, coco


def format_rsna_epoch_table(epoch_display: int, max_epochs: int | None, best_official: dict[str, Any], best_pos: dict[str, Any]) -> str:
    """Format a compact plain-text fallback table when ``rich`` is unavailable."""
    ep_label = f"{epoch_display}/{max_epochs}" if max_epochs else str(epoch_display)
    lines = [
        f"  Val RSNA Official (Epoch {ep_label}) — IoU 0.40:0.05:0.75",
        "  " + "-" * 78,
        f"  RSNA Official : {best_official['rsna_score_official']:.4f} "
        f"(conf={best_official['conf_threshold']:.2f}, scored={best_official['num_scored_images_official']}/{best_official['num_images']})",
        f"  RSNA Pos-Only : {best_pos['rsna_score_pos']:.4f} "
        f"(conf={best_pos['conf_threshold']:.2f}, pos={best_pos['num_positive_images']})",
        f"  At Opt Conf   : F1@50={best_official['f1_50']:.4f} | "
        f"Prec={best_official['precision_50']:.4f} | Rec={best_official['recall_50']:.4f} | "
        f"Neg-FP={best_official['neg_fp_rate']*100:.1f}% ({best_official['num_neg_fp_images']}/{best_official['num_negative_images']})",
        "  " + "-" * 78,
    ]
    return "\n".join(lines)


def print_rsna_epoch_table(
    epoch_display: int,
    max_epochs: int | None,
    best_official: dict[str, Any],
    best_pos: dict[str, Any],
) -> None:
    """Print a compact RSNA metrics table styled to sit cleanly beneath RF-DETR's Val table."""
    ep_label = f"{epoch_display}/{max_epochs}" if max_epochs else str(epoch_display)
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title=f"Val RSNA Official (Epoch {ep_label}) — IoU 0.40:0.05:0.75")
        table.add_column("RSNA Official", justify="right", style="bold cyan")
        table.add_column("Opt Conf", justify="right")
        table.add_column("RSNA Pos-Only", justify="right", style="green")
        table.add_column("F1@50", justify="right")
        table.add_column("Prec@50", justify="right")
        table.add_column("Rec@50", justify="right")
        table.add_column("Neg FP Rate", justify="right", style="yellow")
        table.add_column("Scored Imgs", justify="right")
        table.add_row(
            f"{best_official['rsna_score_official']:.4f}",
            f"{best_official['conf_threshold']:.2f}",
            f"{best_pos['rsna_score_pos']:.4f}",
            f"{best_official['f1_50']:.4f}",
            f"{best_official['precision_50']:.4f}",
            f"{best_official['recall_50']:.4f}",
            f"{best_official['neg_fp_rate'] * 100:.1f}% ({best_official['num_neg_fp_images']}/{best_official['num_negative_images']})",
            f"{best_official['num_scored_images_official']}/{best_official['num_images']}",
        )
        Console().print(table)
    except Exception:
        print(format_rsna_epoch_table(epoch_display, max_epochs, best_official, best_pos), flush=True)


def resolve_eval_state_dict(
    trainer: Any,
    pl_module: Any,
) -> tuple[dict[str, Any] | None, str]:
    """Return ``(state_dict, source)`` matching the weights ``validation_step`` evaluated.

    In RF-DETR >=1.13 (``eval_base_model=False`` default), ``validation_step`` forwards
    through the EMA model managed by ``RFDETREMACallback``, NOT ``pl_module.model``.
    Saving ``pl_module.model`` would therefore create a metric/weights mismatch between
    the EMA validation score and the saved checkpoint.
    """
    tc = getattr(pl_module, "train_config", None)
    eval_base_model = bool(getattr(tc, "eval_base_model", False)) if tc is not None else False

    if not eval_base_model and trainer is not None:
        for cb in getattr(trainer, "callbacks", ()) or ():
            getter = getattr(cb, "get_ema_model_state_dict", None)
            if callable(getter):
                ema_sd = getter()
                if isinstance(ema_sd, dict) and ema_sd:
                    cleaned = {
                        k: (v.detach().cpu() if hasattr(v, "detach") else v)
                        for k, v in ema_sd.items()
                        if k != "_extra_state" and not k.endswith("._extra_state")
                    }
                    return cleaned, "ema"
                break

    model_obj = getattr(pl_module, "model", None)
    if model_obj is None:
        return None, "none"
    raw_model = getattr(model_obj, "_orig_mod", model_obj)
    cleaned = {
        k: (v.detach().cpu() if hasattr(v, "detach") else v)
        for k, v in raw_model.state_dict().items()
        if k != "_extra_state" and not k.endswith("._extra_state")
    }
    return cleaned, "regular"


def build_rsna_eval_callback(
    dataset_dir: Path | str,
    eval_interval: int = 1,
    conf_thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
    box_resize_factor: float = 1.0,
    min_score_keep: float = 0.01,
    max_dets_per_image: int = 50,
    target_label_id: int = 0,
    output_dir: Path | str | None = None,
    model_config: Any = None,
) -> Any:
    """Construct a DDP-safe PyTorch Lightning callback for per-epoch official RSNA metrics.

    When ``output_dir`` is provided, saves ``checkpoint_best_rsna.pth`` whenever
    ``val/rsna_mAP_official`` reaches a new high (using the active validation/EMA weights).
    Lazily imports PyTorch Lightning so pure-Python unit tests run without torch installed.
    """
    import pytorch_lightning as pl
    import torch
    import torch.distributed as dist

    class RSNAEvalCallback(pl.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.dataset_dir = Path(dataset_dir)
            self.eval_interval = max(1, int(eval_interval))
            self.conf_thresholds = tuple(float(c) for c in conf_thresholds)
            self.box_resize_factor = float(box_resize_factor)
            self.min_score_keep = float(min_score_keep)
            self.max_dets_per_image = int(max_dets_per_image)
            self.target_label_id = int(target_label_id)
            self.output_dir = Path(output_dir) if output_dir is not None else None
            self.model_config = model_config

            self._image_ids: list[int] = []
            self._gt_by_image: dict[int, list[list[float]]] = {}
            self._local_preds: dict[int, list[list[float]]] = {}
            # Start at 0.0 so a zero-score Epoch 0 never locks in checkpoint_best_rsna.pth;
            # evaluate.py will cleanly fall back to checkpoint_best_total.pth if RSNA never exceeds 0.
            self._best_rsna_official: float = 0.0
            self._best_rsna_epoch: int = -1

        def _save_best_rsna_checkpoint(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            best_off: dict[str, Any],
        ) -> None:
            if self.output_dir is None:
                return
            state_dict, weight_source = resolve_eval_state_dict(trainer, pl_module)
            if not state_dict:
                return
            mc = self.model_config or getattr(pl_module, "model_config", None)
            mc_dump = mc.model_dump() if hasattr(mc, "model_dump") else {}
            ce_weight = state_dict.get("class_embed.weight")
            if isinstance(ce_weight, torch.Tensor) and ce_weight.ndim == 2:
                mc_dump["num_classes"] = int(ce_weight.shape[0] - 1)
            tc = getattr(pl_module, "train_config", None)
            tc_dump = tc.model_dump() if hasattr(tc, "model_dump") else {}
            args_dict = dict(mc_dump)
            args_dict.update({k: v for k, v in tc_dump.items() if k not in args_dict})
            args_dict["num_classes"] = int(mc_dump.get("num_classes", 1))
            args_dict["class_names"] = ["Lung Opacity"]

            self.output_dir.mkdir(parents=True, exist_ok=True)
            dest = self.output_dir / "checkpoint_best_rsna.pth"
            payload = {
                "model": state_dict,
                "model_config": mc_dump,
                "model_name": str(getattr(mc, "model_name", "RFDETRSmall") or "RFDETRSmall"),
                "args": args_dict,
                "epoch": int(trainer.current_epoch),
                "weight_source": weight_source,
                "rsna_mAP_official": float(best_off["rsna_score_official"]),
                "rsna_best_conf": float(best_off["conf_threshold"]),
            }
            tmp_path = dest.with_suffix(".pth.tmp")
            torch.save(payload, str(tmp_path))
            tmp_path.replace(dest)
            print(
                f"[RSNAEval] Saved new best RSNA checkpoint -> {dest.name} "
                f"(epoch {int(trainer.current_epoch)}, RSNA={best_off['rsna_score_official']:.4f}, "
                f"conf={best_off['conf_threshold']:.2f}, weights={weight_source})",
                flush=True,
            )

        def _should_eval_epoch(self, trainer: pl.Trainer) -> bool:
            if trainer.sanity_checking:
                return False
            epoch = int(trainer.current_epoch)
            max_epochs = trainer.max_epochs
            if isinstance(max_epochs, int) and max_epochs > 0 and epoch >= max_epochs - 1:
                return True
            return (epoch + 1) % self.eval_interval == 0

        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self._image_ids, self._gt_by_image, _ = load_coco_ground_truth(self.dataset_dir, "valid")
            # Restore high-water mark when resuming so a resumed session never overwrites
            # a better checkpoint_best_rsna.pth produced in an earlier Kaggle session.
            if self.output_dir is not None and trainer.is_global_zero:
                existing_best = self.output_dir / "checkpoint_best_rsna.pth"
                if existing_best.is_file() and getattr(trainer, "ckpt_path", None):
                    try:
                        prev = torch.load(str(existing_best), map_location="cpu", weights_only=False)
                        prev_score = prev.get("rsna_mAP_official")
                        if isinstance(prev_score, (int, float)) and math.isfinite(float(prev_score)):
                            self._best_rsna_official = max(self._best_rsna_official, float(prev_score))
                            self._best_rsna_epoch = int(prev.get("epoch", -1))
                    except Exception:
                        pass

        def state_dict(self) -> dict[str, Any]:
            return {
                "best_rsna_official": float(self._best_rsna_official),
                "best_rsna_epoch": int(self._best_rsna_epoch),
            }

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            prev = state_dict.get("best_rsna_official")
            if isinstance(prev, (int, float)) and math.isfinite(float(prev)):
                self._best_rsna_official = float(prev)
            prev_ep = state_dict.get("best_rsna_epoch")
            if isinstance(prev_ep, int):
                self._best_rsna_epoch = prev_ep

        def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self._local_preds.clear()

        def on_validation_batch_end(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            outputs: Any,
            batch: Any,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> None:
            if not self._image_ids or not self._should_eval_epoch(trainer):
                return
            if not isinstance(outputs, dict) or "results" not in outputs or "targets" not in outputs:
                return

            results = outputs["results"]
            targets = outputs["targets"]

            for result, target in zip(results, targets):
                img_id = target.get("image_id")
                if img_id is None:
                    continue
                if isinstance(img_id, torch.Tensor):
                    img_id = int(img_id.detach().cpu().item())
                else:
                    img_id = int(img_id)

                if img_id in self._local_preds:
                    continue

                scores = result.get("scores")
                boxes = result.get("boxes")
                labels = result.get("labels")
                preds: list[list[float]] = []

                if scores is not None and boxes is not None:
                    if isinstance(scores, torch.Tensor):
                        scores_cpu = scores.detach().cpu()
                        boxes_cpu = boxes.detach().cpu()
                        labels_cpu = labels.detach().cpu() if isinstance(labels, torch.Tensor) else None

                        mask = scores_cpu >= self.min_score_keep
                        if labels_cpu is not None:
                            mask = mask & (labels_cpu == self.target_label_id)
                        if bool(mask.any()):
                            kept_scores = scores_cpu[mask]
                            kept_boxes = boxes_cpu[mask]
                            if kept_scores.numel() > self.max_dets_per_image:
                                top_idx = torch.topk(kept_scores, k=self.max_dets_per_image).indices
                                kept_scores = kept_scores[top_idx]
                                kept_boxes = kept_boxes[top_idx]
                            for box_row, score_val in zip(kept_boxes.tolist(), kept_scores.tolist()):
                                preds.append([
                                    float(box_row[0]),
                                    float(box_row[1]),
                                    float(box_row[2]),
                                    float(box_row[3]),
                                    float(score_val),
                                ])
                    else:
                        for idx, (box_row, score_val) in enumerate(zip(boxes, scores)):
                            s = float(score_val)
                            if s < self.min_score_keep:
                                continue
                            if labels is not None and int(labels[idx]) != self.target_label_id:
                                continue
                            preds.append([
                                float(box_row[0]),
                                float(box_row[1]),
                                float(box_row[2]),
                                float(box_row[3]),
                                s,
                            ])
                        preds.sort(key=lambda p: p[4], reverse=True)
                        preds = preds[: self.max_dets_per_image]

                self._local_preds[img_id] = preds

        def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if not self._image_ids or not self._should_eval_epoch(trainer):
                self._local_preds.clear()
                return

            is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
            payload: dict[str, Any] | None = None

            if is_dist:
                gathered: list[dict[int, list[list[float]]] | None] = [None] * dist.get_world_size()
                dist.all_gather_object(gathered, self._local_preds)
                if trainer.is_global_zero:
                    merged: dict[int, list[list[float]]] = {}
                    for shard in gathered:
                        if shard:
                            for iid, pboxes in shard.items():
                                # Deduplicate DistributedSampler padding replicas
                                if iid not in merged:
                                    merged[iid] = pboxes
                    payload = self._compute_payload(merged)
            else:
                payload = self._compute_payload(self._local_preds)

            self._local_preds.clear()
            if not trainer.is_global_zero or not payload:
                return

            log_scalars = payload["log_scalars"]
            for key, val in log_scalars.items():
                if not math.isfinite(val):
                    continue
                pl_module.log(
                    key,
                    float(val),
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(key == "val/rsna_mAP_official"),
                    logger=True,
                    sync_dist=False,
                    rank_zero_only=True,
                )

            best_off = payload["best_official"]
            best_pos = payload["best_pos"]
            max_conf = float(payload.get("max_pred_conf", 0.0))
            improved = (
                best_off["rsna_score_official"] > 0.0
                and best_off["rsna_score_official"] > self._best_rsna_official
            )
            if improved:
                self._best_rsna_official = float(best_off["rsna_score_official"])
                self._best_rsna_epoch = int(trainer.current_epoch)
                self._save_best_rsna_checkpoint(trainer, pl_module, best_off)
            print_rsna_epoch_table(
                epoch_display=int(trainer.current_epoch) + 1,
                max_epochs=trainer.max_epochs if isinstance(trainer.max_epochs, int) else None,
                best_official=best_off,
                best_pos=best_pos,
            )
            min_sweep = min(self.conf_thresholds) if self.conf_thresholds else 0.05
            if best_off["rsna_score_official"] == 0.0 and max_conf < min_sweep:
                print(
                    f"[RSNAEval] Note: max foreground confidence={max_conf:.4f} < min sweep threshold "
                    f"{min_sweep:.2f} (normal in early/smoke epochs with few steps; Val F1 sweep includes conf=0.00).",
                    flush=True,
                )

        def _compute_payload(self, pred_by_image: dict[int, list[list[float]]]) -> dict[str, Any]:
            max_pred_conf = 0.0
            for boxes in pred_by_image.values():
                for b in boxes:
                    if b[4] > max_pred_conf:
                        max_pred_conf = float(b[4])
            sweep = sweep_rsna_thresholds(
                image_ids=self._image_ids,
                gt_by_image=self._gt_by_image,
                pred_by_image=pred_by_image,
                conf_thresholds=self.conf_thresholds,
                box_resize_factor=self.box_resize_factor,
            )
            best_off = sweep["best_official"]
            best_pos = sweep["best_pos"]
            log_scalars = {
                "val/rsna_mAP_official": float(best_off["rsna_score_official"]),
                "val/rsna_best_conf": float(best_off["conf_threshold"]),
                "val/rsna_mAP_pos": float(best_pos["rsna_score_pos"]),
                "val/rsna_best_conf_pos": float(best_pos["conf_threshold"]),
                "val/rsna_mAP_all_tn1": float(best_off["rsna_score_all_tn1"]),
                "val/rsna_neg_fp_rate": float(best_off["neg_fp_rate"]),
                "val/rsna_f1_50": float(best_off["f1_50"]),
                "val/rsna_precision_50": float(best_off["precision_50"]),
                "val/rsna_recall_50": float(best_off["recall_50"]),
            }
            return {
                "best_official": best_off,
                "best_pos": best_pos,
                "log_scalars": log_scalars,
                "max_pred_conf": max_pred_conf,
            }

    return RSNAEvalCallback()

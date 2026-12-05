"""Standalone RSNA Official + COCO evaluator for trained RF-DETR Small checkpoints.

Evaluates a trained checkpoint on ``valid`` or ``test`` splits and produces a rich JSON
report containing:
  1. Official RSNA Pneumonia Detection Challenge metric (IoU 0.40:0.05:0.75, empty-GT
     with >=1 prediction = 0.0 included, empty-GT with 0 predictions excluded).
  2. Auxiliary RSNA metrics: positive-only RSNA mAP, legacy all-image (TN=1.0), per-IoU
     breakdown (0.40..0.75), negative-image FP rate, specificity, sensitivity, F1/Prec/Rec@50.
  3. Standard COCO object detection metrics (mAP@50:95, mAP@50, mAP@75, mAR@100, mAR@500,
     AP_small, AP_medium, AP_large) for direct comparison with published detection papers.
  4. Per-image scores & cached bounding-box predictions for statistical significance tests
     (Wilcoxon, McNemar, Bootstrap CI) and qualitative visualizations.

Methodological rigor:
  - On ``valid``: sweeps confidence thresholds (0.05..0.80) to find optimal operating point.
  - On ``test``: NEVER sweeps thresholds on test; uses ``--conf-threshold`` or automatically
    reads the frozen threshold from ``--from-valid-json``.

Usage:
    python -m new_train.evaluate \\
        --model-dir /kaggle/working/checkpoints/new_train/rfdetr-new-frac25-ssl-s42 \\
        --dataset-dir /kaggle/working/dataset_coco_new_frac25 \\
        --split valid \\
        --output /kaggle/working/eval_new/frac25/rsna_ssl_valid.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from new_train.rsna_metrics import (
    DEFAULT_CONF_THRESHOLDS,
    RSNA_IOU_THRESHOLDS,
    evaluate_rsna_at_threshold,
    load_coco_ground_truth,
    sweep_rsna_thresholds,
)


PREFERRED_CHECKPOINTS_RSNA = (
    "checkpoint_best_rsna.pth",
    "checkpoint_best_total.pth",
    "checkpoint_best_ema.pth",
    "checkpoint_best_regular.pth",
    "checkpoint_final.pth",
    "checkpoint.pth",
    "last.ckpt",
)

PREFERRED_CHECKPOINTS_COCO = (
    "checkpoint_best_total.pth",
    "checkpoint_best_ema.pth",
    "checkpoint_best_rsna.pth",
    "checkpoint_best_regular.pth",
    "checkpoint_final.pth",
    "checkpoint.pth",
    "last.ckpt",
)


def find_checkpoint(model_dir_or_file: Path, preference: str = "rsna") -> Path:
    """Locate the best inference checkpoint in a run directory or return an explicit file."""
    if model_dir_or_file.is_file():
        return model_dir_or_file
    if not model_dir_or_file.is_dir():
        raise FileNotFoundError(f"Model directory or checkpoint not found: {model_dir_or_file}")

    preferred = PREFERRED_CHECKPOINTS_COCO if preference == "coco" else PREFERRED_CHECKPOINTS_RSNA
    for name in preferred:
        candidate = model_dir_or_file / name
        if candidate.is_file():
            return candidate

    candidates = list(model_dir_or_file.glob("checkpoint_*.pth")) + list(model_dir_or_file.glob("*.ckpt"))
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    raise FileNotFoundError(f"No checkpoint file found inside {model_dir_or_file}")


def load_rfdetr_for_inference(checkpoint_path: Path, resolution: int | None = None) -> tuple[Any, Path]:
    """Load an RF-DETR Small checkpoint safely for inference (.pth or Lightning .ckpt)."""
    import torch
    from rfdetr import RFDETRSmall

    load_path = checkpoint_path
    if checkpoint_path.suffix == ".ckpt":
        raw = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if "state_dict" in raw:
            sd = {}
            for k, v in raw["state_dict"].items():
                if k.startswith("model."):
                    new_k = k[len("model.") :]
                    if new_k.startswith("_orig_mod."):
                        new_k = new_k[len("_orig_mod.") :]
                    sd[new_k] = v
            if sd:
                tmp_pth = checkpoint_path.parent / f"_eval_{checkpoint_path.stem}.pth"
                torch.save({"model": sd}, str(tmp_pth))
                load_path = tmp_pth

    # Prefer RFDETR.from_checkpoint when no custom resolution override is given so saved
    # model_config / class_names are restored identically to training.
    if resolution is None:
        try:
            from rfdetr import RFDETR

            if hasattr(RFDETR, "from_checkpoint"):
                model = RFDETR.from_checkpoint(str(load_path), trust_checkpoint=True)
                return model, load_path
        except Exception:
            pass

    kwargs: dict[str, Any] = {"pretrain_weights": str(load_path), "num_classes": 1}
    if resolution is not None:
        kwargs["resolution"] = int(resolution)

    try:
        model = RFDETRSmall(trust_checkpoint=True, **kwargs)
    except TypeError:
        model = RFDETRSmall(**kwargs)
    return model, load_path


def compute_coco_metrics(
    coco_gt_dict: dict[str, Any],
    pred_by_image: dict[int, list[list[float]]],
    category_id: int = 1,
) -> dict[str, float] | None:
    """Compute standard COCO detection metrics using faster_coco_eval or pycocotools."""
    coco_cls = None
    coco_eval_cls = None
    backend = None
    try:
        from faster_coco_eval import COCO, COCOeval_faster

        coco_cls = COCO
        coco_eval_cls = COCOeval_faster
        backend = "faster_coco_eval"
    except ImportError:
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            coco_cls = COCO
            coco_eval_cls = COCOeval
            backend = "pycocotools"
        except ImportError:
            return None

    detections = []
    for img_id, preds in pred_by_image.items():
        for pred in preds:
            x1, y1, x2, y2, score = (float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3]), float(pred[4]))
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            detections.append(
                {
                    "image_id": int(img_id),
                    "category_id": int(category_id),
                    "bbox": [x1, y1, w, h],
                    "score": score,
                }
            )

    if not detections:
        return {
            "backend": backend,
            "map_50_95": 0.0,
            "map_50": 0.0,
            "map_75": 0.0,
            "map_small": 0.0,
            "map_medium": 0.0,
            "map_large": 0.0,
            "mar_1": 0.0,
            "mar_10": 0.0,
            "mar_100": 0.0,
            "mar_500": 0.0,
        }

    with redirect_stdout(io.StringIO()):
        coco_gt = coco_cls()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(detections)

        coco_eval_100 = coco_eval_cls(coco_gt, coco_dt, "bbox")
        coco_eval_100.evaluate()
        coco_eval_100.accumulate()
        coco_eval_100.summarize()
        stats_100 = [float(x) for x in coco_eval_100.stats]

        # Also compute mAR@500 to match RF-DETR's training validation table
        coco_eval_500 = coco_eval_cls(coco_gt, coco_dt, "bbox")
        coco_eval_500.params.maxDets = [1, 10, 500]
        coco_eval_500.evaluate()
        coco_eval_500.accumulate()
        coco_eval_500.summarize()
        stats_500 = [float(x) for x in coco_eval_500.stats]

    def _clean(v: float) -> float:
        return max(0.0, float(v)) if v is not None else 0.0

    return {
        "backend": backend,
        "map_50_95": _clean(stats_100[0]),
        "map_50": _clean(stats_100[1]),
        "map_75": _clean(stats_100[2]),
        "map_small": _clean(stats_100[3]),
        "map_medium": _clean(stats_100[4]),
        "map_large": _clean(stats_100[5]),
        "mar_1": _clean(stats_100[6]),
        "mar_10": _clean(stats_100[7]),
        "mar_100": _clean(stats_100[8]),
        "mar_500": _clean(stats_500[8]),
    }


def extract_foreground_predictions(
    detections: Any,
    target_class_id: int = 0,
    max_dets_per_image: int = 300,
) -> list[list[float]]:
    """Extract foreground ``[x1, y1, x2, y2, score]`` predictions from Supervision Detections.

    IMPORTANT: For a fine-tuned 1-class RF-DETR model (``num_classes=1``), ``class_embed``
    has 2 rows: index ``0`` is the foreground class (``Lung Opacity``) and index ``1`` is
    the no-object / ``__background__`` slot. Calling ``model.predict(..., threshold=float)``
    can return both slots, so we MUST strictly reject ``__background__`` and any class ID
    other than ``target_class_id`` (0).
    """
    preds: list[list[float]] = []
    if not hasattr(detections, "xyxy") or detections.xyxy is None or len(detections.xyxy) == 0:
        return preds

    confs = detections.confidence
    class_ids = getattr(detections, "class_id", None)
    data_map = getattr(detections, "data", None)
    class_names = data_map.get("class_name") if isinstance(data_map, dict) else None

    for i, (box, conf) in enumerate(zip(detections.xyxy, confs)):
        if class_names is not None and i < len(class_names):
            cname = str(class_names[i])
            if cname == "__background__":
                continue
        if class_ids is not None and int(class_ids[i]) != target_class_id:
            continue
        vals = box.tolist() if hasattr(box, "tolist") else list(box)
        score = conf.item() if hasattr(conf, "item") else float(conf)
        preds.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(score)])

    preds.sort(key=lambda p: p[4], reverse=True)
    return preds[:max_dets_per_image]


def run_inference_on_split(
    model: Any,
    dataset_dir: Path,
    split: str,
    coco: dict[str, Any],
    min_threshold: float = 0.001,
    max_dets_per_image: int = 300,
    max_images: int | None = None,
) -> tuple[list[int], dict[int, list[list[float]]], float]:
    """Run inference over a COCO split and return (image_ids, pred_by_image, elapsed_sec)."""
    from PIL import Image

    images = coco.get("images", [])
    if max_images is not None and max_images > 0:
        images = images[:max_images]

    split_dir = dataset_dir / split
    image_ids: list[int] = []
    pred_by_image: dict[int, list[list[float]]] = {}
    total_dets = 0
    max_conf = 0.0

    t0 = time.monotonic()
    total = len(images)
    for idx, img_info in enumerate(images, start=1):
        img_id = int(img_info["id"])
        image_ids.append(img_id)
        img_path = split_dir / img_info["file_name"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            detections = model.predict(rgb, threshold=min_threshold)

        preds = extract_foreground_predictions(
            detections,
            target_class_id=0,
            max_dets_per_image=max_dets_per_image,
        )
        total_dets += len(preds)
        if preds and preds[0][4] > max_conf:
            max_conf = preds[0][4]
        pred_by_image[img_id] = preds

        if idx == 1 or idx % 250 == 0 or idx == total:
            elapsed = time.monotonic() - t0
            rate = idx / max(elapsed, 1e-6)
            print(f"[evaluate] {split}: {idx}/{total} images ({rate:.1f} img/s)", flush=True)

    print(
        f"[evaluate] Collected {total_dets} foreground detections across {total} images "
        f"(min_thr={min_threshold}, max_conf={max_conf:.4f})",
        flush=True,
    )
    return image_ids, pred_by_image, time.monotonic() - t0


def _resolve_test_threshold(args: argparse.Namespace) -> tuple[float, str]:
    """Resolve frozen confidence threshold for test evaluation (never tuned on test)."""
    if args.conf_threshold is not None:
        return float(args.conf_threshold), "cli:--conf-threshold"
    if args.from_valid_json is not None and args.from_valid_json.is_file():
        data = json.loads(args.from_valid_json.read_text(encoding="utf-8"))
        summary = data.get("summary", {})
        if "conf_threshold" in summary:
            return float(summary["conf_threshold"]), f"valid_json:{args.from_valid_json}"
    raise ValueError(
        "When evaluating on --split test, you MUST supply a frozen confidence threshold "
        "from validation via --from-valid-json <valid.json> or --conf-threshold <float>. "
        "Threshold tuning on the test split is strictly prohibited."
    )


def _print_eval_report(payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    coco = payload.get("coco") or {}
    print("\n" + "=" * 76, flush=True)
    print(f"  RSNA + COCO Evaluation Report — {payload['mode']} | split={payload['split']}", flush=True)
    print("=" * 76, flush=True)
    print(f"  Checkpoint           : {payload['checkpoint']}", flush=True)
    print(f"  Threshold source     : {payload['threshold_source']} (conf={summary['conf_threshold']:.2f})", flush=True)
    print(f"  Images evaluated     : {summary['num_images']} ({summary['num_positive_images']} pos, {summary['num_negative_images']} neg)", flush=True)
    print(f"  Inference speed      : {payload['inference_fps']:.1f} img/s ({payload['inference_seconds']:.1f}s)", flush=True)
    print("-" * 76, flush=True)
    print(f"  [PRIMARY] RSNA Official mAP@[0.40:0.75] : {summary['rsna_score_official']:.4f}", flush=True)
    print(f"            RSNA Positive-Only            : {summary['rsna_score_pos']:.4f}", flush=True)
    print(f"            RSNA All-Image (legacy TN=1)  : {summary['rsna_score_all_tn1']:.4f}", flush=True)
    print(f"            Box F1 / Prec / Rec (@IoU 50) : {summary['f1_50']:.4f} / {summary['precision_50']:.4f} / {summary['recall_50']:.4f}", flush=True)
    print(f"            Negative FP Rate / Specificity: {summary['neg_fp_rate']*100:.2f}% / {summary['specificity']*100:.2f}%", flush=True)
    if coco:
        print("-" * 76, flush=True)
        print(f"  [COCO]    mAP@50:95 / mAP@50 / mAP@75   : {coco['map_50_95']:.4f} / {coco['map_50']:.4f} / {coco['map_75']:.4f}", flush=True)
        print(f"            mAR@100 / mAR@500             : {coco['mar_100']:.4f} / {coco['mar_500']:.4f}", flush=True)
    print("=" * 76 + "\n", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone RSNA Official + COCO evaluator for RF-DETR")
    parser.add_argument("--model-dir", type=Path, required=True, help="Run output dir or explicit checkpoint file")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Prepared COCO dataset directory")
    parser.add_argument("--split", type=str, choices=("valid", "test"), default="valid", help="Split to evaluate")
    parser.add_argument("--mode", type=str, default=None, help="Mode label (baseline/ssl/supervised); auto-inferred if omitted")
    parser.add_argument("--resolution", type=int, default=None, help="Optional override inference resolution")
    parser.add_argument("--conf-threshold", type=float, default=None, help="Fixed confidence threshold (required on test if --from-valid-json not set)")
    parser.add_argument("--from-valid-json", type=Path, default=None, help="Load frozen best confidence threshold from valid evaluation JSON")
    parser.add_argument("--box-resize-factor", type=float, default=1.0, help="Optional box resize factor (default 1.0)")
    parser.add_argument("--min-threshold", type=float, default=0.001, help="Low inference threshold for full COCO + sweep")
    parser.add_argument(
        "--checkpoint-preference",
        type=str,
        choices=("rsna", "coco"),
        default="rsna",
        help="Preferred best checkpoint when given a directory: 'rsna' (checkpoint_best_rsna.pth) or 'coco' (checkpoint_best_total.pth)",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap for quick debugging")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--save-predictions", action="store_true", help="Also save top predictions per image for fast visualization")
    return parser.parse_args(argv)


def _infer_mode_label(model_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    run_cfg_path = (model_dir if model_dir.is_dir() else model_dir.parent) / "run_config.json"
    if run_cfg_path.is_file():
        try:
            data = json.loads(run_cfg_path.read_text(encoding="utf-8"))
            if data.get("mode"):
                return str(data["mode"])
        except Exception:
            pass
    name = model_dir.name.lower()
    for candidate in ("supervised", "ssl", "baseline"):
        if candidate in name:
            return candidate
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ckpt_path = find_checkpoint(args.model_dir, preference=args.checkpoint_preference)
    mode_label = _infer_mode_label(args.model_dir, args.mode)

    all_image_ids, gt_by_image, coco = load_coco_ground_truth(args.dataset_dir, args.split)
    model, loaded_path = load_rfdetr_for_inference(ckpt_path, resolution=args.resolution)

    print(
        f"[evaluate] Running {args.split} inference for mode={mode_label} using {ckpt_path.name}...",
        flush=True,
    )
    eval_image_ids, pred_by_image, elapsed_sec = run_inference_on_split(
        model=model,
        dataset_dir=args.dataset_dir,
        split=args.split,
        coco=coco,
        min_threshold=float(args.min_threshold),
        max_images=args.max_images,
    )

    # Filter COCO GT dict if --max-images was used
    if args.max_images is not None and args.max_images > 0:
        kept_set = set(eval_image_ids)
        coco_for_eval = {
            **coco,
            "images": [img for img in coco["images"] if int(img["id"]) in kept_set],
            "annotations": [ann for ann in coco["annotations"] if int(ann["image_id"]) in kept_set],
        }
    else:
        coco_for_eval = coco

    coco_metrics = compute_coco_metrics(coco_for_eval, pred_by_image)

    sweep_info: dict[str, Any] | None = None
    if args.split == "valid" and args.conf_threshold is None:
        sweep_info = sweep_rsna_thresholds(
            image_ids=eval_image_ids,
            gt_by_image=gt_by_image,
            pred_by_image=pred_by_image,
            conf_thresholds=DEFAULT_CONF_THRESHOLDS,
            iou_thresholds=RSNA_IOU_THRESHOLDS,
            box_resize_factor=float(args.box_resize_factor),
        )
        chosen_conf = float(sweep_info["best_official"]["conf_threshold"])
        threshold_source = "valid_sweep:best_rsna_official"
    elif args.split == "test":
        chosen_conf, threshold_source = _resolve_test_threshold(args)
    else:
        chosen_conf = float(args.conf_threshold)
        threshold_source = "cli:--conf-threshold"

    primary_eval = evaluate_rsna_at_threshold(
        image_ids=eval_image_ids,
        gt_by_image=gt_by_image,
        pred_by_image=pred_by_image,
        conf_threshold=chosen_conf,
        iou_thresholds=RSNA_IOU_THRESHOLDS,
        box_resize_factor=float(args.box_resize_factor),
        include_per_image=True,
    )

    payload: dict[str, Any] = {
        "mode": mode_label,
        "split": args.split,
        "model_dir": str(args.model_dir.resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "loaded_weights": str(loaded_path.resolve()),
        "dataset_dir": str(args.dataset_dir.resolve()),
        "threshold_source": threshold_source,
        "inference_seconds": round(float(elapsed_sec), 2),
        "inference_fps": round(len(eval_image_ids) / max(elapsed_sec, 1e-6), 2),
        "summary": primary_eval["summary"],
        "coco": coco_metrics,
        "per_image": primary_eval["per_image"],
    }

    if sweep_info is not None:
        payload["best_pos"] = sweep_info["best_pos"]
        payload["best_f1"] = sweep_info["best_f1"]
        payload["threshold_sweep"] = sweep_info["sweep"]

    if args.save_predictions:
        # Keep predictions >= 0.05 (max 20/image) so visualize.py can render boxes without re-running GPU inference
        payload["predictions"] = {
            str(iid): [p for p in preds if p[4] >= 0.05][:20]
            for iid, preds in pred_by_image.items()
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)

    _print_eval_report(payload)
    print(f"[evaluate] Saved report to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[new_train.evaluate] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

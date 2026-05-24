"""
visualize.py - Visualization suite for RF-DETR pneumonia experiments.

Supports the current experiment layout:
  - SSL domain-adapted RF-DETR
  - Baseline original RF-DETR
  - Supervised-backbone RF-DETR

The script is intentionally tolerant of partial runs. If only one mode has
finished, it still creates per-mode figures and skips only cross-mode charts.
When all modes for a fraction are available, rerun this script in the same
output directory to refresh comparisons and cross-fraction tracking.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


MODE_INFO = {
    "ssl": {
        "label": "SSL Domain-Adapted",
        "short": "SSL",
        "color": "#2E86DE",
    },
    "baseline": {
        "label": "Baseline Original RF-DETR",
        "short": "Original",
        "color": "#F39C12",
    },
    "supervised": {
        "label": "Baseline Supervised RF-DETR",
        "short": "Supervised",
        "color": "#9B59B6",
    },
}

GT_COLOR = "#2ECC71"
PRED_COLOR = "#E74C3C"
FN_COLOR = "#E67E22"
TN_COLOR = "#95A5A6"
BG_COLOR = "#111827"
AX_BG = "#1F2937"
TEXT_COLOR = "#E5E7EB"
EVAL_DIR_OVERRIDE: Path | None = None

plt.rcParams.update(
    {
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": AX_BG,
        "axes.edgecolor": "#4B5563",
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "legend.facecolor": AX_BG,
        "legend.edgecolor": "#4B5563",
        "grid.color": "#374151",
        "font.family": "sans-serif",
        "font.size": 11,
    }
)


def _slug(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("-", "_")
    )


def _load_json(path: Path) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _load_coco(dataset_dir: str, split: str = "valid") -> dict | None:
    ann_path = Path(dataset_dir) / split / "_annotations.coco.json"
    if not ann_path.exists():
        print(f"  [Skip] COCO annotations not found: {ann_path}")
        return None
    return _load_json(ann_path)


def _gt_map(coco: dict) -> dict[int, list[list[float]]]:
    img_anns: dict[int, list[list[float]]] = {}
    for ann in coco.get("annotations", []):
        x, y, w, h = ann["bbox"]
        img_anns.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])
    return img_anns


def _find_inference_checkpoint(model_dir: str | None) -> Path | None:
    if not model_dir:
        return None
    run_path = Path(model_dir)
    if not run_path.exists():
        return None

    preferred = [
        "checkpoint_best_total.pth",
        "checkpoint_best_ema.pth",
        "checkpoint_best_regular.pth",
        "checkpoint_final.pth",
        "checkpoint.pth",
        "last.ckpt",
    ]
    for name in preferred:
        candidate = run_path / name
        if candidate.exists():
            return candidate

    candidates = []
    candidates.extend(run_path.glob("checkpoint_*.pth"))
    candidates.extend(run_path.glob("checkpoint_*.ckpt"))
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _find_metrics_csv(run_dir: str | None) -> Path | None:
    if not run_dir:
        return None
    run_path = Path(run_dir)
    if not run_path.exists():
        return None
    for pattern in ("**/metrics.csv", "lightning_logs/**/metrics.csv", "csv_logs/**/metrics.csv"):
        found = list(run_path.glob(pattern))
        if found:
            return found[0]
    return None


def _find_wandb_history(run_dir: str | None) -> Path | None:
    if not run_dir:
        return None
    run_path = Path(run_dir)
    if not run_path.exists():
        return None
    patterns = (
        "wandb/run-*/files/wandb-history.jsonl",
        "wandb/latest-run/files/wandb-history.jsonl",
        "**/wandb-history.jsonl",
    )
    for pattern in patterns:
        found = list(run_path.glob(pattern))
        if found:
            return found[0]
    return None


def _active_modes(args) -> list[dict]:
    candidates = [
        ("ssl", args.ssl_dir),
        ("baseline", args.baseline_dir),
        ("supervised", args.supervised_dir),
    ]
    modes = []
    for key, model_dir in candidates:
        info = dict(MODE_INFO[key])
        info["key"] = key
        info["dir"] = model_dir
        info["checkpoint"] = _find_inference_checkpoint(model_dir)
        info["metrics"] = _extract_best_metrics(model_dir, key)
        if model_dir or info["metrics"]:
            modes.append(info)
    return modes


def _mode_from_run_name(run_dir: str | None) -> str | None:
    if not run_dir:
        return None
    name = Path(run_dir).name.lower()
    if "supervised" in name:
        return "supervised"
    if "baseline" in name:
        return "baseline"
    if "ssl" in name:
        return "ssl"
    return None


def _eval_json_path(mode: str, split: str = "valid") -> Path | None:
    if EVAL_DIR_OVERRIDE is None:
        return None
    path = EVAL_DIR_OVERRIDE / f"rsna_{mode}_{split}.json"
    return path if path.exists() else None


def _metrics_from_eval_json(mode: str) -> dict | None:
    path = _eval_json_path(mode, "valid")
    if path is None:
        return None
    data = _load_json(path)
    if not data:
        return None

    summary = data.get("summary", data)
    pos_summary = data.get("positive_best", {}).get("summary", summary)
    coco = data.get("coco", summary.get("coco", {})) or {}
    return {
        "metric_source": "rsna_standalone",
        "val_map_50_95": float(coco.get("map_50_95", summary.get("coco_map_50_95", 0)) or 0),
        "val_map_50": float(coco.get("map_50", summary.get("coco_map_50", 0)) or 0),
        "val_map_75": float(coco.get("map_75", summary.get("coco_map_75", 0)) or 0),
        "val_mar": float(coco.get("mar_500", summary.get("coco_mar_500", 0)) or 0),
        "val_f1": float(coco.get("f1", summary.get("coco_f1", 0)) or 0),
        "val_precision": float(coco.get("precision", summary.get("coco_precision", 0)) or 0),
        "val_recall": float(coco.get("recall", summary.get("coco_recall", 0)) or 0),
        "rsna_pos": float(pos_summary.get("rsna_score_pos", summary.get("rsna_score_pos", 0)) or 0),
        "rsna_all": float(summary.get("rsna_score", 0) or 0),
        "rsna_neg": float(summary.get("rsna_score_neg", 0) or 0),
        "best_conf": float(summary.get("best_conf_threshold", 0) or 0),
        "best_conf_pos": float(
            summary.get(
                "best_conf_threshold_pos",
                pos_summary.get("best_conf_threshold", 0),
            )
            or 0
        ),
        "num_images": int(summary.get("num_images", 0) or 0),
        "num_positive_images": int(summary.get("num_positive_images", 0) or 0),
        "num_negative_images": int(summary.get("num_negative_images", 0) or 0),
        "eval_json": str(path),
    }


def _metrics_from_csv(run_dir: str | None) -> dict | None:
    csv_path = _find_metrics_csv(run_dir)
    if csv_path is None:
        return None

    best = None
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    score_key = "val/rsna_mAP_pos" if row.get("val/rsna_mAP_pos") else "val/mAP_50_95"
                    if not row.get(score_key):
                        continue
                    score = float(row.get(score_key, 0) or 0)
                    if best is None or score >= best.get("_score", -1):
                        best = {
                            "_score": score,
                            "metric_source": "lightning_csv",
                            "val_map_50_95": float(row.get("val/mAP_50_95", 0) or 0),
                            "val_map_50": float(row.get("val/mAP_50", 0) or 0),
                            "val_f1": float(row.get("val/F1", 0) or 0),
                            "val_precision": float(row.get("val/precision", 0) or 0),
                            "val_recall": float(row.get("val/recall", 0) or 0),
                            "rsna_pos": float(row.get("val/rsna_mAP_pos", 0) or 0),
                            "rsna_all": float(row.get("val/rsna_mAP_all", 0) or 0),
                            "metrics_csv": str(csv_path),
                        }
                except ValueError:
                    continue
    except Exception:
        return None

    if best:
        best.pop("_score", None)
    return best


def _extract_best_metrics(run_dir: str | None, mode: str | None = None) -> dict | None:
    mode = mode or _mode_from_run_name(run_dir)
    eval_metrics = _metrics_from_eval_json(mode) if mode else None
    csv_metrics = _metrics_from_csv(run_dir)

    if eval_metrics and csv_metrics:
        merged = dict(csv_metrics)
        merged.update(eval_metrics)
        return merged
    return eval_metrics or csv_metrics


def _read_history_rows(run_dir: str | None) -> list[dict]:
    rows: list[dict] = []
    csv_path = _find_metrics_csv(run_dir)
    if csv_path:
        try:
            with open(csv_path, newline="") as f:
                rows.extend(list(csv.DictReader(f)))
        except Exception:
            pass

    hist_path = _find_wandb_history(run_dir)
    if hist_path:
        try:
            with open(hist_path) as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass
    return rows


def _series(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for idx, row in enumerate(rows):
        val = row.get(key)
        if val in (None, ""):
            continue
        try:
            y = float(val)
        except (TypeError, ValueError):
            continue
        x_raw = row.get("epoch", row.get("trainer/global_step", idx))
        try:
            x = float(x_raw)
        except (TypeError, ValueError):
            x = float(idx)
        xs.append(x)
        ys.append(y)
    return xs, ys


def _load_rfdetr_model(model_dir: str | None):
    ckpt = _find_inference_checkpoint(model_dir)
    if ckpt is None:
        return None, None

    try:
        import torch
        from rfdetr import RFDETRSmall

        load_path = str(ckpt)
        if ckpt.suffix == ".ckpt":
            raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            if "state_dict" in raw:
                sd = {}
                for k, v in raw["state_dict"].items():
                    new_k = k.replace("model.", "", 1) if k.startswith("model.") else k
                    sd[new_k] = v
                tmp_pth = Path(model_dir) / f"_viz_{ckpt.stem}.pth"
                torch.save({"model": sd}, tmp_pth)
                load_path = str(tmp_pth)
                print(f"  [Viz] Converted .ckpt -> .pth from: {ckpt.name}")
        model = RFDETRSmall(pretrain_weights=load_path, num_classes=1)
        return model, ckpt
    except Exception as exc:
        print(f"  [Skip] Could not load model from {model_dir}: {exc}")
        return None, ckpt


def compute_iou(box_pred, box_gt) -> float:
    x1 = max(box_pred[0], box_gt[0])
    y1 = max(box_pred[1], box_gt[1])
    x2 = min(box_pred[2], box_gt[2])
    y2 = min(box_pred[3], box_gt[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_pred = max(0, box_pred[2] - box_pred[0]) * max(0, box_pred[3] - box_pred[1])
    area_gt = max(0, box_gt[2] - box_gt[0]) * max(0, box_gt[3] - box_gt[1])
    union = area_pred + area_gt - inter
    return inter / union if union > 0 else 0.0


def _predict_boxes(model, img: Image.Image, threshold: float) -> list[list[float]]:
    detections = model.predict(img, threshold=threshold)
    preds = []
    if hasattr(detections, "xyxy") and len(detections.xyxy) > 0:
        for box, conf in zip(detections.xyxy, detections.confidence):
            values = box.tolist() if hasattr(box, "tolist") else list(box)
            score = conf.item() if hasattr(conf, "item") else float(conf)
            preds.append([float(values[0]), float(values[1]), float(values[2]), float(values[3]), score])
    return preds


def _classify_case(preds: list[list[float]], gts: list[list[float]], iou_thr: float = 0.4) -> str:
    if not gts and not preds:
        return "true_negative"
    if not gts and preds:
        return "false_positive"
    if gts and not preds:
        return "false_negative"
    matched = any(compute_iou(pred[:4], gt) >= iou_thr for pred in preds for gt in gts)
    return "true_positive" if matched else "false_negative"


def _draw_gt_and_preds(ax, img, gts, preds, pred_color=PRED_COLOR) -> None:
    ax.imshow(img, cmap="gray")
    for gt in gts:
        x1, y1, x2, y2 = gt
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor=GT_COLOR,
                facecolor="none",
                linestyle="--",
            )
        )
    for pred in preds:
        x1, y1, x2, y2, conf = pred
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor=pred_color,
                facecolor="none",
            )
        )
        ax.text(
            x1,
            max(0, y1 - 8),
            f"{conf:.2f}",
            fontsize=8,
            color=pred_color,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1),
        )
    ax.axis("off")


def visualize_dataset_samples(dataset_dir: str, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        coco = _load_coco(dataset_dir, split)
        if not coco:
            continue

        img_anns = _gt_map(coco)
        positives = [img for img in coco["images"] if img["id"] in img_anns]
        negatives = [img for img in coco["images"] if img["id"] not in img_anns]
        samples = positives[:3] + negatives[:1]
        if not samples:
            continue

        fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples), 5))
        if len(samples) == 1:
            axes = [axes]
        fig.suptitle(
            f"Dataset {split.upper()}: {len(coco['images'])} images, "
            f"{len(coco['annotations'])} boxes",
            fontsize=14,
            fontweight="bold",
        )

        for ax, img_info in zip(axes, samples):
            img_path = Path(dataset_dir) / split / img_info["file_name"]
            if img_path.exists():
                img = Image.open(img_path).convert("RGB")
                gts = img_anns.get(img_info["id"], [])
                _draw_gt_and_preds(ax, img, gts, [], PRED_COLOR)
                label = "Positive" if gts else "Negative"
                ax.set_title(label, color=GT_COLOR if gts else TN_COLOR)
            else:
                ax.text(0.5, 0.5, "Image not found", ha="center", va="center")
                ax.axis("off")

        plt.tight_layout()
        save_path = out / f"dataset_samples_{split}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Viz] Saved: {save_path}")


def visualize_data_distribution(dataset_dir: str, fraction: int, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    pos_counts, neg_counts = [], []
    for split in splits:
        coco = _load_coco(dataset_dir, split)
        if not coco:
            pos_counts.append(0)
            neg_counts.append(0)
            continue
        ids_with_box = {ann["image_id"] for ann in coco.get("annotations", [])}
        pos = len(ids_with_box)
        neg = len(coco.get("images", [])) - pos
        pos_counts.append(pos)
        neg_counts.append(neg)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Dataset Distribution - Fraction {fraction}%", fontsize=16, fontweight="bold")

    x = np.arange(len(splits))
    axes[0].bar(x, pos_counts, color="#E53935", label="Positive")
    axes[0].bar(x, neg_counts, bottom=pos_counts, color="#43A047", label="Negative")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.capitalize() for s in splits])
    axes[0].set_ylabel("Images")
    axes[0].set_title("Split Composition")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    for i, (p, n) in enumerate(zip(pos_counts, neg_counts)):
        if p:
            axes[0].text(i, p / 2, str(p), ha="center", va="center", fontweight="bold")
        if n:
            axes[0].text(i, p + n / 2, str(n), ha="center", va="center", fontweight="bold")

    total_pos = sum(pos_counts)
    total_neg = sum(neg_counts)
    if total_pos + total_neg:
        axes[1].pie(
            [total_pos, total_neg],
            labels=[f"Positive\n{total_pos}", f"Negative\n{total_neg}"],
            colors=["#E53935", "#43A047"],
            autopct="%1.1f%%",
            startangle=90,
        )
        axes[1].set_title("Overall Composition")

    plt.tight_layout()
    save_path = out / f"data_distribution_frac{fraction}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def visualize_detections(
    dataset_dir: str,
    mode: dict,
    output_dir: str,
    threshold: float = 0.3,
    max_scan: int = 300,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, ckpt = _load_rfdetr_model(mode.get("dir"))
    if model is None:
        print(f"  [Skip] No usable checkpoint for {mode['label']}")
        return
    print(f"  [Viz] Loaded {mode['label']} from: {ckpt.name if ckpt else 'unknown'}")

    coco = _load_coco(dataset_dir, "valid")
    if not coco:
        return
    img_anns = _gt_map(coco)
    ordered = [img for img in coco["images"] if img["id"] in img_anns]
    ordered += [img for img in coco["images"] if img["id"] not in img_anns]

    buckets = {"true_positive": [], "false_positive": [], "false_negative": []}
    for img_info in ordered[:max_scan]:
        img_path = Path(dataset_dir) / "valid" / img_info["file_name"]
        if not img_path.exists():
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            gts = img_anns.get(img_info["id"], [])
            preds = _predict_boxes(model, img, threshold)
        except Exception:
            continue
        case = _classify_case(preds, gts)
        if case in buckets and len(buckets[case]) < 3:
            buckets[case].append((img_info, img, gts, preds))
        if all(len(v) >= 3 for v in buckets.values()):
            break

    rows = [(name, items) for name, items in buckets.items() if items]
    if not rows:
        print(f"  [Skip] No detection samples found for {mode['label']}")
        return

    n_rows = len(rows)
    n_cols = max(len(items) for _, items in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.8 * n_rows))
    axes = np.array(axes, dtype=object).reshape(n_rows, n_cols)
    fig.suptitle(
        f"Detection Cases - {mode['label']} (threshold={threshold:.2f})",
        fontsize=16,
        fontweight="bold",
    )

    row_titles = {
        "true_positive": "Matched positive",
        "false_positive": "False positive on negative image",
        "false_negative": "Missed or badly localized positive",
    }
    for row_idx, (case_name, items) in enumerate(rows):
        for col_idx in range(n_cols):
            ax = axes[row_idx][col_idx]
            if col_idx >= len(items):
                ax.axis("off")
                continue
            _, img, gts, preds = items[col_idx]
            _draw_gt_and_preds(ax, img, gts, preds, mode["color"])
            if col_idx == 0:
                ax.set_ylabel(row_titles[case_name], fontsize=11, fontweight="bold")

    legend = [
        patches.Patch(edgecolor=GT_COLOR, facecolor="none", label="GT"),
        patches.Patch(edgecolor=mode["color"], facecolor="none", label="Prediction"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2)
    plt.tight_layout()
    save_path = out / f"detections_{mode['key']}.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def visualize_side_by_side(
    dataset_dir: str,
    modes: list[dict],
    output_dir: str,
    threshold: float = 0.3,
    max_samples: int = 5,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded = []
    for mode in modes:
        model, ckpt = _load_rfdetr_model(mode.get("dir"))
        if model is not None:
            loaded.append((mode, model))
    if len(loaded) < 2:
        print("  [Skip] Need at least two models for side-by-side comparison")
        return

    coco = _load_coco(dataset_dir, "valid")
    if not coco:
        return
    img_anns = _gt_map(coco)
    samples = [img for img in coco["images"] if img["id"] in img_anns][:max_samples]
    if not samples:
        print("  [Skip] No positive validation images for side-by-side comparison")
        return

    n_cols = 1 + len(loaded)
    fig, axes = plt.subplots(len(samples), n_cols, figsize=(4.6 * n_cols, 4.6 * len(samples)))
    axes = np.array(axes, dtype=object).reshape(len(samples), n_cols)
    fig.suptitle("Side-by-Side Detection Comparison", fontsize=18, fontweight="bold")

    col_titles = ["Ground Truth"] + [mode["short"] for mode, _ in loaded]
    col_colors = [GT_COLOR] + [mode["color"] for mode, _ in loaded]
    for col, (title, color) in enumerate(zip(col_titles, col_colors)):
        axes[0][col].set_title(title, fontsize=13, fontweight="bold", color=color)

    for row_idx, img_info in enumerate(samples):
        img_path = Path(dataset_dir) / "valid" / img_info["file_name"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        gts = img_anns.get(img_info["id"], [])
        _draw_gt_and_preds(axes[row_idx][0], img, gts, [], PRED_COLOR)
        for col_idx, (mode, model) in enumerate(loaded, start=1):
            try:
                preds = _predict_boxes(model, img, threshold)
            except Exception:
                preds = []
            _draw_gt_and_preds(axes[row_idx][col_idx], img, gts, preds, mode["color"])

    plt.tight_layout()
    save_path = out / "side_by_side_comparison.png"
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def visualize_metric_comparison(modes: list[dict], fraction: int, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = [m for m in modes if m.get("metrics")]
    if len(modes) < 1:
        print("  [Skip] No metrics available for comparison")
        return

    metric_specs = [
        ("RSNA positive-only", "rsna_pos"),
        ("RSNA all-image", "rsna_all"),
        ("COCO val mAP 50:95", "val_map_50_95"),
        ("COCO val F1", "val_f1"),
    ]
    labels = [m["short"] for m in modes]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, len(metric_specs), figsize=(5 * len(metric_specs), 5.5))
    if len(metric_specs) == 1:
        axes = [axes]
    fig.suptitle(f"Model Metrics - Fraction {fraction}%", fontsize=16, fontweight="bold")

    for ax, (title, key) in zip(axes, metric_specs):
        values = []
        for mode in modes:
            try:
                values.append(float(mode["metrics"].get(key, np.nan)))
            except (TypeError, ValueError):
                values.append(np.nan)
        colors = [m["color"] for m in modes]
        bars = ax.bar(x, [0 if np.isnan(v) else v for v in values], color=colors, alpha=0.9)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylim(0, max(0.05, min(1.0, np.nanmax(values) * 1.25 if not np.all(np.isnan(values)) else 0.1)))
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ax.get_ylim()[1] * 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    save_path = out / f"metrics_comparison_frac{fraction}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def visualize_training_curves(modes: list[dict], fraction: int, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    curve_specs = [
        ("Train Loss", "train/loss"),
        ("COCO Validation mAP 50:95", "val/mAP_50_95"),
        ("RSNA Validation mAP Positive", "val/rsna_mAP_pos"),
        ("Train Epoch Time (sec)", "time/train_epoch_sec"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    fig.suptitle(f"Training Curves - Fraction {fraction}%", fontsize=16, fontweight="bold")

    any_plotted = False
    for mode in modes:
        rows = _read_history_rows(mode.get("dir"))
        for ax, (title, key) in zip(axes, curve_specs):
            xs, ys = _series(rows, key)
            if ys:
                ax.plot(xs, ys, linewidth=2, label=mode["short"], color=mode["color"])
                any_plotted = True
            elif key == "val/rsna_mAP_pos" and mode.get("metrics", {}).get("rsna_pos") is not None:
                # Standalone RSNA eval is not a curve, but this marker keeps the
                # final validation result visible when per-epoch RSNA logging is off.
                train_xs, _ = _series(rows, "train/loss")
                x_marker = max(train_xs) if train_xs else 0
                ax.scatter(
                    [x_marker + 1],
                    [mode["metrics"]["rsna_pos"]],
                    marker="*",
                    s=130,
                    label=f"{mode['short']} final RSNA",
                    color=mode["color"],
                )
                any_plotted = True

    if not any_plotted:
        plt.close(fig)
        print("  [Skip] Training metrics history not found")
        return

    for ax, (title, _) in zip(axes, curve_specs):
        ax.set_title(title)
        ax.set_xlabel("Epoch / step")
        ax.grid(alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels)

    plt.tight_layout()
    save_path = out / f"training_curves_frac{fraction}.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def visualize_error_profile(modes: list[dict], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in modes:
        path = _eval_json_path(mode["key"], "valid")
        data = _load_json(path) if path else None
        if not data:
            continue
        per_image = data.get("positive_best", {}).get("per_image", data.get("per_image", {}))
        counts = {
            "matched_positive": 0,
            "missed_positive": 0,
            "true_negative": 0,
            "false_positive": 0,
        }
        for item in per_image.values():
            has_gt = item.get("has_gt", False)
            num_pred = item.get("num_predictions", 0)
            score = item.get("rsna_score", 0)
            if has_gt and score > 0:
                counts["matched_positive"] += 1
            elif has_gt:
                counts["missed_positive"] += 1
            elif num_pred > 0:
                counts["false_positive"] += 1
            else:
                counts["true_negative"] += 1
        rows.append((mode, counts))

    if not rows:
        print("  [Skip] RSNA per-image error profile not available")
        return

    labels = [mode["short"] for mode, _ in rows]
    keys = ["matched_positive", "missed_positive", "true_negative", "false_positive"]
    colors = [GT_COLOR, FN_COLOR, TN_COLOR, PRED_COLOR]
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))

    fig, ax = plt.subplots(figsize=(11, 6))
    for key, color in zip(keys, colors):
        vals = np.array([counts[key] for _, counts in rows])
        ax.bar(x, vals, bottom=bottom, label=key.replace("_", " ").title(), color=color)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Images")
    ax.set_title("RSNA Validation Error Profile")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_path = out / "rsna_error_profile_valid.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Viz] Saved: {save_path}")


def save_metrics_json(modes: list[dict], fraction: int, output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "fraction": fraction,
        "models": {mode["key"]: mode.get("metrics") or {} for mode in modes},
    }
    # Backward-compatible keys for older notebooks.
    for mode in modes:
        payload[mode["key"]] = mode.get("metrics") or {}
    path = out / f"metrics_frac{fraction}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  [Viz] Saved: {path}")
    return path


def print_summary_table(modes: list[dict], fraction: int, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = [m for m in modes if m.get("metrics")]

    lines = []
    lines.append("\n" + "=" * 88 + "\n")
    lines.append(f"  RF-DETR Results - Data Fraction: {fraction}%\n")
    lines.append("=" * 88 + "\n")
    if not modes:
        lines.append("  Metrics not available yet. Run Phase 3 RSNA evaluation first.\n")
    else:
        header = f"  {'Metric':<26}" + "".join(f"{m['short']:>16}" for m in modes) + "\n"
        lines.append(header)
        lines.append("  " + "-" * (26 + 16 * len(modes)) + "\n")
        metric_rows = [
            ("RSNA positive-only", "rsna_pos"),
            ("RSNA all-image", "rsna_all"),
            ("RSNA negative-only", "rsna_neg"),
            ("Best conf positive", "best_conf_pos"),
            ("COCO val mAP 50:95", "val_map_50_95"),
            ("COCO val F1", "val_f1"),
        ]
        for label, key in metric_rows:
            line = f"  {label:<26}"
            for mode in modes:
                value = mode["metrics"].get(key)
                line += f"{value:>16.4f}" if isinstance(value, (int, float)) else f"{'N/A':>16}"
            lines.append(line + "\n")
    lines.append("=" * 88 + "\n")

    summary = "".join(lines)
    print(summary)
    save_path = out / f"summary_frac{fraction}.txt"
    with open(save_path, "w") as f:
        f.write(summary)
    print(f"  [Viz] Saved: {save_path}")


def visualize_cross_fraction(output_dir: str) -> None:
    base = Path(output_dir).parent
    records = []
    for frac_dir in sorted(base.glob("frac*")):
        json_files = list(frac_dir.glob("metrics_frac*.json"))
        if not json_files:
            continue
        data = _load_json(json_files[0])
        if not data:
            continue
        records.append(data)

    if len(records) < 2:
        print("  [Skip] Need at least 2 fractions for cross-fraction chart")
        return

    for metric_key, metric_label, fname in [
        ("rsna_pos", "RSNA Positive-only mAP", "cross_fraction_rsna_positive.png"),
        ("rsna_all", "RSNA All-image mAP", "cross_fraction_rsna_all.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        any_line = False
        for mode_key, info in MODE_INFO.items():
            xs, ys = [], []
            for rec in records:
                models = rec.get("models", rec)
                value = (models.get(mode_key) or {}).get(metric_key)
                if value is None:
                    continue
                xs.append(rec.get("fraction", 0))
                ys.append(float(value))
            if len(xs) >= 2:
                order = np.argsort(xs)
                xs = np.array(xs)[order]
                ys = np.array(ys)[order]
                ax.plot(xs, ys, "o-", linewidth=2.5, color=info["color"], label=info["short"])
                any_line = True
        if not any_line:
            plt.close(fig)
            continue
        ax.set_xlabel("Data Fraction (%)")
        ax.set_ylabel(metric_label)
        ax.set_title(f"Cross-Fraction Tracker - {metric_label}")
        ax.grid(alpha=0.25)
        ax.legend()
        plt.tight_layout()
        save_path = base / fname
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  [Viz] Saved: {save_path}")


def main() -> None:
    global EVAL_DIR_OVERRIDE

    parser = argparse.ArgumentParser(description="RF-DETR thesis visualization suite")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--ssl-dir", type=str, default=None)
    parser.add_argument("--baseline-dir", type=str, default=None)
    parser.add_argument("--supervised-dir", type=str, default=None)
    parser.add_argument("--eval-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="/kaggle/working/visualizations/exp2")
    parser.add_argument("--fraction", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--max-viz-images", type=int, default=300)
    args = parser.parse_args()

    if args.eval_dir:
        EVAL_DIR_OVERRIDE = Path(args.eval_dir)

    ds = Path(args.dataset_dir)
    if not ds.exists():
        print(f"  [WARN] dataset_dir {ds} not found, checking alternatives...")
        for alt in [ds.parent / "dataset_coco", ds.parent / f"dataset_coco_frac{args.fraction}"]:
            if alt.exists():
                print(f"  [INFO] Found dataset at {alt}")
                args.dataset_dir = str(alt)
                break

    modes = _active_modes(args)

    print("=" * 78)
    print(f"  RF-DETR Visualization Suite - Fraction {args.fraction}%")
    print("=" * 78)

    print("\n[1/9] Dataset samples...")
    visualize_dataset_samples(args.dataset_dir, args.output_dir)

    print("\n[2/9] Data distribution...")
    visualize_data_distribution(args.dataset_dir, args.fraction, args.output_dir)

    print("\n[3/9] Per-mode detection cases...")
    for mode in modes:
        visualize_detections(
            args.dataset_dir,
            mode,
            args.output_dir,
            threshold=args.threshold,
            max_scan=args.max_viz_images,
        )

    print("\n[4/9] Side-by-side comparison...")
    visualize_side_by_side(args.dataset_dir, modes, args.output_dir, threshold=args.threshold)

    print("\n[5/9] RSNA and COCO metric comparison...")
    visualize_metric_comparison(modes, args.fraction, args.output_dir)

    print("\n[6/9] RSNA error profile...")
    visualize_error_profile(modes, args.output_dir)

    print("\n[7/9] Training curves...")
    visualize_training_curves(modes, args.fraction, args.output_dir)

    print("\n[8/9] Metrics JSON and summary...")
    save_metrics_json(modes, args.fraction, args.output_dir)
    print_summary_table(modes, args.fraction, args.output_dir)

    print("\n[9/9] Cross-fraction tracker...")
    visualize_cross_fraction(args.output_dir)

    print(f"\nAll visualizations saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

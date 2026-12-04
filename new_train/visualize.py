"""Create training, cross-fraction, and error-case figures from experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any


MODES = ("baseline", "ssl", "supervised")
FRACTIONS = (25, 50, 75, 100)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--evaluations-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="COCO export with validation images")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def fraction_from_path(path: Path) -> int | None:
    for part in reversed(path.parts):
        match = re.search(r"(?:frac|fraction)[_-]?(\d+)", part, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def mode_from_path(path: Path) -> str | None:
    for part in reversed(path.parts):
        if part.lower() in MODES:
            return part.lower()
    return next((mode for mode in MODES if mode in path.name.lower()), None)


def numeric_rows(path: Path) -> tuple[list[int], dict[str, list[float]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return [], {}
    epoch_key = next((key for key in rows[0] if key.lower() == "epoch"), None)
    if epoch_key is None:
        return [], {}
    valid_rows = [row for row in rows if row.get(epoch_key, "")]
    epochs = [int(float(row[epoch_key])) + 1 for row in valid_rows]
    series: dict[str, list[float]] = {}
    for key in rows[0]:
        if key == epoch_key:
            continue
        values = []
        for row in valid_rows:
            try:
                values.append(float(row[key]))
            except (ValueError, TypeError):
                values.append(float("nan"))
        if any(value == value for value in values):
            series[key] = values
    return epochs, series


def box_iou(first: list[float], second: list[float]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def image_case(entry: dict[str, Any], threshold: float) -> set[str]:
    gt = entry["ground_truth"]
    preds = [item for item in entry["predictions"] if item[4] >= threshold]
    matched: set[int] = set()
    false_positive = False
    for pred in sorted(preds, key=lambda item: item[4], reverse=True):
        overlaps = [box_iou(pred[:4], target) for target in gt]
        best = max(range(len(overlaps)), key=overlaps.__getitem__) if overlaps else -1
        if best >= 0 and overlaps[best] >= 0.5 and best not in matched:
            matched.add(best)
        else:
            false_positive = True
    cases = set()
    if matched:
        cases.add("TP")
    if false_positive:
        cases.add("FP")
    if len(matched) < len(gt):
        cases.add("FN")
    return cases


def draw_detection_cases(
    output: Path,
    dataset_dir: Path,
    results: dict[int, dict[str, dict[str, Any]]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    for fraction, modes in results.items():
        available_modes = [mode for mode in MODES if mode in modes]
        if not available_modes:
            continue
        candidates: dict[str, int] = {}
        all_image_ids = sorted(
            set.intersection(*(set(modes[mode]["predictions"]["images"]) for mode in available_modes))
        )
        for label in ("TP", "FP", "FN"):
            for image_key in all_image_ids:
                if any(
                    label in image_case(
                        modes[mode]["predictions"]["images"][image_key],
                        modes[mode]["metrics"]["confidence_threshold"],
                    )
                    for mode in available_modes
                ):
                    candidates[label] = int(image_key)
                    break
        labels = [label for label in ("TP", "FP", "FN") if label in candidates]
        if not labels:
            continue
        figure, axes = plt.subplots(
            len(available_modes), len(labels), figsize=(5 * len(labels), 3.8 * len(available_modes)),
            squeeze=False,
        )
        for row_index, mode in enumerate(available_modes):
            metrics = modes[mode]["metrics"]
            image_entries = modes[mode]["predictions"]["images"]
            for column_index, label in enumerate(labels):
                ax = axes[row_index][column_index]
                image_key = str(candidates[label])
                entry = image_entries[image_key]
                image_path = dataset_dir / "valid" / entry["file_name"]
                with Image.open(image_path) as source:
                    ax.imshow(source.convert("RGB"))
                for x1, y1, x2, y2 in entry["ground_truth"]:
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#2e8b57", linewidth=2))
                for x1, y1, x2, y2, confidence in entry["predictions"]:
                    if confidence >= metrics["confidence_threshold"]:
                        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#d62728", linewidth=1.4))
                ax.set_title(f"{mode} | {label} | image {image_key}")
                ax.axis("off")
        figure.tight_layout()
        figure.savefig(output / f"detection_cases_frac{fraction:02d}.png", dpi=160)
        plt.close(figure)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_files = sorted(args.runs_root.rglob("metrics.csv"))
    train_data: dict[int, dict[str, tuple[list[int], dict[str, list[float]]]]] = {}
    for path in train_files:
        fraction = fraction_from_path(path)
        mode = mode_from_path(path)
        if fraction in FRACTIONS and mode:
            train_data.setdefault(fraction, {})[mode] = numeric_rows(path)

    for fraction, modes in train_data.items():
        keys = sorted({key for _, series in modes.values() for key in series})
        preferred = []
        for exact_name in ("val/mAP_50_95", "val/mAP_50", "val/mAP_75", "val/mAR_500",
                           "val/F1", "val/precision", "val/recall"):
            match = next((key for key in keys if key.lower() == exact_name.lower()), None)
            if match:
                preferred.append(match)
        plotted = list(dict.fromkeys(preferred))[:5]
        if not plotted:
            continue
        figure, axes = plt.subplots(len(plotted), 1, figsize=(8, 3.0 * len(plotted)), squeeze=False)
        for axis, metric in zip(axes[:, 0], plotted):
            for mode, (epochs, series) in modes.items():
                if metric in series and len(epochs) == len(series[metric]):
                    axis.plot(epochs, series[metric], label=mode)
            axis.set_ylabel(metric)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.25)
            axis.legend()
        figure.suptitle(f"Validation curves, {fraction}% train fraction")
        figure.tight_layout()
        figure.savefig(args.output_dir / f"training_curves_frac{fraction:02d}.png", dpi=160)
        plt.close(figure)

    records: list[dict[str, Any]] = []
    detection_data: dict[int, dict[str, dict[str, Any]]] = {}
    for metric_path in sorted(args.evaluations_root.rglob("*.json")):
        if metric_path.name.endswith("_predictions.json"):
            continue
        try:
            metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        fraction = int(round(float(metrics.get("fraction", 0)) * 100))
        mode = metrics.get("mode")
        split = metrics.get("split")
        if fraction not in FRACTIONS or mode not in MODES or split not in ("valid", "test"):
            continue
        coco = metrics.get("coco", {})
        row = {
            "fraction_percent": fraction,
            "mode": mode,
            "split": split,
            "threshold": metrics.get("confidence_threshold"),
            "threshold_selection": metrics.get("threshold_selection"),
            "rsna_competition_map_40_75": metrics.get("rsna_competition_map_40_75"),
            "thresholded_rsna_score_40_75": metrics.get("thresholded_rsna_score_40_75"),
            "coco_map_50_95": coco.get("map_50_95"),
            "coco_map_50": coco.get("map_50"),
            "coco_map_75": coco.get("map_75"),
            "coco_mar_500": coco.get("mar_500"),
            "precision": metrics.get("counts_at_iou50", {}).get("precision"),
            "recall": metrics.get("counts_at_iou50", {}).get("recall"),
            "f1": metrics.get("counts_at_iou50", {}).get("f1"),
            "negative_false_positive_rate": metrics.get("counts_at_iou50", {}).get("negative_false_positive_rate"),
        }
        records.append(row)
        if split == "valid":
            predictions_path = metric_path.with_name(f"{metric_path.stem}_predictions.json")
            if predictions_path.is_file():
                detection_data.setdefault(fraction, {})[mode] = {
                    "metrics": metrics,
                    "predictions": json.loads(predictions_path.read_text(encoding="utf-8")),
                }

    csv_path = args.output_dir / "metrics_comparison.csv"
    columns = list(records[0]) if records else ["fraction_percent", "mode", "split"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    test_rows = [row for row in records if row["split"] == "test"]
    if test_rows:
        for metric, filename, ylabel in (
            ("rsna_competition_map_40_75", "fraction_curve_rsna.png", "RSNA challenge mAP IoU .40:.75"),
            ("coco_map_50_95", "fraction_curve_coco.png", "COCO mAP IoU .50:.95"),
        ):
            figure, axis = plt.subplots(figsize=(8, 5))
            for mode in MODES:
                points = sorted(
                    (row["fraction_percent"], row[metric])
                    for row in test_rows if row["mode"] == mode and row[metric] is not None
                )
                if points:
                    axis.plot([x for x, _ in points], [y for _, y in points], marker="o", label=mode)
            axis.set_xlabel("Training fraction (%)")
            axis.set_ylabel(ylabel)
            axis.set_xticks(FRACTIONS)
            axis.grid(alpha=0.25)
            axis.legend()
            figure.tight_layout()
            figure.savefig(args.output_dir / filename, dpi=160)
            plt.close(figure)

    draw_detection_cases(args.output_dir, args.dataset_dir, detection_data)
    print(f"[visualize] Wrote {csv_path} and available figures to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[visualize] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

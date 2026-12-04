"""Deterministic, natural-distribution COCO dataset preparation for RSNA Stage 2.

Key guarantees:
1. Natural class distribution: NO 1:1 balancing, NO oversampling, NO undersampling.
   Both positive (Lung Opacity) and negative (no-box) images are preserved in every split.
2. Constant 80/10/10 stratified split across runs:
   - Unique patientId values are sorted before deterministic per-class shuffling.
   - Split assignments and per-class train rankings are saved to a single manifest CSV
     (rsna_split_manifest.csv) and reused verbatim on subsequent runs.
3. Nested stratified train fractions (e.g. 0.25 <= 0.50 <= 0.75 <= 1.0):
   - Larger fractions strictly contain smaller fractions.
   - Validation and test splits are identical across all fractions and modes.
4. Fast on Kaggle: uses symlinks (no 16 GB copy) and avoids slow full-directory FUSE scans.

Usage:
    python -m new_train.prepare_dataset --config configs/rfdetr_research.yaml
    python -m new_train.prepare_dataset --config configs/rfdetr_research.yaml --fraction 0.25
    python -m new_train.prepare_dataset --config configs/rfdetr_research.yaml \\
        --output-dir /kaggle/working/rsna_coco_smoke --max-train-images 128 --max-valid-images 64
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


SPLITS = ("train", "valid", "test")
SPLIT_RATIOS = (0.8, 0.1, 0.1)
MANIFEST_FIELDS = ("patientId", "target", "split", "train_rank", "split_seed")
DEFAULT_IMAGE_SIZE = (1024, 1024)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

DEFAULT_LABELS_CANDIDATES = (
    Path(
        "/kaggle/input/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge/"
        "rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
    ),
    Path(
        "/kaggle/input/rsna-pneumonia-detection-challenge/"
        "rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
    ),
    Path("/kaggle/input/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"),
)

DEFAULT_IMAGES_CANDIDATES = (
    Path(
        "/kaggle/input/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge/"
        "rsna-pneumonia-detection-challenge/stage_2_train_images_png"
    ),
    Path(
        "/kaggle/input/rsna-pneumonia-detection-challenge/"
        "rsna-pneumonia-detection-challenge/stage_2_train_images_png"
    ),
    Path("/kaggle/input/rsna-pneumonia-detection-challenge/stage_2_train_images_png"),
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_existing_path(explicit: Path | None, candidates: tuple[Path, ...], label: str) -> Path:
    """Resolve an explicit path or auto-detect from known Kaggle mount locations."""
    if explicit is not None and explicit.exists():
        return explicit
    for candidate in candidates:
        if candidate.exists():
            return candidate
    tried = [str(explicit)] if explicit is not None else []
    tried.extend(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate {label}. Checked:\n  " + "\n  ".join(tried))


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration lazily."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required when using --config. Install it with: pip install pyyaml"
        ) from exc
    with config_path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping: {config_path}")
    return data


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG IHDR header without decoding pixel data."""
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) >= 24 and header[:8] == PNG_SIGNATURE and header[12:16] == b"IHDR":
        width, height = struct.unpack(">II", header[16:24])
        if width > 0 and height > 0:
            return int(width), int(height)
    # Fallback to Pillow for non-PNG formats (e.g. JPEG)
    from PIL import Image

    with Image.open(path) as img:
        width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {path}: {(width, height)}")
    return int(width), int(height)


def read_rsna_labels(labels_csv: Path) -> dict[str, dict[str, Any]]:
    """Parse RSNA stage_2_train_labels.csv into per-image records."""
    print(f"[prepare] Reading labels CSV: {labels_csv}", flush=True)
    records: dict[str, dict[str, Any]] = {}
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"patientId", "Target", "x", "y", "width", "height"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")

        for line_no, row in enumerate(reader, start=2):
            patient_id = (row.get("patientId") or "").strip()
            if not patient_id:
                raise ValueError(f"Empty patientId at line {line_no}")

            try:
                target = int(float(row.get("Target", "")))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid Target at line {line_no}: {row.get('Target')!r}") from exc
            if target not in (0, 1):
                raise ValueError(f"Target must be 0 or 1 at line {line_no}, got {target}")

            entry = records.setdefault(patient_id, {"target": target, "boxes": []})
            if entry["target"] != target:
                raise ValueError(f"Conflicting Target values for patientId={patient_id}")

            coords = [(row.get(k) or "").strip() for k in ("x", "y", "width", "height")]
            if target == 1:
                if any(not val for val in coords):
                    raise ValueError(f"Positive image {patient_id} has empty bbox at line {line_no}")
                x, y, w, h = (float(val) for val in coords)
                if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    raise ValueError(f"Invalid bbox {[x, y, w, h]} for {patient_id} at line {line_no}")
                entry["boxes"].append([x, y, w, h])
            elif any(coords):
                raise ValueError(f"Negative image {patient_id} unexpectedly has bbox at line {line_no}")

    if not records:
        raise ValueError(f"No records found in {labels_csv}")

    n_pos = sum(1 for r in records.values() if r["target"] == 1)
    n_neg = len(records) - n_pos
    print(f"[prepare] Parsed {len(records)} unique images ({n_pos} positive, {n_neg} negative)", flush=True)
    return records


def allocate_counts(total: int, ratios: tuple[float, ...] = SPLIT_RATIOS) -> list[int]:
    """Deterministically allocate integer counts summing to total."""
    raw = [total * r for r in ratios]
    allocated = [math.floor(v) for v in raw]
    remainder = total - sum(allocated)
    order = sorted(range(len(ratios)), key=lambda idx: (-(raw[idx] - allocated[idx]), idx))
    for idx in order[:remainder]:
        allocated[idx] += 1
    if total >= len(ratios):
        for idx in range(len(ratios)):
            if allocated[idx] == 0:
                donor = max(range(len(ratios)), key=lambda i: allocated[i])
                if allocated[donor] > 1:
                    allocated[donor] -= 1
                    allocated[idx] += 1
    return allocated


def build_split_manifest(
    records: dict[str, dict[str, Any]],
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Create a deterministic, natural-distribution 80/10/10 stratified split + nested train rank."""
    split_by_id: dict[str, str] = {}
    train_rank_by_id: dict[str, int] = {}

    for target in (0, 1):
        # Sort alphabetically first so the split is 100% independent of CSV row ordering.
        ids = sorted(pid for pid, rec in records.items() if rec["target"] == target)
        rng = random.Random(seed + target)
        rng.shuffle(ids)

        counts = allocate_counts(len(ids), SPLIT_RATIOS)
        cursor = 0
        for split_name, count in zip(SPLITS, counts):
            chunk = ids[cursor : cursor + count]
            for pid in chunk:
                split_by_id[pid] = split_name
            cursor += count

        # Deterministic per-class ranking inside train so 25% ⊂ 50% ⊂ 75% ⊂ 100%.
        train_ids = sorted(pid for pid in ids if split_by_id[pid] == "train")
        rank_rng = random.Random(seed + 100 + target)
        rank_rng.shuffle(train_ids)
        for rank_idx, pid in enumerate(train_ids, start=1):
            train_rank_by_id[pid] = rank_idx

    manifest: dict[str, dict[str, Any]] = {}
    for pid in sorted(records):
        manifest[pid] = {
            "patientId": pid,
            "target": records[pid]["target"],
            "split": split_by_id[pid],
            "train_rank": train_rank_by_id.get(pid, 0),
            "split_seed": seed,
        }
    return manifest


def save_manifest(manifest_path: Path, manifest: dict[str, dict[str, Any]]) -> None:
    """Atomically write the split manifest CSV."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for pid in sorted(manifest):
            writer.writerow(manifest[pid])
    tmp_path.replace(manifest_path)


def load_manifest(
    manifest_path: Path,
    records: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Load an existing split manifest and validate exact alignment with labels CSV."""
    manifest: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(MANIFEST_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Manifest {manifest_path} must contain columns: {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            pid = (row.get("patientId") or "").strip()
            if pid in manifest:
                raise ValueError(f"Duplicate patientId in manifest: {pid}")
            split = (row.get("split") or "").strip()
            if split not in SPLITS:
                raise ValueError(f"Invalid split {split!r} in manifest for {pid}")
            target = int(row["target"])
            train_rank = int(row["train_rank"])
            split_seed = int(row["split_seed"])
            if pid in records and records[pid]["target"] != target:
                raise ValueError(f"Target mismatch between manifest and labels CSV for {pid}")
            manifest[pid] = {
                "patientId": pid,
                "target": target,
                "split": split,
                "train_rank": train_rank,
                "split_seed": split_seed,
            }

    if set(manifest.keys()) != set(records.keys()):
        missing = len(set(records) - set(manifest))
        extra = len(set(manifest) - set(records))
        raise ValueError(
            f"Manifest patientIds do not match labels CSV (missing={missing}, extra={extra}). "
            "Make sure you are using the matching RSNA dataset and manifest."
        )
    return manifest


def select_nested_train_fraction(
    manifest: dict[str, dict[str, Any]],
    fraction: float,
    balanced: bool = False,
) -> list[str]:
    """Select a nested stratified fraction of the train split.

    By default (``balanced=False``), preserves the natural RSNA positive/negative ratio.
    When ``balanced=True`` (explicit opt-in only), takes the nested positive subset and
    matches it 1:1 with the lowest-ranked negative train images (valid/test remain natural).
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    train_entries = [entry for entry in manifest.values() if entry["split"] == "train"]
    if not balanced and fraction >= 1.0 - 1e-12:
        return sorted(entry["patientId"] for entry in train_entries)

    counts_by_target: dict[int, int] = defaultdict(int)
    for entry in train_entries:
        counts_by_target[entry["target"]] += 1

    pos_total = counts_by_target.get(1, 0)
    neg_total = counts_by_target.get(0, 0)

    if balanced:
        pos_keep = pos_total if fraction >= 1.0 - 1e-12 else max(1, math.floor(pos_total * fraction))
        neg_keep = min(neg_total, pos_keep)
        cutoffs = {1: pos_keep, 0: neg_keep}
    else:
        cutoffs = {
            target: max(1, math.floor(count * fraction))
            for target, count in counts_by_target.items()
        }

    selected = [
        entry["patientId"]
        for entry in train_entries
        if 1 <= entry["train_rank"] <= cutoffs.get(entry["target"], 0)
    ]
    return sorted(selected)


def stratified_cap(
    patient_ids: list[str],
    records: dict[str, dict[str, Any]],
    cap: int | None,
    seed: int,
) -> list[str]:
    """Optional stratified image cap for smoke tests (preserves positive & negative ratio)."""
    if cap is None or cap >= len(patient_ids):
        return sorted(patient_ids)
    if cap <= 0:
        raise ValueError(f"Image cap must be positive, got {cap}")

    by_target: dict[int, list[str]] = defaultdict(list)
    for pid in patient_ids:
        by_target[records[pid]["target"]].append(pid)

    targets = sorted(by_target.keys())
    if cap < len(targets):
        raise ValueError(f"Cap {cap} is too small to include all classes ({targets})")

    ratios = tuple(len(by_target[t]) / len(patient_ids) for t in targets)
    counts = allocate_counts(cap, ratios)

    selected: list[str] = []
    for idx, target in enumerate(targets):
        candidates = sorted(by_target[target])
        random.Random(seed + idx).shuffle(candidates)
        selected.extend(candidates[: counts[idx]])
    return sorted(selected)


def find_source_image(images_dir: Path, patient_id: str) -> Path:
    """Locate a patient's image file directly without scanning the whole directory."""
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = images_dir / f"{patient_id}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image not found for patientId={patient_id} in {images_dir}")


def link_or_copy_image(src: Path, dst: Path, copy_images: bool) -> None:
    """Symlink image (fast, zero extra disk on Kaggle) or copy if requested/unsupported."""
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return

    if not copy_images:
        try:
            os.symlink(src.resolve(), dst)
            return
        except (OSError, NotImplementedError):
            pass
    shutil.copy2(src, dst)


def export_coco_split(
    output_dir: Path,
    split_name: str,
    patient_ids: list[str],
    records: dict[str, dict[str, Any]],
    images_dir: Path,
    copy_images: bool = False,
    verify_all_sizes: bool = False,
    progress_every: int = 1000,
) -> dict[str, int]:
    """Export one split (train/valid/test) into RF-DETR COCO directory layout."""
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # Probe first few images to detect default resolution fast (avoids 26k FUSE opens on Kaggle).
    default_w, default_h = DEFAULT_IMAGE_SIZE
    if patient_ids:
        sample_sizes = set()
        for pid in patient_ids[: min(5, len(patient_ids))]:
            src = find_source_image(images_dir, pid)
            sample_sizes.add(read_png_dimensions(src))
        if len(sample_sizes) == 1:
            default_w, default_h = next(iter(sample_sizes))
        else:
            # Mixed image dimensions detected -> read exact header for every image.
            verify_all_sizes = True

    images_json: list[dict[str, Any]] = []
    annotations_json: list[dict[str, Any]] = []
    annotation_id = 0
    positives = 0
    negatives = 0
    total = len(patient_ids)

    for idx, pid in enumerate(patient_ids, start=1):
        if idx == 1 or idx % progress_every == 0 or idx == total:
            print(f"[prepare] Exporting {split_name}: {idx}/{total}", flush=True)

        src = find_source_image(images_dir, pid)
        filename = src.name
        link_or_copy_image(src, split_dir / filename, copy_images=copy_images)

        rec = records[pid]
        boxes = rec["boxes"]

        if verify_all_sizes:
            width, height = read_png_dimensions(src)
        else:
            width, height = default_w, default_h
            # Safety check: if any box exceeds default size, read exact image header.
            if any(x + w > width or y + h > height for x, y, w, h in boxes):
                width, height = read_png_dimensions(src)

        images_json.append(
            {
                "id": idx,
                "file_name": filename,
                "width": width,
                "height": height,
            }
        )

        if rec["target"] == 0:
            negatives += 1
            continue

        positives += 1
        for x, y, bw, bh in boxes:
            if x < 0 or y < 0 or x + bw > width + 1e-3 or y + bh > height + 1e-3:
                raise ValueError(
                    f"Bounding box out of bounds for {pid}: box={[x, y, bw, bh]}, size={(width, height)}"
                )
            annotation_id += 1
            annotations_json.append(
                {
                    "id": annotation_id,
                    "image_id": idx,
                    "category_id": 1,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )

    coco = {
        "info": {
            "description": f"RSNA Pneumonia Detection Challenge Stage 2 - {split_name} (natural distribution)",
            "version": "1.0",
        },
        "licenses": [],
        "images": images_json,
        "categories": [
            {"id": 1, "name": "Lung Opacity", "supercategory": "pathology"},
        ],
        "annotations": annotations_json,
    }

    ann_path = split_dir / "_annotations.coco.json"
    with ann_path.open("w", encoding="utf-8") as stream:
        json.dump(coco, stream, separators=(",", ":"))

    return {
        "images": len(images_json),
        "positive_images": positives,
        "negative_images": negatives,
        "boxes": len(annotations_json),
    }


def prepare_coco_dataset(
    labels_csv: Path,
    images_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    fraction: float = 1.0,
    seed: int = 42,
    splits: tuple[str, ...] = SPLITS,
    max_train_images: int | None = None,
    max_valid_images: int | None = None,
    max_test_images: int | None = None,
    copy_images: bool = False,
    verify_all_sizes: bool = False,
    balanced: bool = False,
) -> dict[str, Any]:
    """End-to-end dataset preparation returning dataset_summary dict."""
    records = read_rsna_labels(labels_csv)

    if manifest_path.is_file():
        print(f"[prepare] Reusing existing split manifest: {manifest_path}", flush=True)
        manifest = load_manifest(manifest_path, records)
        manifest_created = False
    else:
        print(f"[prepare] Creating new fixed 80/10/10 manifest (seed={seed}): {manifest_path}", flush=True)
        manifest = build_split_manifest(records, seed=seed)
        save_manifest(manifest_path, manifest)
        manifest_created = True

    caps = {
        "train": max_train_images,
        "valid": max_valid_images,
        "test": max_test_images,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, dict[str, int]] = {}

    for split_name in splits:
        if split_name == "train":
            ids = select_nested_train_fraction(manifest, fraction, balanced=balanced)
        else:
            ids = sorted(
                entry["patientId"]
                for entry in manifest.values()
                if entry["split"] == split_name
            )

        cap_seed = seed + SPLITS.index(split_name) * 1009
        ids = stratified_cap(ids, records, caps[split_name], seed=cap_seed)

        stats = export_coco_split(
            output_dir=output_dir,
            split_name=split_name,
            patient_ids=ids,
            records=records,
            images_dir=images_dir,
            copy_images=copy_images,
            verify_all_sizes=verify_all_sizes,
        )
        exported[split_name] = stats
        pos_pct = (100.0 * stats["positive_images"] / stats["images"]) if stats["images"] else 0.0
        print(
            f"[prepare] {split_name}: {stats['images']} images "
            f"({stats['positive_images']} pos [{pos_pct:.1f}%], "
            f"{stats['negative_images']} neg, {stats['boxes']} boxes)",
            flush=True,
        )

    summary = {
        "balanced": bool(balanced),
        "split_strategy": (
            "stratified_balanced_train_1to1_natural_eval_80_10_10"
            if balanced
            else "stratified_natural_80_10_10"
        ),
        "split_seed": int(next(iter(manifest.values()))["split_seed"]),
        "train_fraction": float(fraction),
        "manifest_path": str(manifest_path),
        "manifest_created_this_run": manifest_created,
        "manifest_sha256": sha256_file(manifest_path),
        "labels_csv": str(labels_csv),
        "labels_csv_sha256": sha256_file(labels_csv),
        "images_dir": str(images_dir),
        "output_dir": str(output_dir),
        "caps": caps,
        "splits": exported,
    }

    summary_path = output_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")

    print(f"[prepare] Done! Dataset ready at: {output_dir}", flush=True)
    print(f"[prepare] Split manifest SHA-256: {summary['manifest_sha256'][:16]}...", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare fixed, natural-distribution RSNA COCO dataset")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config (e.g. configs/rfdetr_research.yaml)")
    parser.add_argument("--labels-csv", type=Path, default=None, help="Path to stage_2_train_labels.csv")
    parser.add_argument("--images-dir", type=Path, default=None, help="Path to stage_2_train_images_png")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output COCO dataset directory")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Shared split manifest CSV path")
    parser.add_argument("--fraction", type=float, default=None, help="Train data fraction in (0, 1], e.g. 0.25, 0.5, 0.75, 1.0")
    parser.add_argument("--seed", type=int, default=None, help="Split seed (used only when creating a new manifest)")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--max-train-images", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--max-valid-images", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--max-test-images", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of symlinking")
    parser.add_argument("--verify-all-sizes", action="store_true", help="Read PNG header of every image")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Optional opt-in: balance TRAIN split 1:1 pos:neg (valid/test stay natural; default is natural)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config) if args.config else {}
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    labels_arg = args.labels_csv or (Path(data_cfg["train_labels_csv"]) if data_cfg.get("train_labels_csv") else None)
    images_arg = args.images_dir or (Path(data_cfg["image_dir"]) if data_cfg.get("image_dir") else None)

    labels_csv = resolve_existing_path(labels_arg, DEFAULT_LABELS_CANDIDATES, "stage_2_train_labels.csv")
    images_dir = resolve_existing_path(images_arg, DEFAULT_IMAGES_CANDIDATES, "stage_2_train_images_png")

    output_dir = args.output_dir or Path(data_cfg.get("dataset_dir", "/kaggle/working/dataset_coco_new"))
    manifest_path = args.manifest_path or Path(
        data_cfg.get("split_manifest", "/kaggle/working/rsna_split_manifest.csv")
    )
    fraction = float(args.fraction if args.fraction is not None else data_cfg.get("data_fraction", 1.0))
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))

    prepare_coco_dataset(
        labels_csv=labels_csv,
        images_dir=images_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        fraction=fraction,
        seed=seed,
        splits=tuple(args.splits),
        max_train_images=args.max_train_images,
        max_valid_images=args.max_valid_images,
        max_test_images=args.max_test_images,
        copy_images=args.copy_images,
        verify_all_sizes=args.verify_all_sizes,
        balanced=bool(args.balanced),
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[prepare_dataset] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

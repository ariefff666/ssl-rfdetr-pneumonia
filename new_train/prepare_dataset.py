"""Build a deterministic COCO dataset from the labeled RSNA Stage 2 CSV."""

from __future__ import annotations

import argparse
import csv
import filecmp
import hashlib
import json
import math
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_LABELS = Path(
    "/kaggle/input/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge/"
    "rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
)
DEFAULT_IMAGES = Path(
    "/kaggle/input/datasets/stevezeyuzhang/rsna-pneumonia-detection-challenge/"
    "rsna-pneumonia-detection-challenge/stage_2_train_images_png"
)
SPLITS = ("train", "valid", "test")
RATIOS = (0.8, 0.1, 0.1)
MANIFEST_FIELDS = ("image_id", "target", "split", "group_id", "split_seed")
SUBSET_FIELDS = ("image_id", "target", "rank_within_class", "selected", "fraction", "seed")
TRAIN_FRACTIONS = (0.25, 0.50, 0.75, 1.0)
PROGRESS_INTERVAL = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target(value: str, line_number: int) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Target at CSV line {line_number}: {value!r}") from exc
    if parsed not in (0, 1):
        raise ValueError(f"Target must be 0 or 1 at CSV line {line_number}")
    return parsed


def _finite_float(value: str, name: str, line_number: int) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} at CSV line {line_number}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {name} at CSV line {line_number}")
    return parsed


def read_labels(labels_csv: Path) -> dict[str, dict[str, Any]]:
    print(f"[prepare] Reading labels: {labels_csv}", flush=True)
    records: dict[str, dict[str, Any]] = {}
    with labels_csv.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"patientId", "Target", "x", "y", "width", "height"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")

        for line_number, row in enumerate(reader, start=2):
            if (line_number - 1) % PROGRESS_INTERVAL == 0:
                print(f"[prepare] Parsed {line_number - 1} label rows", flush=True)
            image_id = (row.get("patientId") or "").strip()
            if not image_id:
                raise ValueError(f"Empty patientId at CSV line {line_number}")
            target = _target(row.get("Target", ""), line_number)
            current = records.setdefault(image_id, {"target": target, "boxes": []})
            if current["target"] != target:
                raise ValueError(f"Conflicting Target values for image {image_id}")

            coordinates = [row.get(key, "").strip() for key in ("x", "y", "width", "height")]
            if target == 1:
                if any(not value for value in coordinates):
                    raise ValueError(
                        f"Positive image {image_id} has an empty box at CSV line {line_number}"
                    )
                x, y, width, height = (
                    _finite_float(value, name, line_number)
                    for value, name in zip(coordinates, ("x", "y", "width", "height"))
                )
                if width <= 0 or height <= 0:
                    raise ValueError(
                        f"Non-positive box size for image {image_id} at CSV line {line_number}"
                    )
                current["boxes"].append([x, y, width, height])
            elif any(coordinates):
                raise ValueError(
                    f"Negative image {image_id} unexpectedly has a box at CSV line {line_number}"
                )

    if not records:
        raise ValueError(f"No records found in {labels_csv}")
    if any(record["target"] == 1 and not record["boxes"] for record in records.values()):
        raise ValueError("At least one positive image has no bounding box")
    print(
        f"[prepare] Labels ready: {len(records)} images, "
        f"{sum(record['target'] == 1 for record in records.values())} positive, "
        f"{sum(record['target'] == 0 for record in records.values())} negative",
        flush=True,
    )
    return records


def index_images(images_dir: Path) -> dict[str, Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {images_dir}")
    valid_suffixes = {".png", ".jpg", ".jpeg"}
    images: dict[str, Path] = {}
    print(f"[prepare] Indexing image files: {images_dir}", flush=True)
    for seen, path in enumerate(images_dir.iterdir(), start=1):
        if seen % PROGRESS_INTERVAL == 0:
            print(f"[prepare] Inspected {seen} filesystem entries", flush=True)
        if not path.is_file() or path.suffix.lower() not in valid_suffixes:
            continue
        if path.stem in images:
            raise ValueError(f"Duplicate image stem {path.stem!r} in {images_dir}")
        images[path.stem] = path
    print(f"[prepare] Image index ready: {len(images)} images", flush=True)
    return images


def read_group_map(
    path: Path | None,
    records: dict[str, dict[str, Any]],
    image_column: str,
    group_column: str,
) -> dict[str, str]:
    if path is None:
        return {image_id: image_id for image_id in records}

    groups: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {image_column, group_column}.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Group map must contain columns {image_column!r} and {group_column!r}"
            )
        for line_number, row in enumerate(reader, start=2):
            image_id = (row.get(image_column) or "").strip()
            group_id = (row.get(group_column) or "").strip()
            if not image_id or not group_id:
                raise ValueError(f"Empty image/group ID at group-map line {line_number}")
            if image_id in groups and groups[image_id] != group_id:
                raise ValueError(f"Conflicting group IDs for image {image_id}")
            groups[image_id] = group_id

    missing = sorted(set(records) - set(groups))
    if missing:
        raise ValueError(f"Group map is missing {len(missing)} image IDs; examples: {missing[:5]}")
    return {image_id: groups[image_id] for image_id in records}


def allocate_counts(count: int, ratios: tuple[float, ...] = RATIOS) -> list[int]:
    raw = [count * ratio for ratio in ratios]
    allocated = [math.floor(value) for value in raw]
    remainder_order = sorted(range(len(ratios)), key=lambda i: (-(raw[i] - allocated[i]), i))
    for index in remainder_order[: count - sum(allocated)]:
        allocated[index] += 1
    if count >= len(ratios):
        for empty_index in range(len(ratios)):
            if allocated[empty_index] == 0:
                donor = max(range(len(ratios)), key=lambda i: allocated[i])
                if allocated[donor] > 1:
                    allocated[donor] -= 1
                    allocated[empty_index] += 1
    return allocated


def create_manifest(
    records: dict[str, dict[str, Any]], groups: dict[str, str], seed: int
) -> dict[str, str]:
    group_images: dict[str, list[str]] = defaultdict(list)
    for image_id in records:
        group_images[groups[image_id]].append(image_id)

    group_labels = {
        group_id: int(any(records[image_id]["target"] == 1 for image_id in image_ids))
        for group_id, image_ids in group_images.items()
    }
    split_by_group: dict[str, str] = {}
    for label in (0, 1):
        label_groups = sorted(
            group_id for group_id, value in group_labels.items() if value == label
        )
        random.Random(seed + label).shuffle(label_groups)
        counts = allocate_counts(len(label_groups))
        start = 0
        for split, count in zip(SPLITS, counts):
            for group_id in label_groups[start : start + count]:
                split_by_group[group_id] = split
            start += count
    return {image_id: split_by_group[groups[image_id]] for image_id in records}


def save_manifest(
    path: Path,
    records: dict[str, dict[str, Any]],
    groups: dict[str, str],
    split_by_image: dict[str, str],
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for image_id in sorted(records):
            writer.writerow(
                {
                    "image_id": image_id,
                    "target": records[image_id]["target"],
                    "split": split_by_image[image_id],
                    "group_id": groups[image_id],
                    "split_seed": seed,
                }
            )


def load_manifest(
    path: Path, records: dict[str, dict[str, Any]], groups: dict[str, str]
) -> dict[str, str]:
    split_by_image: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(MANIFEST_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain: {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            if image_id in split_by_image:
                raise ValueError(f"Duplicate image ID in manifest: {image_id}")
            split = (row.get("split") or "").strip()
            if split not in SPLITS:
                raise ValueError(f"Invalid split {split!r} for image {image_id}")
            split_by_image[image_id] = split

            if image_id not in records:
                continue
            try:
                manifest_target = int(row["target"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid target in manifest for image {image_id}") from exc
            if manifest_target != records[image_id]["target"]:
                raise ValueError(f"Target mismatch between manifest and labels for {image_id}")
            if row["group_id"] != groups[image_id]:
                raise ValueError(f"Group ID mismatch between manifest and mapping for {image_id}")

    if set(split_by_image) != set(records):
        missing = sorted(set(records) - set(split_by_image))
        extra = sorted(set(split_by_image) - set(records))
        raise ValueError(
            f"Manifest image IDs do not match labels (missing={len(missing)}, extra={len(extra)})"
        )
    return split_by_image


def stratified_cap(
    image_ids: list[str], records: dict[str, dict[str, Any]], cap: int | None, seed: int
) -> list[str]:
    if cap is None or cap >= len(image_ids):
        return sorted(image_ids)
    if cap <= 0:
        raise ValueError("Image caps must be positive")

    by_target: dict[int, list[str]] = defaultdict(list)
    for image_id in image_ids:
        by_target[records[image_id]["target"]].append(image_id)
    labels = sorted(by_target)
    if cap < len(labels):
        raise ValueError(f"Cap {cap} is too small to include each class in this split")

    class_ratios = tuple(len(by_target[label]) / len(image_ids) for label in labels)
    class_counts = allocate_counts(cap, class_ratios)
    selected: list[str] = []
    for index, label in enumerate(labels):
        candidates = sorted(by_target[label])
        random.Random(seed + index).shuffle(candidates)
        selected.extend(candidates[: class_counts[index]])
    return sorted(selected)


def rank_train_images(
    image_ids: list[str], records: dict[str, dict[str, Any]], seed: int
) -> dict[str, int]:
    """Assign a deterministic, class-stratified order used by every fraction."""
    ranks: dict[str, int] = {}
    for target in (0, 1):
        candidates = sorted(
            image_id for image_id in image_ids if records[image_id]["target"] == target
        )
        random.Random(seed + target).shuffle(candidates)
        ranks.update({image_id: rank for rank, image_id in enumerate(candidates, start=1)})
    return ranks


def select_train_fraction(
    image_ids: list[str], records: dict[str, dict[str, Any]], fraction: float, seed: int
) -> tuple[list[str], dict[str, int]]:
    if not 0 < fraction <= 1:
        raise ValueError("--train-fraction must be greater than 0 and at most 1")
    ranks = rank_train_images(image_ids, records, seed)
    counts = {
        target: sum(records[image_id]["target"] == target for image_id in image_ids)
        for target in (0, 1)
    }
    selected = [
        image_id
        for image_id in image_ids
        if ranks[image_id] <= max(1, math.floor(counts[records[image_id]["target"]] * fraction))
    ]
    return sorted(selected), ranks


def save_subset_manifest(
    path: Path,
    image_ids: list[str],
    records: dict[str, dict[str, Any]],
    ranks: dict[str, int],
    selected_ids: list[str],
    fraction: float,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = set(selected_ids)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUBSET_FIELDS)
        writer.writeheader()
        for image_id in sorted(image_ids):
            writer.writerow(
                {
                    "image_id": image_id,
                    "target": records[image_id]["target"],
                    "rank_within_class": ranks[image_id],
                    "selected": image_id in selected,
                    "fraction": fraction,
                    "seed": seed,
                }
            )


def read_image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required by this preparation script; install it in Kaggle."
        ) from exc
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {path}")
    return width, height


def link_image(source: Path, destination: Path, copy_images: bool) -> None:
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() and destination.resolve() == source.resolve():
            return
        if (
            copy_images
            and destination.is_file()
            and source.is_file()
            and filecmp.cmp(source, destination, shallow=False)
        ):
            return
        raise FileExistsError(
            f"Refusing to replace existing image {destination}; use a fresh output directory"
        )
    if copy_images:
        shutil.copy2(source, destination)
        return
    try:
        destination.symlink_to(source.resolve())
    except OSError as exc:
        raise OSError(
            f"Could not create symlink {destination} -> {source}. "
            "On systems without symlink permission, retry with --copy-images."
        ) from exc


def export_split(
    output_dir: Path,
    split: str,
    selected_ids: list[str],
    records: dict[str, dict[str, Any]],
    image_index: dict[str, Path],
    copy_images: bool,
    progress_interval: int = 500,
) -> dict[str, int]:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    images_json: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    positives = negatives = annotation_id = 0

    for coco_image_id, source_id in enumerate(selected_ids, start=1):
        if coco_image_id == 1 or coco_image_id % progress_interval == 0:
            print(
                f"[prepare] Exporting {split}: {coco_image_id}/{len(selected_ids)} images",
                flush=True,
            )
        source = image_index[source_id]
        filename = f"{source_id}{source.suffix.lower()}"
        link_image(source, split_dir / filename, copy_images)
        width, height = read_image_size(source)
        images_json.append(
            {"id": coco_image_id, "file_name": filename, "width": width, "height": height}
        )

        image_record = records[source_id]
        if image_record["target"] == 0:
            negatives += 1
            continue
        positives += 1
        for x, y, box_width, box_height in image_record["boxes"]:
            if x < 0 or y < 0 or x + box_width > width or y + box_height > height:
                raise ValueError(
                    f"Box outside image bounds for {source_id}: "
                    f"box={[x, y, box_width, box_height]}, image={(width, height)}"
                )
            annotation_id += 1
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": coco_image_id,
                    "category_id": 1,
                    "bbox": [x, y, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                }
            )

    coco = {
        "info": {"description": f"RSNA Pneumonia Stage 2 {split} split", "version": "1.0"},
        "licenses": [],
        "images": images_json,
        "categories": [{"id": 1, "name": "Lung Opacity", "supercategory": "finding"}],
        "annotations": annotations,
    }
    with (split_dir / "_annotations.coco.json").open("w", encoding="utf-8") as stream:
        json.dump(coco, stream, separators=(",", ":"))
    return {"images": len(images_json), "positive_images": positives, "negative_images": negatives,
            "boxes": len(annotations)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument(
        "--seed", type=int, default=42, help="Used only when creating a new manifest"
    )
    parser.add_argument("--group-map-csv", type=Path)
    parser.add_argument("--group-map-image-column", default="image_id")
    parser.add_argument("--group-map-group-column", default="group_id")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "valid"])
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-valid-images", type=int)
    parser.add_argument("--max-test-images", type=int)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        choices=TRAIN_FRACTIONS,
        help="Nested fraction of the fixed train split to export (e.g. 0.25, 0.5, 0.75, 1.0)",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy instead of symlinking source images",
    )
    parser.add_argument(
        "--progress-every", type=int, default=500,
        help="Print split export progress after this many images",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(set(args.splits)) != len(args.splits):
        raise ValueError("--splits contains duplicates")
    for cap in (args.max_train_images, args.max_valid_images, args.max_test_images):
        if cap is not None and cap <= 0:
            raise ValueError("Image caps must be positive")
    if args.progress_every <= 0:
        raise ValueError("--progress-every must be positive")

    print(
        f"[prepare] Starting one dataset preparation pass; train fraction="
        f"{args.train_fraction:.0%}, splits={','.join(args.splits)}",
        flush=True,
    )
    records = read_labels(args.labels_csv)
    image_index = index_images(args.images_dir)
    missing_images = sorted(set(records) - set(image_index))
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} labeled images are missing; examples: {missing_images[:5]}"
        )
    print("[prepare] Assigning fixed train/valid/test membership", flush=True)
    groups = read_group_map(
        args.group_map_csv,
        records,
        args.group_map_image_column,
        args.group_map_group_column,
    )
    manifest_path = args.manifest_path or args.output_dir.parent / "rsna_split_manifest.csv"
    if manifest_path.exists():
        split_by_image = load_manifest(manifest_path, records, groups)
        created_manifest = False
    else:
        split_by_image = create_manifest(records, groups, args.seed)
        save_manifest(manifest_path, records, groups, split_by_image, args.seed)
        created_manifest = True

    cap_by_split = {
        "train": args.max_train_images,
        "valid": args.max_valid_images,
        "test": args.max_test_images,
    }
    summary: dict[str, Any] = {
        "source_labels_csv": str(args.labels_csv),
        "source_images_dir": str(args.images_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "labels_csv_sha256": sha256_file(args.labels_csv),
        "manifest_created_this_run": created_manifest,
        "split_seed": args.seed if created_manifest else "read from manifest",
        "split_strategy": "stratified_group" if args.group_map_csv else "stratified_image_id",
        "train_fraction": args.train_fraction,
        "fraction_seed": args.seed,
        "exported_splits": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        ids = sorted(
            image_id for image_id, assigned in split_by_image.items() if assigned == split
        )
        if split == "train":
            ids, ranks = select_train_fraction(ids, records, args.train_fraction, args.seed)
            subset_manifest = args.output_dir / "train_fraction_manifest.csv"
            save_subset_manifest(
                subset_manifest,
                [image_id for image_id, assigned in split_by_image.items() if assigned == "train"],
                records,
                ranks,
                ids,
                args.train_fraction,
                args.seed,
            )
            summary["train_fraction_manifest"] = str(subset_manifest)
        cap_seed = args.seed + SPLITS.index(split) * 1009
        ids = stratified_cap(ids, records, cap_by_split[split], cap_seed)
        split_summary = export_split(
            args.output_dir, split, ids, records, image_index, args.copy_images,
            args.progress_every,
        )
        summary["exported_splits"][split] = split_summary
        print(
            f"{split}: {split_summary['images']} images, "
            f"{split_summary['positive_images']} positive, "
            f"{split_summary['negative_images']} negative, "
            f"{split_summary['boxes']} boxes",
            flush=True,
        )

    summary["train_fraction_manifest_sha256"] = (
        sha256_file(args.output_dir / "train_fraction_manifest.csv")
        if "train" in args.splits
        else None
    )
    summary["manifest_split_counts"] = {
        split: sum(value == split for value in split_by_image.values()) for split in SPLITS
    }
    with (args.output_dir / "dataset_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"COCO dataset: {args.output_dir}", flush=True)
    print(f"Split manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[prepare_dataset] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

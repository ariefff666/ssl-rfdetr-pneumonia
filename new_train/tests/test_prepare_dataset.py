"""Unit tests for new_train.prepare_dataset."""

from __future__ import annotations

import csv
import json
import struct
import tempfile
import unittest
from pathlib import Path

from new_train.prepare_dataset import (
    build_split_manifest,
    prepare_coco_dataset,
    read_rsna_labels,
    select_nested_train_fraction,
)


def _write_minimal_png(path: Path, width: int = 1024, height: int = 1024) -> None:
    """Write a valid minimal PNG header with an IHDR chunk (no Pillow required)."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + ihdr_chunk)


def _create_synthetic_rsna(root: Path, n_pos: int = 20, n_neg: int = 80, reverse_csv: bool = False) -> tuple[Path, Path]:
    images_dir = root / "stage_2_train_images_png"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    for i in range(n_pos):
        pid = f"pos_{i:04d}"
        _write_minimal_png(images_dir / f"{pid}.png", 1024, 1024)
        rows.append({"patientId": pid, "x": "100", "y": "120", "width": "200", "height": "220", "Target": "1"})
        if i % 3 == 0:
            # Multi-box positive image
            rows.append({"patientId": pid, "x": "400", "y": "420", "width": "150", "height": "160", "Target": "1"})

    for i in range(n_neg):
        pid = f"neg_{i:04d}"
        _write_minimal_png(images_dir / f"{pid}.png", 1024, 1024)
        rows.append({"patientId": pid, "x": "", "y": "", "width": "", "height": "", "Target": "0"})

    if reverse_csv:
        rows.reverse()

    csv_path = root / "stage_2_train_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["patientId", "x", "y", "width", "height", "Target"])
        writer.writeheader()
        writer.writerows(rows)

    return csv_path, images_dir


class PrepareDatasetTests(unittest.TestCase):
    def test_split_is_constant_regardless_of_csv_row_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_a, _ = _create_synthetic_rsna(root / "a", n_pos=20, n_neg=80, reverse_csv=False)
            csv_b, _ = _create_synthetic_rsna(root / "b", n_pos=20, n_neg=80, reverse_csv=True)

            manifest_a = build_split_manifest(read_rsna_labels(csv_a), seed=42)
            manifest_b = build_split_manifest(read_rsna_labels(csv_b), seed=42)
            self.assertEqual(manifest_a, manifest_b)

    def test_natural_distribution_preserved_and_not_balanced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, images_dir = _create_synthetic_rsna(root / "raw", n_pos=20, n_neg=80)
            out_dir = root / "coco_100"
            manifest_path = root / "rsna_split_manifest.csv"

            summary = prepare_coco_dataset(
                labels_csv=csv_path,
                images_dir=images_dir,
                output_dir=out_dir,
                manifest_path=manifest_path,
                fraction=1.0,
                seed=42,
                copy_images=True,
            )

            self.assertFalse(summary["balanced"])
            # 80/10/10 split of 20 pos + 80 neg -> train: 16 pos + 64 neg = 80 (20% positive, NOT 50% balanced)
            self.assertEqual(summary["splits"]["train"]["positive_images"], 16)
            self.assertEqual(summary["splits"]["train"]["negative_images"], 64)
            self.assertEqual(summary["splits"]["valid"]["positive_images"], 2)
            self.assertEqual(summary["splits"]["valid"]["negative_images"], 8)
            self.assertEqual(summary["splits"]["test"]["positive_images"], 2)
            self.assertEqual(summary["splits"]["test"]["negative_images"], 8)

            # Verify negative images exist in COCO images with 0 annotations
            valid_coco = json.loads((out_dir / "valid" / "_annotations.coco.json").read_text(encoding="utf-8"))
            self.assertEqual(len(valid_coco["images"]), 10)
            annotated_ids = {ann["image_id"] for ann in valid_coco["annotations"]}
            self.assertEqual(len(annotated_ids), 2)

    def test_nested_fractions_and_identical_valid_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, images_dir = _create_synthetic_rsna(root / "raw", n_pos=20, n_neg=80)
            manifest_path = root / "rsna_split_manifest.csv"

            train_sets: dict[float, set[str]] = {}
            valid_sets: dict[float, set[str]] = {}
            test_sets: dict[float, set[str]] = {}

            for frac in (0.25, 0.50, 0.75, 1.0):
                out_dir = root / f"coco_{int(frac * 100)}"
                prepare_coco_dataset(
                    labels_csv=csv_path,
                    images_dir=images_dir,
                    output_dir=out_dir,
                    manifest_path=manifest_path,
                    fraction=frac,
                    seed=42,
                    copy_images=True,
                )
                for split, store in (("train", train_sets), ("valid", valid_sets), ("test", test_sets)):
                    coco = json.loads((out_dir / split / "_annotations.coco.json").read_text(encoding="utf-8"))
                    store[frac] = {img["file_name"] for img in coco["images"]}

            # Strictly nested train fractions
            self.assertTrue(train_sets[0.25] < train_sets[0.50] < train_sets[0.75] < train_sets[1.0])
            # Valid & test strictly identical across all fractions
            for frac in (0.50, 0.75, 1.0):
                self.assertEqual(valid_sets[0.25], valid_sets[frac])
                self.assertEqual(test_sets[0.25], test_sets[frac])

    def test_smoke_caps_include_both_positive_and_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, images_dir = _create_synthetic_rsna(root / "raw", n_pos=40, n_neg=160)
            out_dir = root / "coco_smoke"
            manifest_path = root / "rsna_split_manifest.csv"

            summary = prepare_coco_dataset(
                labels_csv=csv_path,
                images_dir=images_dir,
                output_dir=out_dir,
                manifest_path=manifest_path,
                fraction=1.0,
                seed=42,
                max_train_images=20,
                max_valid_images=10,
                max_test_images=10,
                copy_images=True,
            )
            self.assertEqual(summary["splits"]["train"]["images"], 20)
            self.assertGreater(summary["splits"]["train"]["positive_images"], 0)
            self.assertGreater(summary["splits"]["train"]["negative_images"], 0)
            self.assertEqual(summary["splits"]["valid"]["images"], 10)
            self.assertGreater(summary["splits"]["valid"]["positive_images"], 0)
            self.assertGreater(summary["splits"]["valid"]["negative_images"], 0)

    def test_select_nested_train_fraction_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, _ = _create_synthetic_rsna(root / "raw", n_pos=20, n_neg=80)
            manifest = build_split_manifest(read_rsna_labels(csv_path), seed=42)
            s25 = set(select_nested_train_fraction(manifest, 0.25))
            s50 = set(select_nested_train_fraction(manifest, 0.50))
            self.assertEqual(len(s25), 20)  # 4 pos + 16 neg
            self.assertEqual(len(s50), 40)  # 8 pos + 32 neg
            self.assertTrue(s25.issubset(s50))

    def test_optional_balanced_train_keeps_valid_and_test_natural(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, images_dir = _create_synthetic_rsna(root / "raw", n_pos=20, n_neg=80)
            manifest_path = root / "rsna_split_manifest.csv"

            summary_nat = prepare_coco_dataset(
                labels_csv=csv_path,
                images_dir=images_dir,
                output_dir=root / "coco_nat",
                manifest_path=manifest_path,
                fraction=1.0,
                seed=42,
                copy_images=True,
                balanced=False,
            )
            summary_bal = prepare_coco_dataset(
                labels_csv=csv_path,
                images_dir=images_dir,
                output_dir=root / "coco_bal",
                manifest_path=manifest_path,
                fraction=1.0,
                seed=42,
                copy_images=True,
                balanced=True,
            )

            self.assertFalse(summary_nat["balanced"])
            self.assertTrue(summary_bal["balanced"])
            # Balanced train is 1:1 (16 pos + 16 neg)
            self.assertEqual(summary_bal["splits"]["train"]["positive_images"], 16)
            self.assertEqual(summary_bal["splits"]["train"]["negative_images"], 16)
            # Valid & test stay strictly natural and identical to the natural dataset
            self.assertEqual(summary_bal["splits"]["valid"], summary_nat["splits"]["valid"])
            self.assertEqual(summary_bal["splits"]["test"], summary_nat["splits"]["test"])


if __name__ == "__main__":
    unittest.main()

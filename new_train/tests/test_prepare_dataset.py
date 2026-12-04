from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
prepare_dataset = importlib.import_module("new_train.prepare_dataset")


class PrepareDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir()
        self.labels_csv = self.root / "labels.csv"
        with self.labels_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=("patientId", "Target", "x", "y", "width", "height")
            )
            writer.writeheader()
            for index in range(100):
                image_id = f"image-{index:03d}"
                Image.new("L", (32, 24), color=index).save(self.images_dir / f"{image_id}.png")
                positive = index >= 80
                writer.writerow(
                    {
                        "patientId": image_id,
                        "Target": int(positive),
                        "x": 3 if positive else "",
                        "y": 4 if positive else "",
                        "width": 12 if positive else "",
                        "height": 10 if positive else "",
                    }
                )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def run_prepare(self, output_dir: Path, manifest_path: Path) -> None:
        argv = [
            "prepare_dataset.py",
            "--labels-csv",
            str(self.labels_csv),
            "--images-dir",
            str(self.images_dir),
            "--output-dir",
            str(output_dir),
            "--manifest-path",
            str(manifest_path),
            "--splits",
            "train",
            "valid",
            "--max-train-images",
            "8",
            "--copy-images",
        ]
        with patch.object(sys, "argv", argv):
            self.assertEqual(prepare_dataset.main(), 0)

    def test_exports_negatives_and_reuses_fixed_manifest(self) -> None:
        manifest_path = self.root / "fixed_split.csv"
        first_output = self.root / "export_first"
        self.run_prepare(first_output, manifest_path)

        first_summary = json.loads((first_output / "dataset_summary.json").read_text())
        self.assertTrue(first_summary["manifest_created_this_run"])
        self.assertEqual(first_summary["exported_splits"]["train"]["images"], 8)
        self.assertEqual(first_summary["exported_splits"]["valid"]["images"], 10)
        self.assertGreater(first_summary["exported_splits"]["valid"]["positive_images"], 0)
        self.assertGreater(first_summary["exported_splits"]["valid"]["negative_images"], 0)

        valid_coco = json.loads(
            (first_output / "valid" / "_annotations.coco.json").read_text()
        )
        annotated_image_ids = {annotation["image_id"] for annotation in valid_coco["annotations"]}
        image_ids = {image["id"] for image in valid_coco["images"]}
        self.assertTrue(annotated_image_ids.issubset(image_ids))
        self.assertLess(len(annotated_image_ids), len(image_ids))
        self.assertTrue((first_output / "valid" / valid_coco["images"][0]["file_name"]).is_file())

        # A stopped preparation can be rerun in-place when the copied images match.
        self.run_prepare(first_output, manifest_path)

        second_output = self.root / "export_second"
        self.run_prepare(second_output, manifest_path)
        second_summary = json.loads((second_output / "dataset_summary.json").read_text())
        self.assertFalse(second_summary["manifest_created_this_run"])

        first_valid_names = sorted(
            image["file_name"] for image in valid_coco["images"]
        )
        second_valid = json.loads(
            (second_output / "valid" / "_annotations.coco.json").read_text()
        )
        second_valid_names = sorted(image["file_name"] for image in second_valid["images"])
        self.assertEqual(first_valid_names, second_valid_names)

    def test_train_fractions_are_reproducible_and_nested(self) -> None:
        records = {
            f"image-{index:03d}": {"target": int(index >= 40), "boxes": []}
            for index in range(100)
        }
        train_ids = list(records)
        subsets = {
            fraction: set(
                prepare_dataset.select_train_fraction(train_ids, records, fraction, 42)[0]
            )
            for fraction in (0.25, 0.5, 0.75, 1.0)
        }
        self.assertTrue(subsets[0.25] < subsets[0.5])
        self.assertTrue(subsets[0.5] < subsets[0.75])
        self.assertTrue(subsets[0.75] < subsets[1.0])
        self.assertEqual(len(subsets[0.25]), 25)
        self.assertEqual(len(subsets[0.5]), 50)
        self.assertEqual(len(subsets[0.75]), 75)
        self.assertEqual(len(subsets[1.0]), 100)
        repeated, _ = prepare_dataset.select_train_fraction(train_ids, records, 0.5, 42)
        self.assertEqual(subsets[0.5], set(repeated))

    def test_train_fraction_preserves_original_class_proportions(self) -> None:
        records = {
            f"image-{index:03d}": {"target": int(index >= 80), "boxes": []}
            for index in range(100)
        }
        selected, _ = prepare_dataset.select_train_fraction(list(records), records, 0.5, 42)
        positive = sum(records[image_id]["target"] == 1 for image_id in selected)
        negative = len(selected) - positive
        self.assertEqual((positive, negative), (10, 40))


if __name__ == "__main__":
    unittest.main()

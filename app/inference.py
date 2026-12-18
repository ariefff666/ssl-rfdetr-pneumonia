"""RF-DETR inference engine, authentic RSNA demo preset store, and official RSNA GT evaluator.

Operating modes (100% transparent, zero fabricated boxes):
  1. **Live RF-DETR Checkpoint Inference** (CUDA RTX 3050 / CPU):
     Automatically activated whenever ``torch`` + ``rfdetr`` are installed and local
     ``checkpoint_best_rsna.pth`` weights exist under ``models/frac{25,50,75,100}/{baseline,ssl,supervised}/``.
     Works on ANY uploaded PNG/JPG/DICOM image, including real hospital CXRs.
  2. **Recorded RSNA Evaluation Cache (Built-in Unseen Cases)**:
     For the curated real unseen RSNA Validation/Test images bundled in ``sample_data/``
     (and their Part-10 DICOM ``.dcm`` counterparts), serves exact recorded predictions
     across all 12 trained models directly from ``outputs/new_train/frac*/eval/rsna_*_{valid,test}.json``.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.dicom_utils import write_sample_dicom
from new_train.rsna_metrics import (
    RSNA_IOU_THRESHOLDS,
    compute_iou,
    score_image_rsna,
)

MODES: tuple[str, ...] = ("baseline", "ssl", "supervised")
FRACTIONS: tuple[int, ...] = (25, 50, 75, 100)

MODE_META: dict[str, dict[str, str]] = {
    "baseline": {
        "name": "Baseline (DINOv2 COCO)",
        "short": "Baseline",
        "color": "#0284C7",
        "badge_bg": "#E0F2FE",
        "desc": "RF-DETR Small bawaan dengan bobot pralatih COCO utuh.",
    },
    "ssl": {
        "name": "Continual SSL (DINOv2-CXR)",
        "short": "Continual SSL",
        "color": "#059669",
        "badge_bg": "#D1FAE5",
        "desc": "Backbone DINOv2-CXR Patch-16 hasil continual SSL 100 epoch.",
    },
    "supervised": {
        "name": "Supervised (ImageNet ViT-S/16)",
        "short": "Supervised",
        "color": "#D97706",
        "badge_bg": "#FEF3C7",
        "desc": "Pembanding ViT-S/16 terawasi ImageNet-21K→1K dipetakan ke RF-DETR.",
    },
}

# Exact verified unseen RSNA images present in sample_data/stage_2_train_images/
CURATED_CASES: list[dict[str, Any]] = [
    {
        "id": "rsna_valid_1137",
        "patient_id": "7a5c7e58-8094-4ce4-94fa-e5e3e2fce6ab",
        "split": "valid",
        "image_id": "1137",
        "title": "Kasus 1 — Lung Opacity Paru Kanan (Unseen Valid)",
        "clinical_class": "Lung Opacity",
        "target": 1,
        "summary": "Opasitas fokal paru kanan (1 kotak GT). Memperlihatkan perbedaan lokalisasi antar 3 inisialisasi.",
        "dicom_file": "sample_cxr_opacity_7a5c7e58.dcm",
        "dicom_meta": {"modality": "CR", "view_position": "PA", "patient_sex": "M", "patient_age": "058Y"},
    },
    {
        "id": "rsna_valid_2593",
        "patient_id": "fa4c19ae-e145-40e1-9ed1-0e5383808bad",
        "split": "valid",
        "image_id": "2593",
        "title": "Kasus 2 — Negatif (Not Normal / Tanpa Opasitas)",
        "clinical_class": "No Lung Opacity / Not Normal",
        "target": 0,
        "summary": "Citra negatif menantang: Continual SSL bebas alarm palsu (TN) pada ambang 0,30, sedangkan Baseline & Supervised memicu FP.",
        "dicom_file": "sample_cxr_negative_fa4c19ae.dcm",
        "dicom_meta": {"modality": "DX", "view_position": "AP", "patient_sex": "F", "patient_age": "044Y"},
    },
    {
        "id": "rsna_valid_2535",
        "patient_id": "f57af871-f713-436b-85b3-58e686c685f2",
        "split": "valid",
        "image_id": "2535",
        "title": "Kasus 3 — Opasitas Basal Samar (Sensitif Ambang)",
        "clinical_class": "Lung Opacity",
        "target": 1,
        "summary": "Lesi basal samar (1 kotak GT). Mengilustrasikan efek pergeseran slider confidence threshold 0,25–0,35.",
        "dicom_file": "sample_cxr_basal_f57af871.dcm",
        "dicom_meta": {"modality": "CR", "view_position": "AP", "patient_sex": "M", "patient_age": "063Y"},
    },
    {
        "id": "rsna_test_2200",
        "patient_id": "d7c45e0a-4ca6-4b22-a45b-42d2f786c313",
        "split": "test",
        "image_id": "2200",
        "title": "Kasus 4 — Paru Normal Bersih (Unseen Test)",
        "clinical_class": "Normal",
        "target": 0,
        "summary": "Citra sehat dari split uji lokal (0 kotak GT). Seluruh tiga model memverifikasi status negatif bersih.",
        "dicom_file": "sample_cxr_normal_d7c45e0a.dcm",
        "dicom_meta": {"modality": "CR", "view_position": "PA", "patient_sex": "F", "patient_age": "031Y"},
    },
]


def _image_pixel_sha256(img: Image.Image) -> str:
    """Hash normalized 128x128 grayscale thumbnail so PNG and its .dcm export match seamlessly."""
    thumb = img.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    return hashlib.sha256(thumb.tobytes()).hexdigest()


def _parse_boxes_xywh_field(raw: str) -> list[list[float]]:
    """Parse sample_manifest.csv ``boxes_xywh`` into xyxy boxes."""
    if not raw or not raw.strip():
        return []
    boxes: list[list[float]] = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = json.loads(part)
        if len(vals) == 4:
            x, y, w, h = [float(v) for v in vals]
            boxes.append([x, y, x + w, y + h])
    return boxes


class InferenceEngine:
    """Manages local RF-DETR checkpoints, real recorded RSNA sample cache, and RSNA metrics."""

    def __init__(self, repo_root: Path | None = None, models_dir: Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        env_models = os.environ.get("RFDETR_MODELS_DIR", "").strip()
        self.models_dir = Path(models_dir) if models_dir else (
            Path(env_models) if env_models else self.repo_root / "models"
        )
        self.sample_img_dir = self.repo_root / "sample_data" / "stage_2_train_images"
        self.sample_manifest = self.repo_root / "sample_data" / "sample_manifest.csv"
        self.eval_root = self.repo_root / "outputs" / "new_train"
        self.report_path = self.eval_root / "cross_fraction" / "cross_fraction_report.json"
        self.dicom_sample_dir = self.repo_root / "app" / "static" / "samples"

        self._loaded_models: dict[tuple[int, str], Any] = {}
        self._model_lock = threading.Lock()
        self._eval_json_cache: dict[tuple[int, str, str], dict[str, Any]] = {}
        self._report_cache: dict[str, Any] | None = None
        self._sample_index: dict[str, dict[str, Any]] = {}
        self._hash_to_sample_id: dict[str, str] = {}

        self.torch_available = False
        self.cuda_available = False
        self.gpu_name: str | None = None
        self.rfdetr_available = False
        self.pydicom_available = False
        self._probe_runtime()
        self._init_samples()

    def _probe_runtime(self) -> None:
        try:
            import torch  # noqa: F401
            self.torch_available = True
            self.cuda_available = bool(torch.cuda.is_available())
            if self.cuda_available:
                self.gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            pass
        try:
            import rfdetr  # noqa: F401
            self.rfdetr_available = True
        except Exception:
            pass
        try:
            import pydicom  # noqa: F401
            self.pydicom_available = True
        except Exception:
            pass

    def _eval_dir_for_fraction(self, fraction: int) -> Path:
        if fraction == 50 and (self.eval_root / "frac50_new" / "eval").is_dir():
            return self.eval_root / "frac50_new" / "eval"
        return self.eval_root / f"frac{fraction}" / "eval"

    def _init_samples(self) -> None:
        gt_by_pid: dict[str, list[list[float]]] = {}
        if self.sample_manifest.is_file():
            with open(self.sample_manifest, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    gt_by_pid[row["patientId"]] = _parse_boxes_xywh_field(row.get("boxes_xywh", ""))

        self.dicom_sample_dir.mkdir(parents=True, exist_ok=True)
        for spec in CURATED_CASES:
            png_path = self.sample_img_dir / f"{spec['patient_id']}.png"
            if not png_path.is_file():
                continue
            with Image.open(png_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                phash = _image_pixel_sha256(rgb)
                dcm_path = self.dicom_sample_dir / spec["dicom_file"]
                if not dcm_path.is_file():
                    dm = spec["dicom_meta"]
                    write_sample_dicom(
                        rgb,
                        dcm_path,
                        patient_id=spec["patient_id"],
                        modality=dm["modality"],
                        view_position=dm["view_position"],
                        patient_sex=dm["patient_sex"],
                        patient_age=dm["patient_age"],
                    )

            gt_xyxy = gt_by_pid.get(spec["patient_id"], [])
            entry = {
                **spec,
                "png_path": str(png_path),
                "dcm_path": str(dcm_path),
                "width": w,
                "height": h,
                "gt_boxes_xyxy": gt_xyxy,
                "gt_boxes_xywh": [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in gt_xyxy],
                "pixel_hash": phash,
            }
            self._sample_index[spec["id"]] = entry
            self._hash_to_sample_id[phash] = spec["id"]

    def discover_checkpoints(self) -> dict[str, dict[str, str | None]]:
        """Scan ``models/frac{f}/{mode}/checkpoint_best_rsna.pth`` (and common aliases)."""
        out: dict[str, dict[str, str | None]] = {}
        preferred = ("checkpoint_best_rsna.pth", "checkpoint_best_total.pth", "checkpoint_best_ema.pth")
        for f in FRACTIONS:
            out[str(f)] = {}
            for m in MODES:
                found: Path | None = None
                candidates_dirs = [
                    self.models_dir / f"frac{f}" / m,
                    self.models_dir / f"frac{f}" / f"rfdetr-new-frac{f}-{m}-s42",
                    self.models_dir / f"frac{f}" / "checkpoints" / "new_train" / f"rfdetr-new-frac{f}-{m}-s42",
                    self.models_dir / "checkpoints" / "new_train" / f"rfdetr-new-frac{f}-{m}-s42",
                    self.models_dir / f"rfdetr-new-frac{f}-{m}-s42",
                    self.repo_root / "outputs" / "new_train" / (f"frac{f}_new" if f == 50 else f"frac{f}") / "checkpoints" / m,
                ]
                for cdir in candidates_dirs:
                    if not cdir.is_dir():
                        continue
                    for fname in preferred:
                        p = cdir / fname
                        if p.is_file():
                            found = p
                            break
                    if found:
                        break
                out[str(f)][m] = str(found) if found else None
        return out

    def get_status(self) -> dict[str, Any]:
        ckpts = self.discover_checkpoints()
        ready_live: dict[str, list[str]] = {}
        for f_str, mdict in ckpts.items():
            ready_live[f_str] = [m for m, p in mdict.items() if p is not None]
        any_ckpt = any(len(v) > 0 for v in ready_live.values())
        live_ready = bool(self.torch_available and self.rfdetr_available and any_ckpt)
        return {
            "live_inference_ready": live_ready,
            "torch_available": self.torch_available,
            "rfdetr_available": self.rfdetr_available,
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "pydicom_available": self.pydicom_available,
            "dicom_support": "pydicom" if self.pydicom_available else "builtin_uncompressed",
            "models_dir": str(self.models_dir),
            "available_checkpoints": ready_live,
            "fractions": list(FRACTIONS),
            "modes": MODE_META,
            "sample_count": len(self._sample_index),
        }

    def list_samples(self) -> list[dict[str, Any]]:
        out = []
        for sid, s in self._sample_index.items():
            out.append({
                "id": sid,
                "patient_id": s["patient_id"],
                "split": s["split"],
                "title": s["title"],
                "clinical_class": s["clinical_class"],
                "target": s["target"],
                "summary": s["summary"],
                "width": s["width"],
                "height": s["height"],
                "gt_boxes_xyxy": s["gt_boxes_xyxy"],
                "gt_boxes_xywh": s["gt_boxes_xywh"],
                "dicom_file": s["dicom_file"],
            })
        return out

    def get_sample(self, sample_id: str) -> dict[str, Any] | None:
        return self._sample_index.get(sample_id)

    def get_cross_fraction_report(self) -> dict[str, Any]:
        if self._report_cache is None and self.report_path.is_file():
            self._report_cache = json.loads(self.report_path.read_text(encoding="utf-8"))
        return self._report_cache or {}

    def _get_eval_json(self, fraction: int, mode: str, split: str) -> dict[str, Any] | None:
        key = (fraction, mode, split)
        if key not in self._eval_json_cache:
            ep = self._eval_dir_for_fraction(fraction) / f"rsna_{mode}_{split}.json"
            if ep.is_file():
                self._eval_json_cache[key] = json.loads(ep.read_text(encoding="utf-8"))
            else:
                self._eval_json_cache[key] = {}
        return self._eval_json_cache[key] or None

    def get_optimal_conf_threshold(self, fraction: int, mode: str) -> float:
        report = self.get_cross_fraction_report()
        try:
            return float(report["evals"]["test"][str(fraction)][mode]["summary"]["conf_threshold"])
        except Exception:
            return 0.30

    def _evict_other_fractions(self, keep_fraction: int) -> None:
        """Free VRAM from models belonging to other fractions (critical on 4 GB RTX 3050)."""
        stale_keys = [k for k in self._loaded_models if k[0] != keep_fraction]
        if not stale_keys:
            return
        for k in stale_keys:
            del self._loaded_models[k]
        gc.collect()
        if self.cuda_available:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _load_live_model(self, fraction: int, mode: str) -> Any | None:
        if not (self.torch_available and self.rfdetr_available):
            return None
        key = (fraction, mode)
        with self._model_lock:
            if key in self._loaded_models:
                return self._loaded_models[key]
            ckpts = self.discover_checkpoints()
            ckpt_str = ckpts.get(str(fraction), {}).get(mode)
            if not ckpt_str:
                return None

            self._evict_other_fractions(fraction)

            from new_train.evaluate import load_rfdetr_for_inference

            # Match new_train/evaluate.py exact loading path (prefer RFDETR.from_checkpoint)
            try:
                model, _ = load_rfdetr_for_inference(Path(ckpt_str), resolution=None)
            except Exception:
                model, _ = load_rfdetr_for_inference(Path(ckpt_str), resolution=512)
            self._loaded_models[key] = model
            return model

    def _run_live_model_on_image(self, model: Any, pil_img: Image.Image) -> tuple[list[list[float]], float]:
        import torch
        from new_train.evaluate import extract_foreground_predictions

        rgb_img = pil_img.convert("RGB")
        with self._model_lock:
            t0 = time.perf_counter()
            with torch.inference_mode():
                det = model.predict(rgb_img, threshold=0.05)
            if self.cuda_available:
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes = extract_foreground_predictions(det, target_class_id=0, max_dets_per_image=300)
        boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
        return boxes, elapsed_ms

    def predict(
        self,
        pil_img: Image.Image,
        fraction: int = 100,
        modes: list[str] | None = None,
        conf_threshold: float | None = None,
        use_optimal_thresholds: bool = False,
        sample_id: str | None = None,
    ) -> dict[str, Any]:
        """Run 1–3 RF-DETR modes on ``pil_img`` using live checkpoints or verified RSNA cache."""
        if fraction not in FRACTIONS:
            fraction = 100
        sel_modes = [m for m in (modes or list(MODES)) if m in MODES]
        if not sel_modes:
            sel_modes = list(MODES)

        # Check if uploaded image matches one of the curated unseen RSNA cases (PNG or DICOM!)
        matched_sample = self._sample_index.get(sample_id) if sample_id else None
        if matched_sample is None:
            phash = _image_pixel_sha256(pil_img)
            sid = self._hash_to_sample_id.get(phash)
            if sid:
                matched_sample = self._sample_index.get(sid)

        results: dict[str, dict[str, Any]] = {}
        any_missing_live = False

        for mode in sel_modes:
            thr = (
                self.get_optimal_conf_threshold(fraction, mode)
                if use_optimal_thresholds or conf_threshold is None
                else float(conf_threshold)
            )
            model = self._load_live_model(fraction, mode)
            if model is not None:
                raw_boxes, latency_ms = self._run_live_model_on_image(model, pil_img)
                source = "live_gpu" if self.cuda_available else "live_cpu"
            elif matched_sample is not None:
                ev = self._get_eval_json(fraction, mode, matched_sample["split"])
                iid = matched_sample["image_id"]
                raw_boxes = list(ev.get("predictions", {}).get(iid, [])) if ev else []
                raw_boxes.sort(key=lambda b: float(b[4]), reverse=True)
                fps = float(ev.get("inference_fps", 6.8)) if ev else 6.8
                latency_ms = round(1000.0 / max(fps, 0.1), 1)
                source = "recorded_rsna_eval"
            else:
                raw_boxes = []
                latency_ms = 0.0
                source = "checkpoint_required"
                any_missing_live = True

            filtered = [
                {
                    "x1": round(float(b[0]), 2),
                    "y1": round(float(b[1]), 2),
                    "x2": round(float(b[2]), 2),
                    "y2": round(float(b[3]), 2),
                    "w": round(float(b[2]) - float(b[0]), 2),
                    "h": round(float(b[3]) - float(b[1]), 2),
                    "score": round(float(b[4]), 4),
                    "label": "Lung Opacity",
                }
                for b in raw_boxes
                if float(b[4]) >= thr
            ]
            # Keep top detections >= 0.05 so client slider can also inspect sensitivity
            all_candidates = [
                {
                    "x1": round(float(b[0]), 2),
                    "y1": round(float(b[1]), 2),
                    "x2": round(float(b[2]), 2),
                    "y2": round(float(b[3]), 2),
                    "w": round(float(b[2]) - float(b[0]), 2),
                    "h": round(float(b[3]) - float(b[1]), 2),
                    "score": round(float(b[4]), 4),
                    "label": "Lung Opacity",
                }
                for b in raw_boxes[:25]
                if float(b[4]) >= 0.05
            ]

            results[mode] = {
                "mode": mode,
                "name": MODE_META[mode]["name"],
                "color": MODE_META[mode]["color"],
                "source": source,
                "conf_threshold": round(thr, 3),
                "optimal_valid_conf": self.get_optimal_conf_threshold(fraction, mode),
                "latency_ms": round(latency_ms, 1),
                "num_detections": len(filtered),
                "max_confidence": round(max((b["score"] for b in all_candidates), default=0.0), 4),
                "boxes": filtered,
                "all_candidates": all_candidates,
            }

        return {
            "fraction": fraction,
            "width": pil_img.width,
            "height": pil_img.height,
            "matched_sample_id": matched_sample["id"] if matched_sample else None,
            "matched_gt_boxes": matched_sample["gt_boxes_xyxy"] if matched_sample else [],
            "checkpoint_required": any_missing_live,
            "results": results,
        }

    def evaluate_against_gt(
        self,
        pred_payload: dict[str, Any],
        gt_boxes_xyxy: list[list[float]],
    ) -> dict[str, Any]:
        """Compute official RSNA AP@[0.40:0.75], per-IoU precision, TP/FP/FN@50, and F1@50 per mode."""
        eval_out: dict[str, Any] = {}
        for mode, mres in pred_payload["results"].items():
            pboxes = [[b["x1"], b["y1"], b["x2"], b["y2"], b["score"]] for b in mres["boxes"]]
            sc = score_image_rsna(pboxes, gt_boxes_xyxy, iou_thresholds=RSNA_IOU_THRESHOLDS)

            tp = int(sc["tp_50"])
            fp = int(sc["fp_50"])
            fn = int(sc["fn_50"])
            prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gt_boxes_xyxy) == 0 and fp == 0 else 0.0)
            rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(gt_boxes_xyxy) == 0 and fp == 0 else 0.0)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            box_ious = []
            for pb in pboxes:
                best = max((compute_iou(pb[:4], gb) for gb in gt_boxes_xyxy), default=0.0)
                box_ious.append(round(best, 4))
            max_iou = round(max(box_ious, default=0.0), 4)

            if len(gt_boxes_xyxy) == 0 and len(pboxes) == 0:
                status_label = "True Negative (Bersih)"
            elif len(gt_boxes_xyxy) == 0 and len(pboxes) > 0:
                status_label = f"False Positive ({len(pboxes)} alarm palsu)"
            elif tp > 0 and fn == 0 and fp == 0:
                status_label = f"Deteksi Tepat (Maks IoU {max_iou:.2f})"
            elif tp > 0:
                status_label = f"Terdeteksi Parsial (TP={tp}, FP={fp}, FN={fn})"
            elif len(pboxes) == 0:
                status_label = "Tidak Terdeteksi (0 kotak di atas ambang)"
            elif max_iou < 0.40:
                status_label = f"Kotak kurang presisi (Maks IoU {max_iou:.2f} < 0,40)"
            else:
                status_label = f"Cocok di IoU 0,40–0,45 (Maks IoU {max_iou:.2f} < 0,50)"

            eval_out[mode] = {
                "mode": mode,
                "name": mres["name"],
                "source": mres["source"],
                "conf_threshold": mres["conf_threshold"],
                "official_score": None if sc["official_score"] is None else round(float(sc["official_score"]), 4),
                "tn1_score": round(float(sc["tn1_score"]), 4),
                "per_iou": {
                    f"{t:.2f}": (None if v is None else round(float(v), 4))
                    for t, v in sc["per_iou"].items()
                },
                "tp_50": tp,
                "fp_50": fp,
                "fn_50": fn,
                "precision_50": round(prec, 4),
                "recall_50": round(rec, 4),
                "f1_50": round(f1, 4),
                "max_iou": max_iou,
                "box_ious": box_ious,
                "status_label": status_label,
                "num_gt": len(gt_boxes_xyxy),
                "num_predictions": len(pboxes),
            }
        return eval_out

"""Verify local RTX 3050 / CPU live RF-DETR checkpoint inference and parity with Kaggle eval JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.inference import FRACTIONS, MODES, InferenceEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local RF-DETR live inference & Kaggle parity.")
    parser.add_argument("--fraction", type=int, default=100, choices=FRACTIONS, help="Fraction to verify (default: 100)")
    args = parser.parse_args()

    eng = InferenceEngine()
    st = eng.get_status()
    print("=== 1. RUNTIME & HARDWARE CHECK ===")
    print(f"  Python           : {sys.executable}")
    print(f"  PyTorch          : {st['torch_available']} | CUDA={st['cuda_available']} | GPU={st['gpu_name']}")
    print(f"  RF-DETR          : {st['rfdetr_available']}")
    print(f"  pydicom          : {st['pydicom_available']} (support={st['dicom_support']})")
    print(f"  Models dir       : {st['models_dir']}")
    print(f"  Live Ready       : {st['live_inference_ready']}")

    print("\n=== 2. DISCOVERED CHECKPOINTS ===")
    ckpts = eng.discover_checkpoints()
    for f in FRACTIONS:
        row = ckpts[str(f)]
        status_bits = [f"{m}={'OK' if row[m] else 'MISSING'}" for m in MODES]
        print(f"  frac{f:3d}% : " + " | ".join(status_bits))

    if not st["live_inference_ready"]:
        print("\n[INFO] Live inference belum aktif. Pastikan torch+rfdetr terpasang dan file .pth tersedia di models/.")
        return 1

    print(f"\n=== 3. LIVE INFERENCE & KAGGLE PARITY CHECK (FRAC {args.fraction}%) ===")
    sample = eng.get_sample("rsna_valid_1137")
    if sample is None:
        print("[ERROR] Built-in Kasus 1 tidak ditemukan di sample_data/.")
        return 2

    img = Image.open(sample["png_path"]).convert("RGB")
    pred = eng.predict(img, fraction=args.fraction, conf_threshold=0.30, sample_id="rsna_valid_1137")
    for mode in MODES:
        mres = pred["results"][mode]
        ev = eng._get_eval_json(args.fraction, mode, "valid") or {}
        ref_boxes = [b for b in ev.get("predictions", {}).get("1137", []) if float(b[4]) >= 0.30]
        live_n = mres["num_detections"]
        ref_n = len(ref_boxes)
        live_top = mres["boxes"][0]["score"] if mres["boxes"] else 0.0
        ref_top = round(float(ref_boxes[0][4]), 4) if ref_boxes else 0.0
        print(
            f"  {mode:10s} | src={mres['source']:10s} | lat={mres['latency_ms']:6.1f} ms | "
            f"live_n={live_n} (top={live_top:.4f}) vs kaggle_n={ref_n} (top={ref_top:.4f})"
        )

    print("\n[OK] Verifikasi selesai. Jalankan server: python -m app.server")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

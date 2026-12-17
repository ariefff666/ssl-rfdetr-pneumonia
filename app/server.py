"""Flask web server for interactive RF-DETR Lung Opacity Detection (PNG/JPG/DICOM)."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.dicom_utils import (
    ALLOWED_EXTENSIONS,
    enhance_radiology_contrast,
    load_medical_image,
    render_annotated_comparison_png,
)
from app.inference import FRACTIONS, MODES, InferenceEngine


def _pil_to_data_url(pil_img) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_gt_boxes(raw_gt: str, coord_format: str = "xywh") -> list[list[float]]:
    """Parse GT boxes supplied as JSON array or line-separated ``x,y,w,h`` / ``x1,y1,x2,y2``."""
    if not raw_gt or not raw_gt.strip():
        return []
    txt = raw_gt.strip()
    boxes: list[list[float]] = []

    if txt.startswith("[") or txt.startswith("{"):
        parsed = json.loads(txt)
        if isinstance(parsed, dict) and "annotations" in parsed:
            parsed = [a["bbox"] for a in parsed["annotations"] if "bbox" in a]
        for item in parsed:
            if len(item) >= 4:
                a, b, c, d = [float(v) for v in item[:4]]
                if coord_format == "xyxy":
                    boxes.append([a, b, c, d])
                else:
                    boxes.append([a, b, a + c, b + d])
        return boxes

    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.lower().startswith("x"):
            continue
        cleaned = line.replace(";", ",").replace(" ", ",")
        parts = [p for p in cleaned.split(",") if p.strip()]
        if len(parts) < 4:
            continue
        a, b, c, d = [float(v) for v in parts[:4]]
        if coord_format == "xyxy":
            boxes.append([a, b, c, d])
        else:
            boxes.append([a, b, a + c, b + d])
    return boxes


def create_app(models_dir: Path | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max DICOM/PNG upload
    engine = InferenceEngine(repo_root=REPO_ROOT, models_dir=models_dir)

    def _load_request_image() -> tuple[Any, dict[str, Any], str | None]:
        sample_id = request.form.get("sample_id", "").strip() or None
        use_dicom_sample = request.form.get("use_dicom_sample", "0").strip() in ("1", "true", "True")

        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            fname = f.filename or "upload.png"
            ext = Path(fname).suffix.lower()
            if ext and ext not in ALLOWED_EXTENSIONS:
                raise ValueError(
                    f"Ekstensi '{ext}' tidak didukung. Gunakan format citra standar "
                    "(PNG, JPG, JPEG, WEBP, BMP, TIFF) atau DICOM rumah sakit (.dcm)."
                )
            raw = f.read()
            if not raw:
                raise ValueError("Berkas yang diunggah kosong.")
            img, meta = load_medical_image(raw, fname)
            meta["filename"] = fname
            return img, meta, None

        if sample_id:
            sample = engine.get_sample(sample_id)
            if sample is None:
                raise ValueError(f"Sampel '{sample_id}' tidak ditemukan.")
            target_path = Path(sample["dcm_path"] if use_dicom_sample else sample["png_path"])
            raw = target_path.read_bytes()
            img, meta = load_medical_image(raw, target_path.name)
            meta["filename"] = target_path.name
            meta["sample_title"] = sample["title"]
            meta["clinical_class"] = sample["clinical_class"]
            return img, meta, sample_id

        raise ValueError("Silakan unggah berkas CXR (PNG/JPG/DICOM) atau pilih salah satu kasus sampel RSNA.")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def api_status():
        return jsonify(engine.get_status())

    @app.get("/api/samples")
    def api_samples():
        return jsonify({"samples": engine.list_samples()})

    @app.get("/api/samples/<sample_id>/preview")
    def api_sample_preview(sample_id: str):
        sample = engine.get_sample(sample_id)
        if not sample:
            return jsonify({"error": "Sampel tidak ditemukan."}), 404
        return send_file(sample["png_path"], mimetype="image/png")

    @app.get("/api/samples/<sample_id>/dicom")
    def api_sample_dicom(sample_id: str):
        sample = engine.get_sample(sample_id)
        if not sample:
            return jsonify({"error": "Sampel tidak ditemukan."}), 404
        return send_file(
            sample["dcm_path"],
            mimetype="application/dicom",
            as_attachment=True,
            download_name=sample["dicom_file"],
        )

    @app.post("/api/predict")
    def api_predict():
        try:
            img, meta, sid = _load_request_image()
            fraction = int(request.form.get("fraction", "100"))
            if fraction not in FRACTIONS:
                fraction = 100
            modes_raw = request.form.get("modes", "baseline,ssl,supervised")
            modes = [m.strip() for m in modes_raw.split(",") if m.strip() in MODES] or list(MODES)
            use_opt = request.form.get("use_optimal_thresholds", "0") in ("1", "true", "True")
            conf_thr = float(request.form.get("conf_threshold", "0.30"))
            conf_thr = max(0.05, min(0.95, conf_thr))
            enhance = request.form.get("enhance_contrast", "0") in ("1", "true", "True")

            pred = engine.predict(
                img,
                fraction=fraction,
                modes=modes,
                conf_threshold=conf_thr,
                use_optimal_thresholds=use_opt,
                sample_id=sid,
            )
            display_img = enhance_radiology_contrast(img) if enhance else img
            pred["image_data_url"] = _pil_to_data_url(display_img)
            pred["metadata"] = meta
            pred["enhance_contrast"] = enhance
            return jsonify(pred)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Terjadi galat internal: {exc}"}), 500

    @app.post("/api/evaluate")
    def api_evaluate():
        try:
            img, meta, sid = _load_request_image()
            fraction = int(request.form.get("fraction", "100"))
            if fraction not in FRACTIONS:
                fraction = 100
            modes_raw = request.form.get("modes", "baseline,ssl,supervised")
            modes = [m.strip() for m in modes_raw.split(",") if m.strip() in MODES] or list(MODES)
            use_opt = request.form.get("use_optimal_thresholds", "0") in ("1", "true", "True")
            conf_thr = max(0.05, min(0.95, float(request.form.get("conf_threshold", "0.30"))))
            enhance = request.form.get("enhance_contrast", "0") in ("1", "true", "True")
            coord_fmt = request.form.get("gt_format", "xywh").strip().lower()
            gt_raw = request.form.get("gt_boxes", "")

            pred = engine.predict(
                img,
                fraction=fraction,
                modes=modes,
                conf_threshold=conf_thr,
                use_optimal_thresholds=use_opt,
                sample_id=sid,
            )

            gt_xyxy = _parse_gt_boxes(gt_raw, coord_format=coord_fmt)
            if not gt_xyxy and pred.get("matched_gt_boxes") and request.form.get("allow_sample_gt", "1") == "1":
                gt_xyxy = pred["matched_gt_boxes"]

            metrics = engine.evaluate_against_gt(pred, gt_xyxy)
            display_img = enhance_radiology_contrast(img) if enhance else img
            pred["image_data_url"] = _pil_to_data_url(display_img)
            pred["metadata"] = meta
            pred["gt_boxes_xyxy"] = gt_xyxy
            pred["evaluation"] = metrics
            return jsonify(pred)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Terjadi galat evaluasi: {exc}"}), 500

    @app.post("/api/export_png")
    def api_export_png():
        try:
            img, _, sid = _load_request_image()
            fraction = int(request.form.get("fraction", "100"))
            conf_thr = max(0.05, min(0.95, float(request.form.get("conf_threshold", "0.30"))))
            use_opt = request.form.get("use_optimal_thresholds", "0") in ("1", "true", "True")
            enhance = request.form.get("enhance_contrast", "0") in ("1", "true", "True")
            gt_raw = request.form.get("gt_boxes", "")
            coord_fmt = request.form.get("gt_format", "xywh").strip().lower()

            pred = engine.predict(
                img,
                fraction=fraction,
                modes=list(MODES),
                conf_threshold=conf_thr,
                use_optimal_thresholds=use_opt,
                sample_id=sid,
            )
            gt_xyxy = _parse_gt_boxes(gt_raw, coord_format=coord_fmt)
            if not gt_xyxy and pred.get("matched_gt_boxes") and request.form.get("show_gt", "1") == "1":
                gt_xyxy = pred["matched_gt_boxes"]

            if gt_xyxy or request.form.get("include_eval", "0") == "1":
                ev = engine.evaluate_against_gt(pred, gt_xyxy)
                for m, evm in ev.items():
                    pred["results"][m]["rsna_score"] = evm["official_score"]

            disp = enhance_radiology_contrast(img) if enhance else img
            png_bytes = render_annotated_comparison_png(
                disp,
                pred["results"],
                gt_boxes=gt_xyxy if gt_xyxy else None,
                fraction=fraction,
                conf_threshold=conf_thr,
            )
            return send_file(
                io.BytesIO(png_bytes),
                mimetype="image/png",
                as_attachment=True,
                download_name=f"rfdetr_comparison_frac{fraction}.png",
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Gagal mengekspor PNG: {exc}"}), 500

    @app.get("/api/experiments")
    def api_experiments():
        rep = engine.get_cross_fraction_report()
        if not rep:
            return jsonify({"error": "Laporan cross_fraction_report.json tidak ditemukan."}), 404

        rows = []
        ev_t = rep["evals"]["test"]
        ev_v = rep["evals"]["valid"]
        runs = rep["runs"]
        for f in rep["fractions"]:
            for m in MODES:
                st = ev_t[str(f)][m]["summary"]
                ct = ev_t[str(f)][m]["coco"]
                sv = ev_v[str(f)][m]["summary"]
                rm = runs[str(f)][m]
                rows.append({
                    "fraction": f,
                    "mode": m,
                    "conf_threshold": st["conf_threshold"],
                    "rsna_official_test": round(st["rsna_score_official"], 4),
                    "rsna_official_valid": round(sv["rsna_score_official"], 4),
                    "rsna_pos_test": round(st["rsna_score_pos"], 4),
                    "coco_map_50_95": round(ct["map_50_95"], 4),
                    "coco_map_50": round(ct["map_50"], 4),
                    "coco_mar_500": round(ct["mar_500"], 4),
                    "f1_50": round(st["f1_50"], 4),
                    "precision_50": round(st["precision_50"], 4),
                    "recall_50": round(st["recall_50"], 4),
                    "neg_fp_rate": round(st["neg_fp_rate"] * 100.0, 2),
                    "specificity": round((1.0 - st["neg_fp_rate"]) * 100.0, 2),
                    "peak_coco_epoch": rm["history"]["peak_coco_epoch"],
                    "peak_rsna_epoch": rm["history"]["peak_rsna_epoch"],
                    "epoch_lag": rm["history"]["epoch_lag"],
                })
        return jsonify({
            "manifest_sha256": rep.get("manifest_sha256", ""),
            "fractions": rep.get("fractions", []),
            "rows": rows,
            "pairwise_test": rep.get("statistics", {}).get("pairwise", {}).get("test", {}),
            "scaling_test": rep.get("statistics", {}).get("scaling", {}).get("test", {}),
        })

    return app


def main() -> None:
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "5000"))
    app = create_app()
    print(f"RF-DETR Lung Opacity Web Demo running at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()

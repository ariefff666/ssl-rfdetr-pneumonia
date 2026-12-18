"""Automated verification tests for the RF-DETR CXR/DICOM web application."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from app.dicom_utils import is_dicom_bytes, load_medical_image, write_sample_dicom
from app.server import create_app


def run_all_tests() -> None:
    app = create_app()
    client = app.test_client()

    # 1. GET / & /api/status & /api/samples & /api/experiments
    r_home = client.get("/")
    assert r_home.status_code == 200 and b"RF-DETR Lung Opacity" in r_home.data
    r_st = client.get("/api/status")
    assert r_st.status_code == 200
    st = r_st.get_json()
    assert st["sample_count"] == 4, f"Expected 4 curated unseen samples, got {st['sample_count']}"

    r_smp = client.get("/api/samples")
    samples = r_smp.get_json()["samples"]
    assert len(samples) == 4

    r_exp = client.get("/api/experiments")
    assert r_exp.status_code == 200
    exp = r_exp.get_json()
    assert len(exp["rows"]) == 12, f"Expected 12 rows, got {len(exp['rows'])}"

    # 2. Predict on curated RSNA PNG sample (Case 1 positive)
    r_p1 = client.post("/api/predict", data={
        "sample_id": "rsna_valid_1137",
        "fraction": "100",
        "modes": "baseline,ssl,supervised",
        "conf_threshold": "0.30",
    })
    assert r_p1.status_code == 200, r_p1.get_json()
    d1 = r_p1.get_json()
    assert d1["results"]["baseline"]["num_detections"] == 2
    assert d1["results"]["ssl"]["num_detections"] == 1
    assert d1["results"]["supervised"]["num_detections"] == 2
    assert d1["results"]["ssl"]["source"] == "recorded_rsna_eval"

    # 3. Predict on curated RSNA DICOM (.dcm) sample (Case 2 negative — SSL clean TN, baseline/sup FP!)
    r_dcm = client.get("/api/samples/rsna_valid_2593/dicom")
    assert r_dcm.status_code == 200
    dcm_bytes = r_dcm.data
    assert is_dicom_bytes(dcm_bytes, "case2.dcm")
    img_dcm, meta_dcm = load_medical_image(dcm_bytes, "case2.dcm")
    assert meta_dcm["format"] == "DICOM" and meta_dcm["modality"] == "DX" and meta_dcm["view_position"] == "AP"
    assert img_dcm.size == (1024, 1024)

    r_p2 = client.post("/api/predict", data={
        "file": (io.BytesIO(dcm_bytes), "hospital_case2.dcm"),
        "fraction": "100",
        "modes": "baseline,ssl,supervised",
        "conf_threshold": "0.30",
    }, content_type="multipart/form-data")
    assert r_p2.status_code == 200, r_p2.get_json()
    d2 = r_p2.get_json()
    assert d2["metadata"]["format"] == "DICOM"
    assert d2["results"]["ssl"]["num_detections"] == 0, "SSL should be clean TN on Case 2 at 0.30!"
    assert d2["results"]["baseline"]["num_detections"] == 1
    assert d2["results"]["supervised"]["num_detections"] == 1

    # 4. Quantitative Ground-Truth Evaluation on Case 1 & Case 3 (including max_iou explanation)
    r_ev = client.post("/api/evaluate", data={
        "sample_id": "rsna_valid_1137",
        "fraction": "100",
        "modes": "baseline,ssl,supervised",
        "conf_threshold": "0.30",
        "gt_boxes": "233, 405, 153, 199",
        "gt_format": "xywh",
    })
    assert r_ev.status_code == 200, r_ev.get_json()
    ev = r_ev.get_json()["evaluation"]
    assert abs(ev["supervised"]["official_score"] - 0.3125) < 1e-4
    assert ev["supervised"]["tp_50"] == 1
    assert abs(ev["baseline"]["max_iou"] - 0.3892) < 1e-3
    assert ev["baseline"]["official_score"] == 0.0
    assert "0,40" in ev["baseline"]["status_label"]

    r_ev3 = client.post("/api/evaluate", data={
        "sample_id": "rsna_valid_2535",
        "fraction": "100",
        "modes": "baseline,ssl,supervised",
        "conf_threshold": "0.30",
        "gt_boxes": "85, 573, 182, 199",
        "gt_format": "xywh",
    })
    assert r_ev3.status_code == 200, r_ev3.get_json()
    ev3 = r_ev3.get_json()["evaluation"]
    assert ev3["supervised"]["official_score"] == 0.0
    assert abs(ev3["supervised"]["max_iou"] - 0.1784) < 1e-3
    assert "Tidak Terdeteksi" in ev3["baseline"]["status_label"]

    # 5. Export PNG comparison image
    r_png = client.post("/api/export_png", data={
        "sample_id": "rsna_valid_1137",
        "fraction": "100",
        "conf_threshold": "0.30",
    })
    assert r_png.status_code == 200 and r_png.mimetype == "image/png"
    out_im = Image.open(io.BytesIO(r_png.data))
    assert out_im.width > 1200 and out_im.height > 500

    # 6. Upload synthetic arbitrary external JPG (must gracefully decode & set checkpoint_required=True, ZERO fake boxes!)
    buf = io.BytesIO()
    Image.new("RGB", (640, 640), (42, 42, 42)).save(buf, format="JPEG")
    r_ext = client.post("/api/predict", data={
        "file": (io.BytesIO(buf.getvalue()), "rontgen_keluarga.jpg"),
        "fraction": "100",
        "conf_threshold": "0.30",
    }, content_type="multipart/form-data")
    assert r_ext.status_code == 200
    d_ext = r_ext.get_json()
    assert d_ext["metadata"]["format"] == "JPEG"
    assert d_ext["checkpoint_required"] is True
    assert all(m["num_detections"] == 0 for m in d_ext["results"].values())

    # 7. Invalid extension rejected cleanly with 400
    r_bad = client.post("/api/predict", data={
        "file": (io.BytesIO(b"hello"), "notes.txt"),
    }, content_type="multipart/form-data")
    assert r_bad.status_code == 400

    print("ALL 7 WEB APP + DICOM + RSNA EVALUATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()

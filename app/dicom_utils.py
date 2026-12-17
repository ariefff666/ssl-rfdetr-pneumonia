"""Medical image & hospital DICOM (.dcm) ingestion, windowing, and annotation rendering.

Supports:
  - Standard image formats: PNG, JPG, JPEG, BMP, WEBP, TIFF
  - Hospital DICOM (.dcm, .dicom) via ``pydicom`` when installed, plus a built-in
    pure-Python/NumPy fallback parser for uncompressed Explicit/Implicit VR Little-Endian
    Part-10 DICOM files (including MONOCHROME1 inversion, Rescale Slope/Intercept,
    Window Center/Width, and basic patient/study metadata extraction).
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

STANDARD_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
DICOM_EXTENSIONS = {".dcm", ".dicom", ".ima"}
ALLOWED_EXTENSIONS = STANDARD_EXTENSIONS | DICOM_EXTENSIONS

EXPLICIT_LONG_VRS = {b"OB", b"OD", b"OF", b"OL", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT"}
KNOWN_VRS = {
    b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FL", b"FD", b"IS",
    b"LO", b"LT", b"OB", b"OD", b"OF", b"OL", b"OW", b"PN", b"SH", b"SL",
    b"SQ", b"SS", b"ST", b"TM", b"UC", b"UI", b"UL", b"UN", b"UR", b"US", b"UT",
}


def is_dicom_bytes(raw: bytes, filename: str = "") -> bool:
    """Detect whether uploaded bytes represent a DICOM file."""
    ext = Path(filename).suffix.lower() if filename else ""
    if len(raw) >= 132 and raw[128:132] == b"DICM":
        return True
    if ext in DICOM_EXTENSIONS:
        return True
    return False


def _normalize_to_uint8(
    arr: np.ndarray,
    photometric: str = "MONOCHROME2",
    slope: float = 1.0,
    intercept: float = 0.0,
    window_center: float | None = None,
    window_width: float | None = None,
) -> np.ndarray:
    """Apply DICOM rescale, window/level (or robust min-max), and MONOCHROME1 inversion."""
    if (
        arr.dtype == np.uint8
        and slope == 1.0
        and intercept == 0.0
        and (
            window_center is None
            or window_width is None
            or (abs(float(window_center) - 127.5) <= 1.0 and abs(float(window_width) - 255.0) <= 2.0)
        )
    ):
        img_u8 = arr.copy()
        if str(photometric).strip().upper() == "MONOCHROME1":
            img_u8 = 255 - img_u8
        return img_u8

    data = arr.astype(np.float64)
    if slope != 1.0 or intercept != 0.0:
        data = data * float(slope) + float(intercept)

    if window_center is not None and window_width is not None and window_width > 1.0:
        lo = float(window_center) - 0.5 * float(window_width)
        hi = float(window_center) + 0.5 * float(window_width)
        data = np.clip(data, lo, hi)
        scaled = (data - lo) / max(hi - lo, 1e-6)
    else:
        lo = float(np.percentile(data, 0.5))
        hi = float(np.percentile(data, 99.5))
        if hi <= lo:
            lo = float(data.min())
            hi = float(data.max())
        if hi > lo:
            scaled = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
        else:
            scaled = np.zeros_like(data)

    img_u8 = np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)
    if str(photometric).strip().upper() == "MONOCHROME1":
        img_u8 = 255 - img_u8
    return img_u8


def _parse_first_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().split("\\")[0].strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _read_dicom_with_pydicom(raw: bytes) -> tuple[Image.Image, dict[str, Any]]:
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(raw), force=True)
    arr = ds.pixel_array
    if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
        arr = arr[0]

    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    slope = _parse_first_float(getattr(ds, "RescaleSlope", 1.0)) or 1.0
    intercept = _parse_first_float(getattr(ds, "RescaleIntercept", 0.0)) or 0.0
    wc = _parse_first_float(getattr(ds, "WindowCenter", None))
    ww = _parse_first_float(getattr(ds, "WindowWidth", None))

    if arr.ndim == 2:
        u8 = _normalize_to_uint8(arr, photometric, slope, intercept, wc, ww)
        img = Image.fromarray(u8, mode="L").convert("RGB")
    else:
        if arr.dtype != np.uint8:
            arr = _normalize_to_uint8(arr, "RGB", 1.0, 0.0, None, None)
        img = Image.fromarray(arr).convert("RGB")

    meta = {
        "format": "DICOM",
        "parser": "pydicom",
        "modality": str(getattr(ds, "Modality", "CR/DX")).strip() or "CR/DX",
        "view_position": str(getattr(ds, "ViewPosition", "-")).strip() or "-",
        "photometric": photometric.strip(),
        "bits_allocated": int(getattr(ds, "BitsAllocated", 8)),
        "bits_stored": int(getattr(ds, "BitsStored", 8)),
        "patient_sex": str(getattr(ds, "PatientSex", "-")).strip() or "-",
        "patient_age": str(getattr(ds, "PatientAge", "-")).strip() or "-",
        "study_date": str(getattr(ds, "StudyDate", "-")).strip() or "-",
        "rows": int(getattr(ds, "Rows", img.height)),
        "columns": int(getattr(ds, "Columns", img.width)),
        "window_center": wc,
        "window_width": ww,
    }
    return img, meta


def _read_dicom_fallback(raw: bytes) -> tuple[Image.Image, dict[str, Any]]:
    """Pure-Python/NumPy parser for uncompressed Little-Endian DICOM Part-10 files."""
    if len(raw) < 132:
        raise ValueError("Berkas DICOM terlalu kecil atau rusak.")

    offset = 132 if raw[128:132] == b"DICM" else 0
    tags: dict[tuple[int, int], bytes] = {}
    transfer_syntax = "1.2.840.10008.1.2.1"  # default Explicit VR Little Endian
    n = len(raw)

    while offset + 8 <= n:
        group, elem = struct.unpack_from("<HH", raw, offset)
        offset += 4
        if (group, elem) == (0xFFFE, 0xE000) or (group, elem) == (0xFFFE, 0xE00D) or (group, elem) == (0xFFFE, 0xE0DD):
            if offset + 4 > n:
                break
            length = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            if length != 0xFFFFFFFF:
                offset += length
            continue

        is_meta = group == 0x0002
        vr_candidate = raw[offset : offset + 2]
        explicit = is_meta or (transfer_syntax != "1.2.840.10008.1.2" and vr_candidate in KNOWN_VRS)

        if explicit and vr_candidate in KNOWN_VRS:
            vr = vr_candidate
            offset += 2
            if vr in EXPLICIT_LONG_VRS:
                offset += 2  # reserved 2 bytes
                if offset + 4 > n:
                    break
                length = struct.unpack_from("<I", raw, offset)[0]
                offset += 4
            else:
                if offset + 2 > n:
                    break
                length = struct.unpack_from("<H", raw, offset)[0]
                offset += 2
        else:
            vr = b"UN"
            if offset + 4 > n:
                break
            length = struct.unpack_from("<I", raw, offset)[0]
            offset += 4

        if (group, elem) == (0x7FE0, 0x0010):
            if length == 0xFFFFFFFF:
                raise ValueError(
                    "Berkas DICOM menggunakan kompresi (encapsulated pixel data). "
                    "Pasang 'pydicom' (dan 'pylibjpeg' / 'gdcm') untuk membaca DICOM terkompresi."
                )
            tags[(group, elem)] = raw[offset : offset + length]
            break

        if length == 0xFFFFFFFF:
            # Skip undefined-length sequence conservatively
            end_seq = raw.find(b"\xfe\xff\xdd\xe0\x00\x00\x00\x00", offset)
            if end_seq == -1:
                break
            offset = end_seq + 8
            continue

        val = raw[offset : offset + length]
        offset += length
        tags[(group, elem)] = val
        if (group, elem) == (0x0002, 0x0010):
            transfer_syntax = val.decode("ascii", errors="ignore").strip("\x00 ").strip()

    if (0x7FE0, 0x0010) not in tags:
        raise ValueError("Tag PixelData (7FE0,0010) tidak ditemukan pada berkas DICOM.")

    def _get_us(tag: tuple[int, int], default: int) -> int:
        b = tags.get(tag)
        if b and len(b) >= 2:
            return int(struct.unpack_from("<H", b, 0)[0])
        return default

    def _get_str(tag: tuple[int, int], default: str = "-") -> str:
        b = tags.get(tag)
        if not b:
            return default
        s = b.decode("latin-1", errors="ignore").strip("\x00 ").strip()
        return s or default

    rows = _get_us((0x0028, 0x0010), 0)
    cols = _get_us((0x0028, 0x0011), 0)
    samples = _get_us((0x0028, 0x0002), 1)
    bits_alloc = _get_us((0x0028, 0x0100), 8)
    bits_stored = _get_us((0x0028, 0x0101), bits_alloc)
    pixel_rep = _get_us((0x0028, 0x0103), 0)
    photometric = _get_str((0x0028, 0x0004), "MONOCHROME2")
    slope = _parse_first_float(_get_str((0x0028, 0x1053), "1")) or 1.0
    intercept = _parse_first_float(_get_str((0x0028, 0x1052), "0")) or 0.0
    wc = _parse_first_float(_get_str((0x0028, 0x1050), ""))
    ww = _parse_first_float(_get_str((0x0028, 0x1051), ""))

    if rows <= 0 or cols <= 0:
        raise ValueError("Dimensi Rows/Columns DICOM tidak valid.")

    pix = tags[(0x7FE0, 0x0010)]
    if bits_alloc == 8:
        dtype = np.int8 if pixel_rep == 1 else np.uint8
    elif bits_alloc == 16:
        dtype = np.int16 if pixel_rep == 1 else np.uint16
    else:
        raise ValueError(f"BitsAllocated={bits_alloc} tidak didukung tanpa pydicom.")

    expected = rows * cols * samples
    arr = np.frombuffer(pix, dtype=dtype, count=expected)
    if samples == 1:
        arr = arr.reshape((rows, cols))
        u8 = _normalize_to_uint8(arr, photometric, slope, intercept, wc, ww)
        img = Image.fromarray(u8, mode="L").convert("RGB")
    else:
        arr = arr.reshape((rows, cols, samples))
        if arr.dtype != np.uint8:
            arr = _normalize_to_uint8(arr, "RGB", 1.0, 0.0, None, None)
        img = Image.fromarray(arr).convert("RGB")

    meta = {
        "format": "DICOM",
        "parser": "builtin_dicom",
        "modality": _get_str((0x0008, 0x0060), "CR"),
        "view_position": _get_str((0x0018, 0x5101), "-"),
        "photometric": photometric,
        "bits_allocated": bits_alloc,
        "bits_stored": bits_stored,
        "patient_sex": _get_str((0x0010, 0x0040), "-"),
        "patient_age": _get_str((0x0010, 0x1010), "-"),
        "study_date": _get_str((0x0008, 0x0020), "-"),
        "rows": rows,
        "columns": cols,
        "window_center": wc,
        "window_width": ww,
    }
    return img, meta


def load_medical_image(raw: bytes, filename: str = "upload.png") -> tuple[Image.Image, dict[str, Any]]:
    """Load PNG/JPG/JPEG/BMP/WEBP/TIFF or hospital DICOM (.dcm) into RGB PIL Image + metadata."""
    if is_dicom_bytes(raw, filename):
        try:
            return _read_dicom_with_pydicom(raw)
        except ImportError:
            return _read_dicom_fallback(raw)
        except Exception as exc:
            # Retry fallback if pydicom fails on odd header
            try:
                return _read_dicom_fallback(raw)
            except Exception:
                raise ValueError(f"Gagal membaca berkas DICOM: {exc}") from exc

    try:
        img = Image.open(io.BytesIO(raw))
        orig_fmt = (img.format or Path(filename).suffix.lstrip(".").upper() or "IMAGE").upper()
        orig_mode = img.mode
        img = ImageOps.exif_transpose(img)
        if img.mode in ("I;16", "I", "F"):
            arr = np.asarray(img)
            u8 = _normalize_to_uint8(arr, "MONOCHROME2")
            rgb = Image.fromarray(u8, mode="L").convert("RGB")
        else:
            rgb = img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Format citra tidak valid atau rusak ({filename}): {exc}") from exc

    meta = {
        "format": orig_fmt,
        "parser": "Pillow",
        "modality": "CXR (Raster)",
        "view_position": "-",
        "photometric": orig_mode,
        "bits_allocated": 8,
        "bits_stored": 8,
        "patient_sex": "-",
        "patient_age": "-",
        "study_date": "-",
        "rows": rgb.height,
        "columns": rgb.width,
        "window_center": None,
        "window_width": None,
    }
    return rgb, meta


def enhance_radiology_contrast(img: Image.Image) -> Image.Image:
    """Apply subtle clinical contrast stretching (percentile clipping + gamma) for viewing."""
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    p2, p98 = np.percentile(gray, (1.5, 98.5))
    if p98 > p2:
        norm = np.clip((gray - p2) / (p98 - p2), 0.0, 1.0)
        # Mild S-curve enhancement for lung parenchyma detail
        enhanced = np.power(norm, 0.92)
        u8 = np.clip(np.round(enhanced * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGB")
    return img


def write_sample_dicom(
    pil_img: Image.Image,
    out_path: Path,
    patient_id: str = "RSNA-SAMPLE",
    modality: str = "CR",
    view_position: str = "PA",
    patient_sex: str = "M",
    patient_age: str = "052Y",
    study_date: str = "20261215",
) -> Path:
    """Write a valid uncompressed Part-10 Explicit VR Little-Endian 8-bit DICOM (.dcm) file."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    rows, cols = gray.shape

    def _elem_str(g: int, e: int, vr: bytes, text: str) -> bytes:
        b = text.encode("ascii")
        if len(b) % 2 == 1:
            pad = b"\x00" if vr == b"UI" else b" "
            b += pad
        if vr in EXPLICIT_LONG_VRS:
            return struct.pack("<HH2sHI", g, e, vr, 0, len(b)) + b
        return struct.pack("<HH2sH", g, e, vr, len(b)) + b

    def _elem_us(g: int, e: int, val: int) -> bytes:
        return struct.pack("<HH2sHH", g, e, b"US", 2, int(val))

    def _elem_ul(g: int, e: int, val: int) -> bytes:
        return struct.pack("<HH2sHI", g, e, b"UL", 4, int(val))

    # File Meta Information (Group 0002)
    meta_body = b"".join([
        struct.pack("<HH2sHI2s", 0x0002, 0x0001, b"OB", 0, 2, b"\x00\x01"),
        _elem_str(0x0002, 0x0002, b"UI", "1.2.840.10008.5.1.4.1.1.1"),  # CR Image Storage
        _elem_str(0x0002, 0x0003, b"UI", "1.2.826.0.1.3680043.8.498.1001"),
        _elem_str(0x0002, 0x0010, b"UI", "1.2.840.10008.1.2.1"),        # Explicit VR Little Endian
        _elem_str(0x0002, 0x0012, b"UI", "1.2.826.0.1.3680043.8.498.1"),
    ])
    meta_header = _elem_ul(0x0002, 0x0000, len(meta_body)) + meta_body

    # Dataset Elements (ascending tag order)
    pix_bytes = gray.tobytes()
    if len(pix_bytes) % 2 == 1:
        pix_bytes += b"\x00"

    ds_body = b"".join([
        _elem_str(0x0008, 0x0016, b"UI", "1.2.840.10008.5.1.4.1.1.1"),
        _elem_str(0x0008, 0x0018, b"UI", "1.2.826.0.1.3680043.8.498.1001"),
        _elem_str(0x0008, 0x0020, b"DA", study_date),
        _elem_str(0x0008, 0x0060, b"CS", modality),
        _elem_str(0x0010, 0x0010, b"PN", "ANONYMIZED^RSNA"),
        _elem_str(0x0010, 0x0020, b"LO", patient_id),
        _elem_str(0x0010, 0x0040, b"CS", patient_sex),
        _elem_str(0x0010, 0x1010, b"AS", patient_age),
        _elem_str(0x0018, 0x5101, b"CS", view_position),
        _elem_us(0x0028, 0x0002, 1),
        _elem_str(0x0028, 0x0004, b"CS", "MONOCHROME2"),
        _elem_us(0x0028, 0x0010, rows),
        _elem_us(0x0028, 0x0011, cols),
        _elem_us(0x0028, 0x0100, 8),
        _elem_us(0x0028, 0x0101, 8),
        _elem_us(0x0028, 0x0102, 7),
        _elem_us(0x0028, 0x0103, 0),
        _elem_str(0x0028, 0x1050, b"DS", "127.5"),
        _elem_str(0x0028, 0x1051, b"DS", "255"),
        struct.pack("<HH2sHI", 0x7FE0, 0x0010, b"OB", 0, len(pix_bytes)) + pix_bytes,
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"\x00" * 128 + b"DICM" + meta_header + ds_body)
    return out_path


def render_annotated_comparison_png(
    pil_img: Image.Image,
    mode_results: dict[str, dict[str, Any]],
    gt_boxes: list[list[float]] | None = None,
    fraction: int = 100,
    conf_threshold: float = 0.30,
) -> bytes:
    """Render a crisp publication-grade side-by-side comparison PNG for download."""
    modes = [m for m in ("baseline", "ssl", "supervised") if m in mode_results]
    if not modes:
        modes = list(mode_results.keys())

    panel_size = 512
    pad = 20
    header_h = 68
    footer_h = 36
    total_w = pad + len(modes) * (panel_size + pad)
    total_h = header_h + panel_size + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    try:
        font_lg = ImageFont.truetype("arialbd.ttf", 20)
        font_md = ImageFont.truetype("arialbd.ttf", 14)
        font_sm = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = font_lg
        font_sm = font_lg

    palette = {
        "baseline": (56, 189, 248),
        "ssl": (16, 185, 129),
        "supervised": (245, 158, 11),
    }
    labels = {
        "baseline": "Baseline (DINOv2 COCO)",
        "ssl": "Continual SSL (DINOv2-CXR)",
        "supervised": "Supervised (ImageNet ViT-S/16)",
    }

    draw.text(
        (pad, 14),
        f"RF-DETR Small (512x512) | Fraksi {fraction}% | Ambang Conf >= {conf_threshold:.2f}",
        fill=(248, 250, 252),
        font=font_lg,
    )

    sx = panel_size / max(pil_img.width, 1)
    sy = panel_size / max(pil_img.height, 1)
    resized = pil_img.resize((panel_size, panel_size), Image.Resampling.BILINEAR)

    for idx, mode in enumerate(modes):
        ox = pad + idx * (panel_size + pad)
        oy = header_h
        panel = resized.copy()
        pdraw = ImageDraw.Draw(panel)

        # Draw GT boxes in rose dashed-style double border
        if gt_boxes:
            for gb in gt_boxes:
                x1, y1, x2, y2 = gb[0] * sx, gb[1] * sy, gb[2] * sx, gb[3] * sy
                pdraw.rectangle([x1, y1, x2, y2], outline=(244, 63, 94), width=3)
                pdraw.rectangle([x1, max(0, y1 - 18), min(panel_size, x1 + 42), y1], fill=(244, 63, 94))
                pdraw.text((x1 + 4, max(0, y1 - 16)), "GT", fill=(255, 255, 255), font=font_sm)

        col = palette.get(mode, (56, 189, 248))
        boxes = mode_results[mode].get("boxes", [])
        for b in boxes:
            x1, y1, x2, y2, sc = b["x1"] * sx, b["y1"] * sy, b["x2"] * sx, b["y2"] * sy, b["score"]
            pdraw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            tag = f"{sc:.2f}"
            pdraw.rectangle([x1, max(0, y1 - 18), min(panel_size, x1 + 46), y1], fill=col)
            pdraw.text((x1 + 5, max(0, y1 - 16)), tag, fill=(15, 23, 42), font=font_sm)

        canvas.paste(panel, (ox, oy))
        draw.rectangle([ox, oy, ox + panel_size, oy + panel_size], outline=(51, 65, 85), width=1)
        draw.text((ox, oy - 24), labels.get(mode, mode), fill=col, font=font_md)
        status_txt = f"Deteksi: {len(boxes)} kotak"
        if "rsna_score" in mode_results[mode] and mode_results[mode]["rsna_score"] is not None:
            status_txt += f" | RSNA AP: {mode_results[mode]['rsna_score']:.4f}"
        draw.text((ox, oy + panel_size + 10), status_txt, fill=(203, 213, 225), font=font_sm)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()

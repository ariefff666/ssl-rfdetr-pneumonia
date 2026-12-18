"""Selective Kaggle CLI/API downloader for all 12 trained RF-DETR checkpoints (frac 25/50/75/100).

Downloads ONLY ``checkpoint_best_rsna.pth`` (~122 MB each) directly into:
    models/frac{25,50,75,100}/{baseline,ssl,supervised}/checkpoint_best_rsna.pth

Automatically resolves older notebook versions when multiple runs live under the same
Kaggle notebook slug (e.g., frac 25 vs frac 50 supervised on ``arief666/ssl-rfdetr-pneumonia-rev2``).

Usage (PowerShell, after setting KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json):
    # Download all 12 checkpoints (~1.46 GB total)
    C:\\Users\\User\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m app.download_checkpoints

    # Download specific fraction(s) only (e.g. frac 100 = 3 files, ~366 MB)
    C:\\Users\\User\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m app.download_checkpoints --fractions 100
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def _expected_relpath(fraction: int, mode: str) -> str:
    return f"checkpoints/new_train/rfdetr-new-frac{fraction}-{mode}-s42/checkpoint_best_rsna.pth"


# Exact verified Kaggle sources for all 12 uniform experiments (4 fractions x 3 modes)
CHECKPOINT_SOURCES: list[dict[str, Any]] = [
    # --- Fraksi 25% (all 3 modes in older saved version of arief666/ssl-rfdetr-pneumonia-rev2; scriptVersionId=378532338) ---
    {
        "fraction": 25,
        "mode": "baseline",
        "kind": "kernel",
        "slug": "arief666/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378532338,
    },
    {
        "fraction": 25,
        "mode": "ssl",
        "kind": "kernel",
        "slug": "arief666/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378532338,
    },
    {
        "fraction": 25,
        "mode": "supervised",
        "kind": "kernel",
        "slug": "arief666/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378532338,
    },
    # --- Fraksi 50% (baseline & ssl from dataset geraldy2; supervised from latest arief666 notebook) ---
    {
        "fraction": 50,
        "mode": "baseline",
        "kind": "dataset",
        "slug": "geraldy2/frac-50-mode-all-ddp-train-baseline-ssl-done",
    },
    {
        "fraction": 50,
        "mode": "ssl",
        "kind": "dataset",
        "slug": "geraldy2/frac-50-mode-all-ddp-train-baseline-ssl-done",
    },
    {
        "fraction": 50,
        "mode": "supervised",
        "kind": "kernel",
        "slug": "arief666/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": None,
    },
    # --- Fraksi 75% (per-mode notebooks) ---
    {
        "fraction": 75,
        "mode": "baseline",
        "kind": "kernel",
        "slug": "ahmadfarhanrasyidin/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378928208,
    },
    {
        "fraction": 75,
        "mode": "ssl",
        "kind": "kernel",
        "slug": "ranurafifahw/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378927440,
    },
    {
        "fraction": 75,
        "mode": "supervised",
        "kind": "kernel",
        "slug": "aristelcrowley/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": None,
    },
    # --- Fraksi 100% (baseline & ssl from notebooks; supervised prefers fast dataset then notebook fallback) ---
    {
        "fraction": 100,
        "mode": "baseline",
        "kind": "kernel",
        "slug": "mbekmbek/ssl-rfdetr-pneumonia-exp1-66b7de",
        "script_version_id": 378542241,
    },
    {
        "fraction": 100,
        "mode": "ssl",
        "kind": "kernel",
        "slug": "airlabunsri/ssl-rfdetr-pneumonia-exp2",
        "script_version_id": None,
    },
    {
        "fraction": 100,
        "mode": "supervised",
        "kind": "dataset_with_kernel_fallback",
        "slug": "arief666/output-frac100-supervised-newest-ddp-runtest",
        "fallback_kernel_slug": "ahmadfarhanrasyidin/ssl-rfdetr-pneumonia-rev2",
        "script_version_id": 378564834,
    },
]


def _list_kernel_output_files(api: Any, owner: str, slug: str, version_num: int | None = None) -> list[Any]:
    """List ALL output file items of a Kaggle kernel (paginated)."""
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    files: list[Any] = []
    page_token: str | None = None
    with api.build_kaggle_client() as client:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name = owner
            req.kernel_slug = slug
            if version_num is not None:
                req.version_label = f"v{version_num}"
            req.page_size = 100
            if page_token:
                req.page_token = page_token
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
            if resp.files:
                files.extend(resp.files)
            page_token = getattr(resp, "next_page_token", None)
            if not page_token:
                break
    return files


def _get_latest_kernel_version_number(api: Any, owner: str, slug: str) -> int | None:
    """Query Kaggle metadata for the latest saved version number of a notebook."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    try:
        with api.build_kaggle_client() as client:
            req = ApiGetKernelRequest()
            req.user_name = owner
            req.kernel_slug = slug
            resp = client.kernels.kernels_api_client.get_kernel(req)
            meta = getattr(resp, "metadata", None)
            ver = getattr(meta, "current_version_number", None) if meta is not None else None
            return int(ver) if ver is not None else None
    except Exception:
        return None


def _find_matching_kernel_file(
    api: Any,
    slug_full: str,
    rel_pattern: str,
    explicit_version: int | None = None,
    version_cache: dict[tuple[str, str], tuple[int | None, Any]] | None = None,
) -> tuple[int | None, Any | None]:
    """Locate the exact file item matching ``rel_pattern`` across latest or older kernel versions."""
    owner, slug = slug_full.split("/", 1)
    rx = re.compile(rel_pattern)

    if explicit_version is not None:
        items = _list_kernel_output_files(api, owner, slug, explicit_version)
        for it in items:
            if rx.search(it.file_name):
                return explicit_version, it
        return explicit_version, None

    # 1. Try latest version first
    latest_items = _list_kernel_output_files(api, owner, slug, None)
    for it in latest_items:
        if rx.search(it.file_name):
            return None, it

    # 2. If not in latest version, probe downward from latest version number to v1
    max_ver = _get_latest_kernel_version_number(api, owner, slug) or 15
    print(f"    [probe] '{rel_pattern}' tidak ada di versi terbaru {slug_full}; memindai v{max_ver}..v1 ...")
    for v in range(max_ver, 0, -1):
        try:
            items = _list_kernel_output_files(api, owner, slug, v)
        except Exception:
            continue
        for it in items:
            if rx.search(it.file_name):
                print(f"    [probe] Ditemukan pada {slug_full} versi v{v} -> {it.file_name}")
                return v, it
    return None, None


def _stream_download_url(url: str, dst: Path) -> None:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pth.part")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", "0") or 0)
        written = 0
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
                    if total > 0:
                        pct = written * 100.0 / total
                        print(f"\r    Mengunduh {dst.name}: {written / 1e6:6.1f} / {total / 1e6:6.1f} MB ({pct:5.1f}%)", end="", flush=True)
        print()
    tmp.replace(dst)


def _download_from_dataset(api: Any, dataset_slug: str, relpath: str, dst: Path, force: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / "_kaggle_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.dataset_download_file(
            dataset=dataset_slug,
            file_name=relpath,
            path=str(tmp_dir),
            force=force,
            quiet=False,
        )
        # Kaggle may save raw .pth OR a .pth.zip wrapper
        zips = list(tmp_dir.rglob("*.zip"))
        for zp in zips:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(tmp_dir)
            zp.unlink(missing_ok=True)

        found = list(tmp_dir.rglob("checkpoint_best_rsna.pth"))
        if not found:
            found = list(tmp_dir.rglob("*.pth"))
        if not found:
            raise FileNotFoundError(f"Berkas .pth tidak ditemukan setelah ekstraksi dari dataset {dataset_slug}")
        shutil.move(str(found[0]), str(dst))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unduh selektif bobot checkpoint_best_rsna.pth dari Kaggle.")
    parser.add_argument(
        "--fractions",
        type=str,
        default="25,50,75,100",
        help="Daftar fraksi yang diunduh dipisahkan koma (default: 25,50,75,100).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Folder tujuan models/ (default: <repo>/models).",
    )
    parser.add_argument(
        "--frac25-version",
        type=int,
        default=None,
        help="Opsional: nomor versi spesifik (mis. 1, 2, 3) untuk frac 25 pada arief666/ssl-rfdetr-pneumonia-rev2.",
    )
    parser.add_argument("--force", action="store_true", help="Unduh ulang walaupun berkas lokal sudah ada.")
    args = parser.parse_args(argv)

    want_fracs = {int(x.strip()) for x in args.fractions.split(",") if x.strip()}
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print(
            "[ERROR] Pustaka 'kaggle' tidak ditemukan di Python ini.\n"
            "Jalankan dengan Python yang memiliki Kaggle CLI, misalnya:\n"
            "  C:\\Users\\User\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe -m app.download_checkpoints",
            file=sys.stderr,
        )
        return 2

    api = KaggleApi()
    api.authenticate()

    selected = [s for s in CHECKPOINT_SOURCES if s["fraction"] in want_fracs]
    print(f"=== UNDUH BOBOT RF-DETR ({len(selected)} checkpoint -> {args.models_dir}) ===")

    # Cache probed frac25 version so we only probe once across baseline/ssl/supervised
    probed_versions: dict[tuple[str, int], int] = {}
    ok_count = 0
    failed: list[str] = []

    for idx, spec in enumerate(selected, start=1):
        frac = spec["fraction"]
        mode = spec["mode"]
        dst = args.models_dir / f"frac{frac}" / mode / "checkpoint_best_rsna.pth"
        relpath = _expected_relpath(frac, mode)
        tag = f"[{idx:2d}/{len(selected)}] frac{frac:3d} {mode:10s}"

        if dst.is_file() and dst.stat().st_size > 50_000_000 and not args.force:
            print(f"{tag} -> SKIP (sudah ada: {dst.stat().st_size / 1e6:.1f} MB)")
            ok_count += 1
            continue

        print(f"{tag} -> sumber: {spec['slug']}")
        try:
            if spec["kind"] == "dataset":
                _download_from_dataset(api, spec["slug"], relpath, dst, args.force)
            elif spec["kind"] == "dataset_with_kernel_fallback":
                try:
                    _download_from_dataset(api, spec["slug"], relpath, dst, args.force)
                except Exception as ds_err:
                    print(f"    [fallback] Dataset gagal ({ds_err}); mencoba notebook {spec['fallback_kernel_slug']} ...")
                    rx = rf"rfdetr-new-frac{frac}-{mode}-s42/checkpoint_best_rsna\.pth$"
                    _, item = _find_matching_kernel_file(api, spec["fallback_kernel_slug"], rx)
                    if item is None:
                        raise FileNotFoundError(f"Checkpoint tidak ditemukan pada {spec['fallback_kernel_slug']}")
                    _stream_download_url(item.url, dst)
            else:
                exp_ver = args.frac25_version if frac == 25 else None
                if exp_ver is None and (spec["slug"], frac) in probed_versions:
                    exp_ver = probed_versions[(spec["slug"], frac)]
                rx = rf"rfdetr-new-frac{frac}-{mode}-s42/checkpoint_best_rsna\.pth$"
                found_ver, item = _find_matching_kernel_file(api, spec["slug"], rx, explicit_version=exp_ver)
                if item is None:
                    raise FileNotFoundError(
                        f"Tidak ditemukan berkas cocok '{rx}' pada {spec['slug']} "
                        f"(scriptVersionId={spec.get('script_version_id')})."
                    )
                if found_ver is not None:
                    probed_versions[(spec["slug"], frac)] = found_ver
                _stream_download_url(item.url, dst)

            sz_mb = dst.stat().st_size / 1e6
            print(f"    [OK] Tersimpan ({sz_mb:.1f} MB): {dst}")
            ok_count += 1
        except Exception as exc:
            print(f"    [GAGAL] {exc}")
            failed.append(f"frac{frac}/{mode} ({spec['slug']}): {exc}")

    print("\n=== RINGKASAN UNDUHAN ===")
    print(f"  Berhasil : {ok_count} / {len(selected)}")
    if failed:
        print(f"  Gagal    : {len(failed)}")
        for msg in failed:
            print("   -", msg)
        print("  Tips: pastikan notebook terkait berstatus Public atau dibagikan (Viewer) ke akun Kaggle Anda.")
        return 1
    print("  Semua bobot siap! Uji paritas GPU lokal dengan:")
    print("    .\\.venv_app\\Scripts\\python.exe -m app.verify_live_models --fraction 100")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
